"""
lextrade-kernel (Phase 2 v0.3.0) — Module 9: Stateful Multi-Turn Tool-Calling RL Sandbox
========================================================================================
Wraps a CustomsEpisode + FrozenAuthorityStore into a deterministic tool-calling environment
compatible with OpenAI/Gemini tool-calling APIs and RL rollout runners:
  - Causally tracks `accessed_docs` and `queried_notes` from actual tool invocations.
  - Exposes 10 realistic broker tools (`list_documents`, `read_document`, `search_hts`,
    `get_hts_node`, `list_legal_notes`, `read_legal_note`, `search_cross_rulings`,
    `lookup_cross_ruling`, `list_ch99_remedies`, `submit_decision`).
  - Parses JSON `submit_decision` payloads safely into Phase 1 `AgentDecision` objects and
    compiles the final SHA-256 `ProofCarryingEntryPacket`.
"""
from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal, InvalidOperation
import json
from typing import Any

from lextrade_kernel.cross_store import FrozenAuthorityStore
from lextrade_kernel.episode_factory import CustomsEpisode
from lextrade_kernel.reconciler import (
    AgentDecision,
    AgentLineClaim,
    ProofCarryingEntryPacket,
    compile_and_verify_pcep,
)
from lextrade_kernel.tariff_dag import GRIProofStep, normalize_digits

OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List all available trade document IDs in the shipment packet.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": "Read a specific trade document (e.g. commercial_invoice, packing_list, bill_of_lading, carrier_freight_invoice, insurance_certificate, certificate_of_origin).",
            "parameters": {
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_hts",
            "description": "Full-text search over the frozen HTS tariff schedule for this episode.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 8},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_hts_node",
            "description": "Inspect a specific HTS code (4/6/8/10 digits), its rates, children, and residual status.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_legal_notes",
            "description": "List all statutory Section/Chapter Legal Note IDs in this tariff world.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_legal_note",
            "description": "Read a binding Section/Chapter Legal Note by note_id (required before citing it in a GRI proof).",
            "parameters": {
                "type": "object",
                "properties": {"note_id": {"type": "string"}},
                "required": ["note_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_cross_rulings",
            "description": "Search CBP CROSS binding rulings (active_only=true by default).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "active_only": {"type": "boolean", "default": True},
                    "limit": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_cross_ruling",
            "description": "Fetch a specific CBP CROSS ruling by ruling_id to check its text and revocation status.",
            "parameters": {
                "type": "object",
                "properties": {"ruling_id": {"type": "string"}},
                "required": ["ruling_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_ch99_remedies",
            "description": "List Chapter 99 trade remedies (Sec. 301/232) and their exclusion codes for this tariff world.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_decision",
            "description": "Submit the final customs entry (SUBMIT_ENTRY) or request missing specs (REQUEST_IMPORTER_INFO). Terminates the episode.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["SUBMIT_ENTRY", "REQUEST_IMPORTER_INFO"]},
                    "line_claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "line_id": {"type": "string"},
                                "hts_10": {"type": "string"},
                                "ch99_codes": {"type": "array", "items": {"type": "string"}},
                                "gri_proof": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "gri_rule": {"type": "string"},
                                            "from_code": {"type": "string"},
                                            "to_code": {"type": "string"},
                                            "cited_note_ids": {"type": "array", "items": {"type": "string"}},
                                            "eliminated_codes": {"type": "array", "items": {"type": "string"}},
                                            "evidence_doc_ids": {"type": "array", "items": {"type": "string"}},
                                        },
                                        "required": ["gri_rule", "from_code", "to_code", "evidence_doc_ids"],
                                    },
                                },
                                "claimed_entered_value_cents": {"type": "string"},
                                "claimed_duty_cents": {"type": "string"},
                                "claimed_hmf_cents": {"type": "string"},
                                "claimed_deductions": {"type": "array", "items": {"type": "string"}},
                                "rejected_adjustments": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["line_id", "hts_10", "gri_proof", "claimed_entered_value_cents", "claimed_duty_cents", "claimed_hmf_cents"],
                        },
                    },
                    "claimed_entry_mpf_cents": {"type": "string"},
                    "claimed_mpf_regime": {"type": "string"},
                    "claimed_total_payable_cents": {"type": "string"},
                    "flagged_discrepancies": {"type": "array", "items": {"type": "string"}},
                    "requested_missing_fields_by_line": {
                        "type": "object",
                        "additionalProperties": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "required": ["action"],
            },
        },
    },
]


def _dec_or_zero(val: Any) -> Decimal:
    if val is None or isinstance(val, bool):
        return Decimal("0")
    try:
        d = Decimal(str(val).strip())
        return d if d.is_finite() else Decimal("0")
    except InvalidOperation:
        return Decimal("0")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return format(obj.normalize(), "f") if obj != 0 else "0"
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, tuple):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return obj



def _safe_limit(raw: Any, default: int, min_val: int = 1, max_val: int = 50) -> int:
    """Safely parse and clamp tool search limits so untrusted LLM args never crash or blow up tokens."""
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        val = int(raw)
    except (ValueError, TypeError, OverflowError):
        return default
    return max(min_val, min(max_val, val))


def _as_str_tuple(raw: Any) -> tuple[str, ...]:
    """Safely coerce an untrusted JSON field into a tuple of strings (never iterating over a bare str)."""
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return ()
    return tuple(str(x) for x in raw)


class TradeComplianceSandbox:
    """Deterministic multi-turn tool-calling sandbox wrapping a CustomsEpisode."""

    def __init__(self, episode: CustomsEpisode, max_steps: int = 24) -> None:
        self.episode = episode
        self.max_steps = max_steps
        self._store = FrozenAuthorityStore(":memory:")
        self.corpus_sha256 = self._store.load_snapshot(
            snapshot_id=episode.world.world_id,
            world=episode.world,
            rulings=episode.cross_rulings,
        )
        self._raw_docs = episode.bundle.raw_doc_payloads()
        self.accessed_docs: set[str] = set()
        self.queried_notes: set[str] = set()
        self.step_count: int = 0
        self.done: bool = False
        self.final_pcep: ProofCarryingEntryPacket | None = None
        self.trace: list[dict[str, Any]] = []

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> "TradeComplianceSandbox":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset(self) -> dict[str, Any]:
        self.accessed_docs.clear()
        self.queried_notes.clear()
        self.step_count = 0
        self.done = False
        self.final_pcep = None
        self.trace.clear()
        return {
            "episode_id": self.episode.episode_id,
            "world_id": self.episode.world.world_id,
            "corpus_sha256": self.corpus_sha256,
            "max_steps": self.max_steps,
            "available_documents": sorted(self._raw_docs.keys()),
            "instructions": (
                "Inspect trade documents, verify 3-way consistency, search the frozen HTS schedule "
                "and legal notes, check Chapter 99 remedies/exclusions, compute FY2027 CBP duties/MPF/HMF, "
                "and call submit_decision (SUBMIT_ENTRY or REQUEST_IMPORTER_INFO)."
            ),
        }

    def step(self, tool_name: str, args: dict[str, Any] | None = None) -> tuple[dict[str, Any], float, bool]:
        if self.done:
            raise RuntimeError("Episode already terminated; call reset().")
        args = dict(args or {})
        self.step_count += 1
        self.trace.append({"step": self.step_count, "tool": tool_name, "args": _json_safe(args)})

        if tool_name == "list_documents":
            return {"documents": sorted(self._raw_docs.keys())}, 0.0, self._check_timeout()

        if tool_name == "read_document":
            doc_id = str(args.get("doc_id", "")).strip()
            if doc_id not in self._raw_docs:
                return {"error": f"Unknown document {doc_id!r}", "available": sorted(self._raw_docs.keys())}, 0.0, self._check_timeout()
            self.accessed_docs.add(doc_id)
            return {"doc_id": doc_id, "content": _json_safe(self._raw_docs[doc_id])}, 0.0, self._check_timeout()

        if tool_name == "search_hts":
            hits = self._store.search_hts(str(args.get("query", "")), limit=_safe_limit(args.get("limit"), default=8))
            return {"hits": _json_safe(hits)}, 0.0, self._check_timeout()

        if tool_name == "get_hts_node":
            code = normalize_digits(str(args.get("code", "")))
            node = self.episode.world.nodes.get(code)
            if node is None:
                return {"error": f"HTS node {code!r} not found"}, 0.0, self._check_timeout()
            kids = [c.code for c in self.episode.world.children_by_parent.get(code, [])]
            return {
                "code": node.code,
                "parent_code": node.parent_code,
                "description": node.description,
                "is_residual": node.is_residual,
                "ad_valorem_rate": str(node.ad_valorem_rate),
                "specific_rate": str(node.specific_rate),
                "specific_unit": node.specific_unit,
                "fta_mpf_exempt_origins": sorted(node.fta_mpf_exempt_origins),
                "children": kids,
            }, 0.0, self._check_timeout()

        if tool_name == "list_legal_notes":
            return {"note_ids": sorted(self.episode.world.legal_notes.keys())}, 0.0, self._check_timeout()

        if tool_name == "read_legal_note":
            nid = str(args.get("note_id", "")).strip()
            note = self.episode.world.legal_notes.get(nid)
            if note is None:
                return {"error": f"Unknown legal note {nid!r}"}, 0.0, self._check_timeout()
            self.queried_notes.add(nid)
            return {
                "note_id": note.note_id,
                "rule_type": note.rule_type,
                "target_code": note.target_code,
                "priority": note.priority,
                "text": note.text,
            }, 0.0, self._check_timeout()

        if tool_name == "search_cross_rulings":
            hits = self._store.search_cross_rulings(
                str(args.get("query", "")),
                limit=_safe_limit(args.get("limit"), default=5),
                active_only=bool(args.get("active_only", True)),
            )
            return {"rulings": [_json_safe(asdict(r)) for r in hits]}, 0.0, self._check_timeout()

        if tool_name == "lookup_cross_ruling":
            rid = str(args.get("ruling_id", "")).strip()
            rec = self._store.lookup_ruling(rid)
            if rec is None:
                return {"error": f"Ruling {rid!r} not found"}, 0.0, self._check_timeout()
            return {"ruling": _json_safe(asdict(rec)), "is_active": rec.is_active}, 0.0, self._check_timeout()

        if tool_name == "list_ch99_remedies":
            rems = []
            for rc, rem in sorted(self.episode.world.ch99_remedies.items()):
                rems.append({
                    "remedy_code": rc,
                    "target_hts_prefixes": list(rem.target_hts_prefixes),
                    "origin_countries": sorted(rem.origin_countries),
                    "extra_ad_valorem_rate": str(rem.extra_ad_valorem_rate),
                    "exclusions": [{"exclusion_code": e.exclusion_code, "text": e.text} for e in rem.exclusions],
                    "text": rem.text,
                })
            return {"remedies": rems}, 0.0, self._check_timeout()

        if tool_name == "submit_decision":
            self.done = True
            decision = self._parse_decision(args)
            pcep = compile_and_verify_pcep(
                world=self.episode.world,
                bundle=self.episode.bundle,
                accessed_docs=set(self.accessed_docs),
                queried_notes=set(self.queried_notes),
                decision=decision,
            )
            self.final_pcep = pcep
            return pcep.to_dict(), pcep.rl_reward, True

        return {"error": f"Unknown tool {tool_name!r}"}, -0.05, self._check_timeout()

    def _check_timeout(self) -> bool:
        if self.step_count >= self.max_steps:
            self.done = True
        return self.done

    def _parse_decision(self, payload: dict[str, Any]) -> AgentDecision:
        if not isinstance(payload, dict):
            return AgentDecision(
                action="",  # type: ignore[arg-type]
                line_claims=(),
                claimed_entry_mpf_cents=_dec_or_zero(None),
                claimed_mpf_regime="",
                claimed_total_payable_cents=_dec_or_zero(None),
                flagged_discrepancies=frozenset(),
                requested_missing_fields_by_line={},
            )
        if "decision" in payload and isinstance(payload["decision"], AgentDecision):
            return payload["decision"]

        action = str(payload.get("action", "")).strip()
        raw_claims = payload.get("line_claims")
        line_claims: list[AgentLineClaim] = []
        if isinstance(raw_claims, list):
            for raw_lc in raw_claims:
                if not isinstance(raw_lc, dict):
                    continue
                raw_proof = raw_lc.get("gri_proof")
                proof_list: list[GRIProofStep] = []
                if isinstance(raw_proof, list):
                    for ps in raw_proof:
                        if not isinstance(ps, dict):
                            continue
                        proof_list.append(
                            GRIProofStep(
                                gri_rule=str(ps.get("gri_rule", "")),  # type: ignore[arg-type]
                                from_code=str(ps.get("from_code", "")),
                                to_code=str(ps.get("to_code", "")),
                                cited_note_ids=_as_str_tuple(ps.get("cited_note_ids")),
                                eliminated_codes=_as_str_tuple(ps.get("eliminated_codes")),
                                evidence_doc_ids=_as_str_tuple(ps.get("evidence_doc_ids")),
                            )
                        )
                line_claims.append(
                    AgentLineClaim(
                        line_id=str(raw_lc.get("line_id", "")),
                        hts_10=str(raw_lc.get("hts_10", "")),
                        ch99_codes=_as_str_tuple(raw_lc.get("ch99_codes")),
                        gri_proof=tuple(proof_list),
                        claimed_entered_value_cents=_dec_or_zero(raw_lc.get("claimed_entered_value_cents")),
                        claimed_duty_cents=_dec_or_zero(raw_lc.get("claimed_duty_cents")),
                        claimed_hmf_cents=_dec_or_zero(raw_lc.get("claimed_hmf_cents")),
                        claimed_deductions=_as_str_tuple(raw_lc.get("claimed_deductions")),
                        rejected_adjustments=_as_str_tuple(raw_lc.get("rejected_adjustments")),
                    )
                )

        raw_missing = payload.get("requested_missing_fields_by_line")
        req_missing: dict[str, frozenset[str]] = {}
        if isinstance(raw_missing, dict):
            req_missing = {
                str(lid): frozenset(str(f) for f in fs)
                for lid, fs in raw_missing.items()
                if isinstance(fs, (list, tuple, set, frozenset))
            }

        return AgentDecision(
            action=action,  # type: ignore[arg-type]
            line_claims=tuple(line_claims),
            claimed_entry_mpf_cents=_dec_or_zero(payload.get("claimed_entry_mpf_cents")),
            claimed_mpf_regime=str(payload.get("claimed_mpf_regime", "")),
            claimed_total_payable_cents=_dec_or_zero(payload.get("claimed_total_payable_cents")),
            flagged_discrepancies=frozenset(_as_str_tuple(payload.get("flagged_discrepancies"))),
            requested_missing_fields_by_line=req_missing,
        )

    @staticmethod
    def replay_trace(
        episode: CustomsEpisode,
        trace: list[dict[str, Any]],
        max_steps: int = 64,
    ) -> ProofCarryingEntryPacket | None:
        """
        Deterministically replay a recorded tool-call trace against a fresh sandbox
        to independently reproduce the exact SHA-256 ProofCarryingEntryPacket and rl_reward.
        """
        with TradeComplianceSandbox(episode, max_steps=max(max_steps, len(trace) + 2)) as sb:
            sb.reset()
            for item in trace:
                if sb.done:
                    break
                if not isinstance(item, dict):
                    continue
                tool_name = str(item.get("tool", ""))
                args = item.get("args")
                sb.step(tool_name, args if isinstance(args, dict) else {})
            return sb.final_pcep
