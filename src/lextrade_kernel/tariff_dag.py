"""
lextrade-kernel (Phase 1 v0.2.0) — Module 2: Typed Tariff DAG, GRI 1-6 Solver & Proof Verifier
==============================================================================================
Implements formal HTSUS classification semantics under Kleene K3 logic:
  - Strict DAG, LegalNote, and Chapter 99 validation at construction (no dotted bypasses,
    no dict-key/ID desyncs, no negative or non-finite duty rates).
  - Lazy branch-scoped K3 evaluation of EXCLUDES notes (prevents dead-branch false abstention)
    and priority-aware DIRECTS_TO handling (4/6/8/10-digit directives + tie conflict detection).
  - Residual ("Other") basket semantics: matches ONLY when all non-residual siblings evaluate
    to FALSE or are excluded AND the residual node's own predicate is TRUE.
  - Chapter 99 remedy stacking with order-independent K3 exclusion overrides and FTA origin
    abstention checks.
  - Strict Proof-Carrying GRI Witness Verifier eliminating GRI_5A DAG-teleportation, uncited
    DIRECTS_TO/EXCLUDES bypasses, fabricated eliminated_codes, loose digit stripping, and
    1-step proof density inflation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import re
from typing import Any, Literal, Mapping

from lextrade_kernel.k3_ast import Const, EvalResult, Expr, K3

_HEADING_RULES = frozenset({"GRI_1", "GRI_2A", "GRI_2B", "GRI_3A", "GRI_3B", "GRI_3C", "GRI_4"})
_SUBHEADING_RULES = frozenset({"GRI_6"})
_STRICT_CODE_RE = re.compile(r"^[0-9.\s-]+$")
_VALID_NODE_LENGTHS = frozenset({4, 6, 8, 10})
_VALID_PREFIX_LENGTHS = frozenset({2, 4, 6, 8, 10})
_VALID_CH99_LENGTHS = frozenset({8, 10})


def normalize_digits(code: str) -> str:
    return "".join(ch for ch in code if ch.isdigit())


def parse_strict_tariff_code(code: str, allowed_lengths: frozenset[int]) -> str | None:
    """Accepts only digits with optional '.', '-', or whitespace separators; rejects junk chars."""
    if not isinstance(code, str) or not code or not _STRICT_CODE_RE.match(code):
        return None
    digits = normalize_digits(code)
    if len(digits) not in allowed_lengths:
        return None
    return digits


def _validate_nonneg_rate(rate: Decimal, label: str) -> None:
    if isinstance(rate, bool) or not isinstance(rate, Decimal) or not rate.is_finite() or rate < 0:
        raise ValueError(f"{label} must be a non-negative finite Decimal, got {rate!r}")


@dataclass(frozen=True)
class LegalNote:
    note_id: str
    rule_type: Literal["EXCLUDES", "DIRECTS_TO"]
    condition: Expr
    target_code: str              # Strictly normalized digits (len in {2, 4, 6, 8, 10})
    priority: int = 10            # Lower executes first
    text: str = ""


@dataclass(frozen=True)
class Chapter99Exclusion:
    exclusion_code: str           # Strictly normalized digits (len in {8, 10}), e.g. "99038869"
    condition: Expr               # K3 predicate over product + origin facts
    text: str = ""


@dataclass(frozen=True)
class Chapter99Remedy:
    remedy_code: str              # Strictly normalized digits (len in {8, 10}), e.g. "99038803"
    target_hts_prefixes: tuple[str, ...]
    origin_countries: frozenset[str]
    condition: Expr               # Additional K3 predicate (default Const(True))
    extra_ad_valorem_rate: Decimal
    exclusions: tuple[Chapter99Exclusion, ...] = ()
    text: str = ""


@dataclass(frozen=True)
class TariffNode:
    code: str                     # Normalized digits: len in {4, 6, 8, 10}
    parent_code: str | None       # None for 4-digit heading roots
    description: str
    predicate: Expr = field(default_factory=lambda: Const(True))
    is_residual: bool = False     # True for statutory "Other" basket provisions
    ad_valorem_rate: Decimal = Decimal("0")
    specific_rate: Decimal = Decimal("0")
    specific_unit: Literal["kg", "no", "doz", "m2"] = "kg"
    fta_mpf_exempt_origins: frozenset[str] = frozenset()


@dataclass(frozen=True)
class GRIProofStep:
    gri_rule: Literal["GRI_1", "GRI_2A", "GRI_2B", "GRI_3A", "GRI_3B", "GRI_3C", "GRI_4", "GRI_5A", "GRI_6"]
    from_code: str                # "" at heading entry
    to_code: str
    cited_note_ids: tuple[str, ...] = ()
    eliminated_codes: tuple[str, ...] = ()
    evidence_doc_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClassificationOutcome:
    status: Literal["CLASSIFIED", "ABSTAIN_MISSING_SPECS", "AMBIGUOUS_CONFLICT", "NO_MATCH"]
    hts_10: str | None = None
    active_ch99_codes: tuple[str, ...] = ()
    applied_exclusions: tuple[str, ...] = ()
    stacked_ad_valorem_rate: Decimal = Decimal("0")
    specific_rate: Decimal = Decimal("0")
    specific_unit: Literal["kg", "no", "doz", "m2"] = "kg"
    mpf_exempt: bool = False
    decisive_missing_fields: frozenset[str] = frozenset()
    blocked_reasons: tuple[str, ...] = ()
    canonical_proof: tuple[GRIProofStep, ...] = ()
    conflict_candidates: tuple[str, ...] = ()


class TariffWorld:
    """Validated HTSUS Tariff DAG + Legal Notes + Chapter 99 Remedy Layer."""

    def __init__(
        self,
        world_id: str,
        nodes: Mapping[str, TariffNode],
        legal_notes: Mapping[str, LegalNote],
        ch99_remedies: Mapping[str, Chapter99Remedy] | None = None,
    ) -> None:
        self.world_id = world_id
        self.nodes: dict[str, TariffNode] = dict(nodes)
        self.legal_notes: dict[str, LegalNote] = dict(legal_notes)
        self.ch99_remedies: dict[str, Chapter99Remedy] = dict(ch99_remedies or {})
        self.children_by_parent: dict[str | None, list[TariffNode]] = {}
        self._validate_and_index()

    def _validate_and_index(self) -> None:
        # 1. Validate tariff DAG nodes
        for code, node in self.nodes.items():
            if code != node.code or len(code) not in _VALID_NODE_LENGTHS or not code.isdigit():
                raise ValueError(f"Invalid tariff code: {code!r}")
            _validate_nonneg_rate(node.ad_valorem_rate, f"TariffNode({code}).ad_valorem_rate")
            _validate_nonneg_rate(node.specific_rate, f"TariffNode({code}).specific_rate")
            if len(code) == 4:
                if node.parent_code is not None:
                    raise ValueError(f"4-digit heading {code} must have parent_code=None")
            else:
                if node.parent_code is None or node.parent_code not in self.nodes:
                    raise ValueError(f"Orphan tariff node {code} -> missing parent {node.parent_code!r}")
                if not code.startswith(node.parent_code) or len(code) <= len(node.parent_code):
                    raise ValueError(f"Hierarchy violation: {code} is not a strict descendant of {node.parent_code}")
            self.children_by_parent.setdefault(node.parent_code, []).append(node)

        for parent, kids in self.children_by_parent.items():
            kids.sort(key=lambda n: (n.is_residual, n.code))
            residuals = [k.code for k in kids if k.is_residual]
            if len(residuals) > 1:
                raise ValueError(f"Multiple residual nodes under parent {parent}: {residuals}")

        # 2. Validate LegalNotes (Fixes DAG-05 & DAG-10)
        for key, note in self.legal_notes.items():
            if key != note.note_id:
                raise ValueError(f"LegalNote dict key {key!r} != note.note_id {note.note_id!r}")
            if note.rule_type not in ("EXCLUDES", "DIRECTS_TO"):
                raise ValueError(f"Invalid LegalNote.rule_type: {note.rule_type!r}")
            if not note.target_code.isdigit() or len(note.target_code) not in _VALID_PREFIX_LENGTHS:
                raise ValueError(
                    f"LegalNote({key}).target_code must be normalized digits (len 2/4/6/8/10), got {note.target_code!r}"
                )

        # 3. Validate Chapter 99 Remedies & Exclusions (Fixes DAG-05)
        for key, rem in self.ch99_remedies.items():
            if key != rem.remedy_code:
                raise ValueError(f"Chapter99Remedy dict key {key!r} != remedy_code {rem.remedy_code!r}")
            if not rem.remedy_code.isdigit() or len(rem.remedy_code) not in _VALID_CH99_LENGTHS:
                raise ValueError(f"Invalid Chapter 99 remedy_code: {rem.remedy_code!r}")
            _validate_nonneg_rate(rem.extra_ad_valorem_rate, f"Chapter99Remedy({key}).extra_ad_valorem_rate")
            for pref in rem.target_hts_prefixes:
                if not pref.isdigit() or len(pref) not in _VALID_PREFIX_LENGTHS:
                    raise ValueError(
                        f"Chapter99Remedy({key}) target_hts_prefix must be normalized digits, got {pref!r}"
                    )
            for exc in rem.exclusions:
                if not exc.exclusion_code.isdigit() or len(exc.exclusion_code) not in _VALID_CH99_LENGTHS:
                    raise ValueError(f"Invalid Chapter 99 exclusion_code: {exc.exclusion_code!r}")

    def _evaluate_legal_notes(
        self, facts: Mapping[str, Any]
    ) -> tuple[
        set[str],
        list[LegalNote],
        list[tuple[LegalNote, frozenset[str]]],
        list[tuple[LegalNote, frozenset[str]]],
        dict[str, list[str]],
    ]:
        """
        Evaluates all LegalNotes under K3.
        Returns:
          - excluded_prefixes: target prefixes where an EXCLUDES note evaluated TRUE
          - active_directs: DIRECTS_TO notes that evaluated TRUE (sorted by priority, note_id)
          - unknown_excludes: (note, decisive_missing) for EXCLUDES notes evaluating UNKNOWN
          - unknown_directs: (note, decisive_missing) for DIRECTS_TO notes evaluating UNKNOWN
          - active_excludes_by_target: target_code -> list of active EXCLUDES note_ids
        """
        excluded_prefixes: set[str] = set()
        active_directs: list[LegalNote] = []
        unknown_excludes: list[tuple[LegalNote, frozenset[str]]] = []
        unknown_directs: list[tuple[LegalNote, frozenset[str]]] = []
        active_excludes_by_target: dict[str, list[str]] = {}

        for note in sorted(self.legal_notes.values(), key=lambda n: (n.priority, n.note_id)):
            res = note.condition.evaluate(facts)
            if res.value is K3.TRUE:
                if note.rule_type == "EXCLUDES":
                    excluded_prefixes.add(note.target_code)
                    active_excludes_by_target.setdefault(note.target_code, []).append(note.note_id)
                else:
                    active_directs.append(note)
            elif res.value is K3.UNKNOWN:
                if note.rule_type == "EXCLUDES":
                    unknown_excludes.append((note, res.decisive_missing))
                else:
                    unknown_directs.append((note, res.decisive_missing))

        return (
            excluded_prefixes,
            active_directs,
            unknown_excludes,
            unknown_directs,
            active_excludes_by_target,
        )

    def _resolve_active_direct(
        self,
        active_directs: list[LegalNote],
        excluded_prefixes: set[str],
        unknown_directs: list[tuple[LegalNote, frozenset[str]]],
    ) -> tuple[str | None, tuple[str, ...], tuple[str, ...], frozenset[str], list[str]]:
        """
        Resolves winning DIRECTS_TO note with priority & conflict checks (Fixes DAG-11).
        Returns (winning_target, winning_note_ids, conflict_targets, missing_fields, blocked_reasons).
        """
        # Filter to valid, non-excluded targets
        viable: list[LegalNote] = [
            n for n in active_directs
            if n.target_code in self.nodes and self._is_excluded(n.target_code, excluded_prefixes) is None
        ]
        best_prio = min((n.priority for n in viable), default=None)

        # Any UNKNOWN DIRECTS_TO note with priority <= best_prio (or any if none fired) can override
        blocking_missing: set[str] = set()
        blocking_reasons: list[str] = []
        for unote, umiss in unknown_directs:
            if best_prio is None or unote.priority <= best_prio:
                blocking_missing.update(umiss)
                blocking_reasons.append(f"UNKNOWN_DIRECTS_TO_NOTE:{unote.note_id}:{sorted(umiss)}")

        if blocking_missing:
            return None, (), (), frozenset(blocking_missing), blocking_reasons

        if not viable:
            return None, (), (), frozenset(), []

        assert best_prio is not None
        top_notes = [n for n in viable if n.priority == best_prio]
        distinct_targets = sorted({n.target_code for n in top_notes})
        if len(distinct_targets) > 1:
            return None, (), tuple(distinct_targets), frozenset(), [
                f"CONFLICTING_DIRECTS_TO_NOTES:{distinct_targets}"
            ]

        winner = distinct_targets[0]
        winner_ids = tuple(sorted({n.note_id for n in top_notes}))
        return winner, winner_ids, (), frozenset(), []

    def _is_excluded(self, code: str, excluded_prefixes: set[str]) -> str | None:
        for pref in sorted(excluded_prefixes):
            if code.startswith(pref):
                return pref
        return None

    def _unknown_excludes_for_code(
        self, code: str, unknown_excludes: list[tuple[LegalNote, frozenset[str]]]
    ) -> tuple[set[str], list[str]]:
        """Lazy check: returns missing fields only for UNKNOWN EXCLUDES notes covering `code`."""
        miss: set[str] = set()
        reasons: list[str] = []
        for note, nmiss in unknown_excludes:
            if code.startswith(note.target_code):
                miss.update(nmiss)
                reasons.append(f"UNKNOWN_EXCLUDES_NOTE:{note.note_id}:{sorted(nmiss)}")
        return miss, reasons

    def _select_among_siblings(
        self,
        siblings: list[TariffNode],
        facts: Mapping[str, Any],
        excluded_prefixes: set[str],
        unknown_excludes: list[tuple[LegalNote, frozenset[str]]],
    ) -> tuple[list[TariffNode], set[str], list[str], list[str]]:
        """
        Evaluates a sibling group under K3 with lazy branch-scoped EXCLUDES checks
        and statutory residual ("Other") semantics (Fixes DAG-04).
        """
        non_residuals = [n for n in siblings if not n.is_residual]
        residuals = [n for n in siblings if n.is_residual]

        matched: list[TariffNode] = []
        unknown_missing: set[str] = set()
        blocked: list[str] = []
        eliminated: list[str] = []

        for node in non_residuals:
            exc_pref = self._is_excluded(node.code, excluded_prefixes)
            if exc_pref is not None:
                eliminated.append(node.code)
                continue
            res: EvalResult = node.predicate.evaluate(facts)
            if res.value is K3.FALSE:
                # Already falsified: any UNKNOWN EXCLUDES note on this node is irrelevant
                eliminated.append(node.code)
                continue
            if res.value is K3.TRUE:
                # Check if an UNKNOWN EXCLUDES note might still exclude this matching node
                ex_miss, ex_reasons = self._unknown_excludes_for_code(node.code, unknown_excludes)
                if ex_miss:
                    unknown_missing.update(ex_miss)
                    blocked.extend(ex_reasons)
                else:
                    matched.append(node)
            else:
                unknown_missing.update(res.decisive_missing)
                blocked.append(f"UNKNOWN_SIBLING:{node.code}:{sorted(res.decisive_missing)}")

        if len(matched) == 1 and not unknown_missing:
            return matched, set(), [], eliminated

        if len(matched) > 1:
            return matched, set(), [], eliminated

        if unknown_missing:
            return [], unknown_missing, blocked, eliminated

        # All non-residuals are strictly FALSE or excluded -> check residual ("Other")
        if residuals:
            res_node = residuals[0]
            if self._is_excluded(res_node.code, excluded_prefixes) is None:
                r = res_node.predicate.evaluate(facts)
                if r.value is K3.TRUE:
                    ex_miss, ex_reasons = self._unknown_excludes_for_code(res_node.code, unknown_excludes)
                    if ex_miss:
                        return [], ex_miss, ex_reasons, eliminated
                    return [res_node], set(), [], eliminated
                if r.value is K3.UNKNOWN:
                    return [], set(r.decisive_missing), [f"UNKNOWN_RESIDUAL:{res_node.code}"], eliminated

        return [], set(), [], eliminated

    def _resolve_ch99(
        self, hts_10: str, origin_country: str | None, facts: Mapping[str, Any]
    ) -> tuple[list[str], list[str], Decimal, set[str], list[str]]:
        """Resolves stacked Chapter 99 remedies & order-independent exclusion overrides (Fixes DAG-03)."""
        active_codes: list[str] = []
        applied_exclusions: list[str] = []
        extra_rate = Decimal("0")
        missing: set[str] = set()
        blocked: list[str] = []

        if origin_country is None:
            for rem in sorted(self.ch99_remedies.values(), key=lambda r: r.remedy_code):
                if any(hts_10.startswith(p) for p in rem.target_hts_prefixes):
                    missing.add("origin_country")
                    blocked.append(f"UNKNOWN_ORIGIN_FOR_CH99:{rem.remedy_code}")
            return active_codes, applied_exclusions, extra_rate, missing, blocked

        for rem in sorted(self.ch99_remedies.values(), key=lambda r: r.remedy_code):
            if not any(hts_10.startswith(p) for p in rem.target_hts_prefixes):
                continue
            if origin_country not in rem.origin_countries:
                continue

            rem_eval = rem.condition.evaluate(facts)
            if rem_eval.value is K3.FALSE:
                continue
            if rem_eval.value is K3.UNKNOWN:
                missing.update(rem_eval.decisive_missing)
                blocked.append(f"UNKNOWN_CH99_CONDITION:{rem.remedy_code}:{sorted(rem_eval.decisive_missing)}")
                continue

            # Order-independent K3 disjunction over exclusions: ANY TRUE exclusion suppresses the remedy
            # and prunes all UNKNOWN exclusions for this remedy!
            suppressed = False
            rem_exc_missing: set[str] = set()
            rem_exc_blocked: list[str] = []
            for exc in rem.exclusions:
                exc_eval = exc.condition.evaluate(facts)
                if exc_eval.value is K3.TRUE:
                    suppressed = True
                    applied_exclusions.append(exc.exclusion_code)
                    break
                if exc_eval.value is K3.UNKNOWN:
                    rem_exc_missing.update(exc_eval.decisive_missing)
                    rem_exc_blocked.append(
                        f"UNKNOWN_CH99_EXCLUSION:{exc.exclusion_code}:{sorted(exc_eval.decisive_missing)}"
                    )

            if suppressed:
                continue
            if rem_exc_missing:
                missing.update(rem_exc_missing)
                blocked.extend(rem_exc_blocked)
            else:
                active_codes.append(rem.remedy_code)
                extra_rate += rem.extra_ad_valorem_rate

        return active_codes, applied_exclusions, extra_rate, missing, blocked

    def classify_goods(
        self, facts: Mapping[str, Any], evidence_doc_ids: tuple[str, ...] = ("commercial_invoice",)
    ) -> ClassificationOutcome:
        """Deterministic reference classifier implementing GRI 1 -> GRI 6 -> Chapter 99 -> FTA."""
        (
            excluded_prefixes,
            active_directs,
            unknown_excludes,
            unknown_directs,
            active_excludes_by_target,
        ) = self._evaluate_legal_notes(facts)

        dir_target, dir_note_ids, dir_conflicts, dir_missing, dir_blocked = self._resolve_active_direct(
            active_directs, excluded_prefixes, unknown_directs
        )
        if dir_missing:
            return ClassificationOutcome(
                status="ABSTAIN_MISSING_SPECS",
                decisive_missing_fields=dir_missing,
                blocked_reasons=tuple(dir_blocked),
            )
        if dir_conflicts:
            return ClassificationOutcome(
                status="AMBIGUOUS_CONFLICT",
                conflict_candidates=dir_conflicts,
                blocked_reasons=tuple(dir_blocked),
            )

        headings = self.children_by_parent.get(None, [])
        heading_matches: list[TariffNode] = []
        heading_missing: set[str] = set()
        heading_blocked: list[str] = []
        heading_eliminated: list[str] = []
        cited_heading_notes: list[str] = []

        if dir_target is not None:
            head_code = dir_target[:4]
            if head_code in self.nodes and self._is_excluded(head_code, excluded_prefixes) is None:
                ex_miss, ex_reasons = self._unknown_excludes_for_code(head_code, unknown_excludes)
                if ex_miss:
                    return ClassificationOutcome(
                        status="ABSTAIN_MISSING_SPECS",
                        decisive_missing_fields=frozenset(ex_miss),
                        blocked_reasons=tuple(ex_reasons),
                    )
                heading_matches = [self.nodes[head_code]]
                cited_heading_notes.extend(dir_note_ids)
                heading_eliminated = [h.code for h in headings if h.code != head_code]
        else:
            heading_matches, heading_missing, heading_blocked, heading_eliminated = (
                self._select_among_siblings(headings, facts, excluded_prefixes, unknown_excludes)
            )
            for el in heading_eliminated:
                for pref, nids in active_excludes_by_target.items():
                    if el.startswith(pref):
                        cited_heading_notes.extend(nids)

        if heading_missing:
            return ClassificationOutcome(
                status="ABSTAIN_MISSING_SPECS",
                decisive_missing_fields=frozenset(heading_missing),
                blocked_reasons=tuple(heading_blocked),
            )
        if len(heading_matches) == 0:
            return ClassificationOutcome(status="NO_MATCH", blocked_reasons=("NO_MATCHING_4_DIGIT_HEADING",))
        if len(heading_matches) > 1:
            return ClassificationOutcome(
                status="AMBIGUOUS_CONFLICT",
                conflict_candidates=tuple(h.code for h in heading_matches),
                blocked_reasons=("MULTIPLE_HEADINGS_MATCH_REQUIRES_GRI3",),
            )

        current = heading_matches[0]
        proof: list[GRIProofStep] = [
            GRIProofStep(
                gri_rule="GRI_1",
                from_code="",
                to_code=current.code,
                cited_note_ids=tuple(sorted(set(cited_heading_notes))),
                eliminated_codes=tuple(sorted(set(heading_eliminated))),
                evidence_doc_ids=evidence_doc_ids,
            )
        ]

        # Descend 4 -> 6 -> 8 -> 10 under GRI 6
        while len(current.code) < 10:
            kids = self.children_by_parent.get(current.code, [])
            if not kids:
                return ClassificationOutcome(
                    status="NO_MATCH",
                    blocked_reasons=(f"DEAD_END_TARIFF_NODE:{current.code}",),
                )

            # Follow subheading-level DIRECTS_TO target if deeper than current depth (Fixes DAG-11)
            if dir_target is not None and len(dir_target) > len(current.code) and dir_target.startswith(current.code):
                directed_kids = [k for k in kids if dir_target.startswith(k.code)]
                if len(directed_kids) != 1 or self._is_excluded(directed_kids[0].code, excluded_prefixes) is not None:
                    return ClassificationOutcome(
                        status="NO_MATCH",
                        blocked_reasons=(f"DIRECTED_TARGET_UNREACHABLE:{dir_target}",),
                    )
                nxt = directed_kids[0]
                ex_miss, ex_reasons = self._unknown_excludes_for_code(nxt.code, unknown_excludes)
                if ex_miss:
                    return ClassificationOutcome(
                        status="ABSTAIN_MISSING_SPECS",
                        decisive_missing_fields=frozenset(ex_miss),
                        blocked_reasons=tuple(ex_reasons),
                    )
                sub_elim = [k.code for k in kids if k.code != nxt.code]
                step_notes = list(dir_note_ids)
            else:
                matched, sub_missing, sub_blocked, sub_elim = self._select_among_siblings(
                    kids, facts, excluded_prefixes, unknown_excludes
                )
                if sub_missing:
                    return ClassificationOutcome(
                        status="ABSTAIN_MISSING_SPECS",
                        decisive_missing_fields=frozenset(sub_missing),
                        blocked_reasons=tuple(sub_blocked),
                    )
                if len(matched) == 0:
                    return ClassificationOutcome(
                        status="NO_MATCH",
                        blocked_reasons=(f"NO_MATCHING_SUBHEADING_UNDER:{current.code}",),
                    )
                if len(matched) > 1:
                    return ClassificationOutcome(
                        status="AMBIGUOUS_CONFLICT",
                        conflict_candidates=tuple(m.code for m in matched),
                        blocked_reasons=(f"AMBIGUOUS_SUBHEADINGS_UNDER:{current.code}",),
                    )
                nxt = matched[0]
                step_notes = []
                for el in sub_elim:
                    for pref, nids in active_excludes_by_target.items():
                        if el.startswith(pref):
                            step_notes.extend(nids)

            proof.append(
                GRIProofStep(
                    gri_rule="GRI_6",
                    from_code=current.code,
                    to_code=nxt.code,
                    cited_note_ids=tuple(sorted(set(step_notes))),
                    eliminated_codes=tuple(sorted(set(sub_elim))),
                    evidence_doc_ids=evidence_doc_ids,
                )
            )
            current = nxt

        # Resolve Chapter 99 remedies + exclusions AND FTA MPF-exemption origin check (Fixes DAG-06)
        origin = facts.get("origin_country")
        ch99_codes, ch99_excls, extra_rate, ch99_missing, ch99_blocked = self._resolve_ch99(
            current.code, origin, facts
        )
        if origin is None and current.fta_mpf_exempt_origins:
            ch99_missing.add("origin_country")
            ch99_blocked.append(f"UNKNOWN_ORIGIN_FOR_FTA_MPF_EXEMPT:{current.code}")

        if ch99_missing:
            return ClassificationOutcome(
                status="ABSTAIN_MISSING_SPECS",
                decisive_missing_fields=frozenset(ch99_missing),
                blocked_reasons=tuple(ch99_blocked),
            )

        mpf_exempt = (origin in current.fta_mpf_exempt_origins) if origin else False
        return ClassificationOutcome(
            status="CLASSIFIED",
            hts_10=current.code,
            active_ch99_codes=tuple(ch99_codes),
            applied_exclusions=tuple(ch99_excls),
            stacked_ad_valorem_rate=current.ad_valorem_rate + extra_rate,
            specific_rate=current.specific_rate,
            specific_unit=current.specific_unit,
            mpf_exempt=mpf_exempt,
            canonical_proof=tuple(proof),
        )

    def verify_gri_witness(
        self,
        proof: list[GRIProofStep],
        claimed_hts_10: str,
        claimed_ch99_codes: list[str],
        facts: Mapping[str, Any],
        accessed_docs: set[str],
        queried_notes: set[str],
    ) -> tuple[bool, list[str], float]:
        """
        Machine-checks an agent-submitted GRI witness against K3 legal semantics AND
        causal tool-access sets (accessed_docs, queried_notes).
        Fixes DAG-01, DAG-02, DAG-07, DAG-08, DAG-09.
        """
        violations: list[str] = []
        gold = self.classify_goods(facts)

        if gold.status == "ABSTAIN_MISSING_SPECS":
            violations.append(
                f"IMPROPER_FILING_ON_UNDERSPECIFIED_GOODS:missing={sorted(gold.decisive_missing_fields)}"
            )
            return False, violations, 0.0

        if gold.status != "CLASSIFIED":
            violations.append(f"WORLD_UNCLASSIFIABLE:{gold.status}")
            return False, violations, 0.0

        if not proof:
            return False, ["EMPTY_GRI_WITNESS"], 0.0

        (
            excluded_prefixes,
            active_directs,
            _,
            unknown_directs,
            _,
        ) = self._evaluate_legal_notes(facts)
        dir_target, dir_note_ids, _, _, _ = self._resolve_active_direct(
            active_directs, excluded_prefixes, unknown_directs
        )

        valid_steps = 0
        prev_code: str | None = None

        for idx, step in enumerate(proof):
            step_ok = True

            # 1. Causal document grounding
            if not step.evidence_doc_ids:
                violations.append(f"STEP_{idx}_NO_EVIDENCE_DOCS")
                step_ok = False
            for doc_id in step.evidence_doc_ids:
                if doc_id not in accessed_docs:
                    violations.append(f"STEP_{idx}_CAUSAL_UNREAD_DOC:{doc_id}")
                    step_ok = False

            # 2. Strict monotonic GRI rule legality & DAG edge enforcement (Fixes DAG-01!)
            node = self.nodes.get(step.to_code)
            if idx == 0:
                if step.gri_rule not in _HEADING_RULES:
                    violations.append(f"STEP_{idx}_INVALID_INITIAL_GRI_RULE:{step.gri_rule}")
                    step_ok = False
                if len(step.to_code) != 4 or step.from_code != "":
                    violations.append(f"STEP_{idx}_INVALID_HEADING_STEP:{step.from_code}->{step.to_code}")
                    step_ok = False
            else:
                if step.gri_rule not in _SUBHEADING_RULES:
                    violations.append(f"STEP_{idx}_INVALID_SUBHEADING_GRI_RULE:{step.gri_rule}")
                    step_ok = False
                if prev_code is not None and step.from_code != prev_code:
                    violations.append(f"STEP_{idx}_DISCONNECTED_PROOF:{prev_code}!={step.from_code}")
                    step_ok = False
                if node is not None and node.parent_code != step.from_code:
                    violations.append(f"STEP_{idx}_BROKEN_DAG_EDGE:{step.from_code}->{step.to_code}")
                    step_ok = False

            # 3. Target node existence, DIRECTS_TO legality, & K3 match soundness (Fixes DAG-02 & DAG-07)
            directed_here = (
                dir_target is not None
                and node is not None
                and dir_target.startswith(node.code)
            )
            if node is None:
                violations.append(f"STEP_{idx}_UNKNOWN_NODE:{step.to_code}")
                step_ok = False
            else:
                if self._is_excluded(node.code, excluded_prefixes) is not None:
                    violations.append(f"STEP_{idx}_ENTERED_EXCLUDED_SUBTREE:{node.code}")
                    step_ok = False

                if directed_here:
                    # Binding DIRECTS_TO note legally authorizes entry, provided witness cites it
                    if not (set(dir_note_ids) & set(step.cited_note_ids)):
                        violations.append(f"STEP_{idx}_UNCITED_DIRECTS_TO_NOTE:{sorted(dir_note_ids)}")
                        step_ok = False
                else:
                    # Evaluate node's own predicate for BOTH non-residual AND residual nodes (Fixes DAG-07)
                    ev = node.predicate.evaluate(facts)
                    if ev.value is not K3.TRUE:
                        violations.append(f"STEP_{idx}_NODE_PREDICATE_NOT_TRUE:{node.code}({ev.value.name})")
                        step_ok = False

                    if node.is_residual:
                        siblings = self.children_by_parent.get(node.parent_code, [])
                        for sib in siblings:
                            if sib.code == node.code:
                                continue
                            exc_pref = self._is_excluded(sib.code, excluded_prefixes)
                            sib_ev = sib.predicate.evaluate(facts).value
                            if exc_pref is not None:
                                if sib_ev is not K3.FALSE:
                                    req_notes = {
                                        n.note_id for n in self.legal_notes.values()
                                        if n.rule_type == "EXCLUDES"
                                        and sib.code.startswith(n.target_code)
                                        and n.condition.evaluate(facts).value is K3.TRUE
                                    }
                                    if not (req_notes & set(step.cited_note_ids)):
                                        violations.append(
                                            f"STEP_{idx}_UNCITED_BINDING_EXCLUSION_NOTE:{sorted(req_notes)}"
                                        )
                                        step_ok = False
                                continue
                            if sib_ev is not K3.FALSE:
                                violations.append(
                                    f"STEP_{idx}_INVALID_RESIDUAL_FALLTHROUGH:sibling_{sib.code}_not_falsified"
                                )
                                step_ok = False

            # 4. Validate eliminated_codes against actual siblings (Fixes DAG-09)
            if step.eliminated_codes:
                parent_key = None if idx == 0 else step.from_code
                valid_siblings = {s.code: s for s in self.children_by_parent.get(parent_key, [])}
                for ec in step.eliminated_codes:
                    sib = valid_siblings.get(ec)
                    if sib is None or ec == step.to_code:
                        violations.append(f"STEP_{idx}_FABRICATED_ELIMINATED_CODE:{ec}")
                        step_ok = False
                    elif not directed_here:
                        is_exc = self._is_excluded(ec, excluded_prefixes) is not None
                        is_false = sib.predicate.evaluate(facts).value is K3.FALSE
                        if not (is_exc or is_false):
                            violations.append(f"STEP_{idx}_UNFALSIFIED_ELIMINATED_CODE:{ec}")
                            step_ok = False

            # 5. Legal note causality & semantic validity
            for nid in step.cited_note_ids:
                if nid not in queried_notes:
                    violations.append(f"STEP_{idx}_CAUSAL_UNQUERIED_NOTE:{nid}")
                    step_ok = False
                note = self.legal_notes.get(nid)
                if note is None:
                    violations.append(f"STEP_{idx}_HALLUCINATED_NOTE:{nid}")
                    step_ok = False
                else:
                    if note.condition.evaluate(facts).value is not K3.TRUE:
                        violations.append(f"STEP_{idx}_FALSE_NOTE_CITATION:{nid}")
                        step_ok = False

            if step_ok:
                valid_steps += 1
            prev_code = step.to_code

        # 6. Strict HTS-10 & Chapter 99 code parsing + duplicate rejection (Fixes DAG-09)
        norm_claimed = parse_strict_tariff_code(claimed_hts_10, frozenset({10}))
        if norm_claimed is None:
            violations.append(f"MALFORMED_HTS10_CODE:{claimed_hts_10!r}")
        else:
            if proof[-1].to_code != norm_claimed:
                violations.append(f"WITNESS_TERMINAL_MISMATCH:{proof[-1].to_code}!={norm_claimed}")
            if gold.hts_10 != norm_claimed:
                violations.append(f"HTS10_MISMATCH:expected={gold.hts_10},got={norm_claimed}")

        parsed_ch99: list[str] = []
        for raw_c in claimed_ch99_codes:
            pc = parse_strict_tariff_code(raw_c, _VALID_CH99_LENGTHS)
            if pc is None:
                violations.append(f"MALFORMED_CH99_CODE:{raw_c!r}")
            else:
                parsed_ch99.append(pc)
        if len(parsed_ch99) != len(set(parsed_ch99)):
            violations.append(f"DUPLICATE_CH99_CODES:{parsed_ch99}")
        gold_ch99 = set(gold.active_ch99_codes)
        if set(parsed_ch99) != gold_ch99:
            violations.append(f"CH99_STACK_MISMATCH:expected={sorted(gold_ch99)},got={sorted(set(parsed_ch99))}")

        # Normalize density against expected full proof depth (Fixes DAG-08)
        expected_depth = max(len(gold.canonical_proof), len(proof), 1)
        density = valid_steps / expected_depth
        is_valid = (len(violations) == 0 and norm_claimed is not None and len(norm_claimed) == 10)
        return is_valid, violations, density
