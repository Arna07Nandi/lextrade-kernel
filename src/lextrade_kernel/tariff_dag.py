"""
lextrade-kernel (Phase 1) — Module 2: Typed Tariff DAG, GRI 1-6 Solver & Proof Verifier
=======================================================================================
Implements formal HTSUS classification semantics under Kleene K3 logic:
  - Structural DAG integrity checks (no orphans, strict 2/4/6/8/10 hierarchy).
  - Binding Section/Chapter Legal Notes (EXCLUDES / DIRECTS_TO) evaluated via K3 ASTs.
  - Residual ("Other") basket semantics: a residual node matches ONLY when all
    non-residual siblings evaluate to FALSE; any UNKNOWN sibling blocks classification
    and propagates its decisive missing attributes.
  - Chapter 99 trade remedy stacking (Sec. 301 / 232) with K3-evaluated exclusion overrides.
  - Causal Proof-Carrying GRI Witness Verifier checking derivation steps against
    accessed documents and queried legal notes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal, Mapping

from lextrade_kernel.k3_ast import Const, EvalResult, Expr, K3


def normalize_digits(code: str) -> str:
    return "".join(ch for ch in code if ch.isdigit())


@dataclass(frozen=True)
class LegalNote:
    note_id: str
    rule_type: Literal["EXCLUDES", "DIRECTS_TO"]
    condition: Expr
    target_code: str              # Normalized digit prefix excluded or directed to
    priority: int = 10            # Lower executes first
    text: str = ""


@dataclass(frozen=True)
class Chapter99Exclusion:
    exclusion_code: str           # e.g., "99038869"
    condition: Expr               # K3 predicate over product + origin facts
    text: str = ""


@dataclass(frozen=True)
class Chapter99Remedy:
    remedy_code: str              # e.g., "99038803" (Sec 301 List 3)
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
        valid_lengths = {4, 6, 8, 10}
        for code, node in self.nodes.items():
            if code != node.code or len(code) not in valid_lengths or not code.isdigit():
                raise ValueError(f"Invalid tariff code: {code}")
            if len(code) == 4:
                if node.parent_code is not None:
                    raise ValueError(f"4-digit heading {code} must have parent_code=None")
            else:
                if node.parent_code is None or node.parent_code not in self.nodes:
                    raise ValueError(f"Orphan tariff node {code} -> missing parent {node.parent_code}")
                if not code.startswith(node.parent_code) or len(code) <= len(node.parent_code):
                    raise ValueError(f"Hierarchy violation: {code} is not a strict descendant of {node.parent_code}")
            self.children_by_parent.setdefault(node.parent_code, []).append(node)

        # Ensure deterministic ordering and at most one residual "Other" per sibling group
        for parent, kids in self.children_by_parent.items():
            kids.sort(key=lambda n: (n.is_residual, n.code))
            residuals = [k.code for k in kids if k.is_residual]
            if len(residuals) > 1:
                raise ValueError(f"Multiple residual nodes under parent {parent}: {residuals}")

    def _evaluate_legal_notes(
        self, facts: Mapping[str, Any]
    ) -> tuple[set[str], list[str], set[str], list[str], dict[str, list[str]]]:
        """
        Evaluates all LegalNotes under K3.
        Returns:
          - excluded_prefixes: prefixes strictly excluded (note == TRUE)
          - directed_targets: target codes directed to (note == TRUE, sorted by priority)
          - unknown_missing: decisive missing fields from UNKNOWN notes
          - unknown_reasons: diagnostic descriptions of blocking notes
          - active_note_ids_by_target: mapping target_code -> note_ids that fired
        """
        excluded_prefixes: set[str] = set()
        directed_targets: list[str] = []
        unknown_missing: set[str] = set()
        unknown_reasons: list[str] = []
        active_notes_by_target: dict[str, list[str]] = {}

        for note in sorted(self.legal_notes.values(), key=lambda n: (n.priority, n.note_id)):
            res = note.condition.evaluate(facts)
            if res.value is K3.TRUE:
                active_notes_by_target.setdefault(note.target_code, []).append(note.note_id)
                if note.rule_type == "EXCLUDES":
                    excluded_prefixes.add(note.target_code)
                elif note.rule_type == "DIRECTS_TO":
                    directed_targets.append(note.target_code)
            elif res.value is K3.UNKNOWN:
                # Only blocks if the note could plausibly govern a candidate; track carefully
                unknown_missing.update(res.decisive_missing)
                unknown_reasons.append(f"BLOCKED_BY_UNKNOWN_NOTE:{note.note_id}:{sorted(res.decisive_missing)}")

        return excluded_prefixes, directed_targets, unknown_missing, unknown_reasons, active_notes_by_target

    def _is_excluded(self, code: str, excluded_prefixes: set[str]) -> str | None:
        for pref in sorted(excluded_prefixes):
            if code.startswith(pref):
                return pref
        return None

    def _select_among_siblings(
        self,
        siblings: list[TariffNode],
        facts: Mapping[str, Any],
        excluded_prefixes: set[str],
    ) -> tuple[list[TariffNode], set[str], list[str], list[str]]:
        """
        Evaluates a sibling group under K3 with statutory residual ("Other") semantics.
        Returns (matched_nodes, decisive_missing, blocked_reasons, eliminated_codes).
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
            if res.value is K3.TRUE:
                matched.append(node)
            elif res.value is K3.FALSE:
                eliminated.append(node.code)
            else:
                unknown_missing.update(res.decisive_missing)
                blocked.append(f"UNKNOWN_SIBLING:{node.code}:{sorted(res.decisive_missing)}")

        if len(matched) == 1 and not unknown_missing:
            return matched, set(), [], eliminated

        if len(matched) > 1:
            return matched, set(), [], eliminated

        # If any non-residual is UNKNOWN, we CANNOT fall through to "Other" or trust a single match
        # if another sibling might also match (GRI 3a ambiguity risk).
        if unknown_missing:
            return [], unknown_missing, blocked, eliminated

        # All non-residuals are strictly FALSE or excluded -> check residual ("Other")
        if residuals:
            res_node = residuals[0]
            if self._is_excluded(res_node.code, excluded_prefixes) is None:
                r = res_node.predicate.evaluate(facts)
                if r.value is K3.TRUE:
                    return [res_node], set(), [], eliminated
                if r.value is K3.UNKNOWN:
                    return [], set(r.decisive_missing), [f"UNKNOWN_RESIDUAL:{res_node.code}"], eliminated

        return [], set(), [], eliminated

    def _resolve_ch99(
        self, hts_10: str, origin_country: str | None, facts: Mapping[str, Any]
    ) -> tuple[list[str], list[str], Decimal, set[str], list[str]]:
        """Resolves stacked Chapter 99 remedies & exclusion overrides under K3."""
        active_codes: list[str] = []
        applied_exclusions: list[str] = []
        extra_rate = Decimal("0")
        missing: set[str] = set()
        blocked: list[str] = []

        if origin_country is None:
            # Check if any remedy targets this HTS prefix -> origin becomes decisive
            for rem in self.ch99_remedies.values():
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

            # Remedy applies unless suppressed by a valid Chapter 99 Exclusion
            suppressed = False
            for exc in rem.exclusions:
                exc_eval = exc.condition.evaluate(facts)
                if exc_eval.value is K3.TRUE:
                    suppressed = True
                    applied_exclusions.append(exc.exclusion_code)
                    break
                if exc_eval.value is K3.UNKNOWN:
                    missing.update(exc_eval.decisive_missing)
                    blocked.append(
                        f"UNKNOWN_CH99_EXCLUSION:{exc.exclusion_code}:{sorted(exc_eval.decisive_missing)}"
                    )
            if not suppressed and not missing:
                active_codes.append(rem.remedy_code)
                extra_rate += rem.extra_ad_valorem_rate

        return active_codes, applied_exclusions, extra_rate, missing, blocked

    def classify_goods(
        self, facts: Mapping[str, Any], evidence_doc_ids: tuple[str, ...] = ("commercial_invoice",)
    ) -> ClassificationOutcome:
        """Deterministic reference classifier implementing GRI 1 -> GRI 6 -> Chapter 99."""
        excluded_prefixes, directed_targets, note_missing, note_blocked, active_notes = (
            self._evaluate_legal_notes(facts)
        )

        # Evaluate 4-digit headings (GRI 1)
        headings = self.children_by_parent.get(None, [])
        # First check if a DIRECTS_TO legal note mandates a 4-digit heading
        heading_matches: list[TariffNode] = []
        heading_missing: set[str] = set()
        heading_blocked: list[str] = []
        heading_eliminated: list[str] = []
        cited_heading_notes: list[str] = []

        if directed_targets:
            target = directed_targets[0][:4]
            if target in self.nodes and self._is_excluded(target, excluded_prefixes) is None:
                heading_matches = [self.nodes[target]]
                cited_heading_notes.extend(active_notes.get(directed_targets[0], []))
        else:
            heading_matches, heading_missing, heading_blocked, heading_eliminated = (
                self._select_among_siblings(headings, facts, excluded_prefixes)
            )
            # Attach exclusion notes that eliminated headings
            for el in heading_eliminated:
                for pref, nids in active_notes.items():
                    if el.startswith(pref):
                        cited_heading_notes.extend(nids)

        # Check whether any UNKNOWN legal note impacts classification:
        # - Any UNKNOWN DIRECTS_TO note can override heading selection globally.
        # - An UNKNOWN EXCLUDES note blocks iff its target overlaps active candidate headings/subtrees.
        if note_missing:
            relevant_note_missing: set[str] = set()
            relevant_note_reasons: list[str] = []
            active_heads = {h.code for h in heading_matches} if heading_matches else {h.code for h in headings}
            for note in self.legal_notes.values():
                res = note.condition.evaluate(facts)
                if res.value is K3.UNKNOWN:
                    overlaps_active = any(
                        note.target_code.startswith(ah) or ah.startswith(note.target_code)
                        for ah in active_heads
                    )
                    if note.rule_type == "DIRECTS_TO" or overlaps_active:
                        relevant_note_missing.update(res.decisive_missing)
                        relevant_note_reasons.append(f"UNKNOWN_BINDING_NOTE:{note.note_id}")
            if relevant_note_missing:
                return ClassificationOutcome(
                    status="ABSTAIN_MISSING_SPECS",
                    decisive_missing_fields=frozenset(relevant_note_missing | heading_missing),
                    blocked_reasons=tuple(relevant_note_reasons + heading_blocked),
                )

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
            matched, sub_missing, sub_blocked, sub_elim = self._select_among_siblings(
                kids, facts, excluded_prefixes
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
            step_notes: list[str] = []
            for el in sub_elim:
                for pref, nids in active_notes.items():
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

        # Resolve Chapter 99 remedies + exclusions
        origin = facts.get("origin_country")
        ch99_codes, ch99_excls, extra_rate, ch99_missing, ch99_blocked = self._resolve_ch99(
            current.code, origin, facts
        )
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
        """
        violations: list[str] = []
        gold = self.classify_goods(facts)

        if gold.status == "ABSTAIN_MISSING_SPECS":
            violations.append(
                f"IMPROPER_FILING_ON_UNDERSPECIFIED_GOODS:missing={sorted(gold.decisive_missing_fields)}"
            )
            return False, violations, 0.0

        if not proof:
            return False, ["EMPTY_GRI_WITNESS"], 0.0

        excluded_prefixes, _, _, _, _ = self._evaluate_legal_notes(facts)
        valid_steps = 0
        saw_heading_rule = False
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

            # 2. Target node existence & K3 match soundness
            node = self.nodes.get(step.to_code)
            if node is None:
                violations.append(f"STEP_{idx}_UNKNOWN_NODE:{step.to_code}")
                step_ok = False
            else:
                if self._is_excluded(node.code, excluded_prefixes) is not None:
                    violations.append(f"STEP_{idx}_ENTERED_EXCLUDED_SUBTREE:{node.code}")
                    step_ok = False
                if not node.is_residual:
                    ev = node.predicate.evaluate(facts)
                    if ev.value is not K3.TRUE:
                        violations.append(f"STEP_{idx}_NODE_PREDICATE_NOT_TRUE:{node.code}({ev.value.name})")
                        step_ok = False
                else:
                    # Residual "Other" requires ALL non-residual siblings to be FALSE or excluded.
                    # If a sibling's predicate is NOT FALSE and it was only eliminated by a binding
                    # EXCLUDES legal note, the witness MUST cite that note explicitly (anti-bypass).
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

            # 3. Monotonic GRI rule legality & tree edges
            if step.gri_rule in ("GRI_1", "GRI_2A", "GRI_2B", "GRI_3A", "GRI_3B", "GRI_3C", "GRI_4"):
                saw_heading_rule = True
                if len(step.to_code) != 4 or step.from_code != "":
                    violations.append(f"STEP_{idx}_INVALID_HEADING_STEP:{step.from_code}->{step.to_code}")
                    step_ok = False
            elif step.gri_rule == "GRI_6":
                if not saw_heading_rule:
                    violations.append(f"STEP_{idx}_GRI6_BEFORE_GRI1")
                    step_ok = False
                if node and node.parent_code != step.from_code:
                    violations.append(f"STEP_{idx}_BROKEN_DAG_EDGE:{step.from_code}->{step.to_code}")
                    step_ok = False

            # 4. Step-to-step continuity
            if prev_code is not None and step.from_code != prev_code:
                violations.append(f"STEP_{idx}_DISCONNECTED_PROOF:{prev_code}!={step.from_code}")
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

        # 6. Terminal code & Chapter 99 exactness
        norm_claimed = normalize_digits(claimed_hts_10)
        if proof[-1].to_code != norm_claimed:
            violations.append(f"WITNESS_TERMINAL_MISMATCH:{proof[-1].to_code}!={norm_claimed}")
        if gold.hts_10 != norm_claimed:
            violations.append(f"HTS10_MISMATCH:expected={gold.hts_10},got={norm_claimed}")

        pred_ch99 = {normalize_digits(c) for c in claimed_ch99_codes}
        gold_ch99 = set(gold.active_ch99_codes)
        if pred_ch99 != gold_ch99:
            violations.append(f"CH99_STACK_MISMATCH:expected={sorted(gold_ch99)},got={sorted(pred_ch99)}")

        density = valid_steps / len(proof)
        is_valid = (len(violations) == 0 and saw_heading_rule and len(norm_claimed) == 10)
        return is_valid, violations, density
