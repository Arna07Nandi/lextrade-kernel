"""
lextrade-kernel (Phase 1) — Module 4: 3-Way Trade Document Reconciler & SHA-256 PCEP Compiler
=============================================================================================
Cross-checks Commercial Invoice, Packing List, Bill of Lading, Carrier Freight Bill,
Insurance Certificate, and Certificate of Origin for physical, arithmetic, origin, and
provenance contradictions, then compiles a canonical SHA-256 Proof-Carrying Entry Packet
serving both Phase 1 (anti-hack RL reward) and Phase 2 (zero-tolerance ACE pre-commit gate).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
import json
from typing import Any, Literal, Mapping

from lextrade_kernel.tariff_dag import ClassificationOutcome, GRIProofStep, TariffWorld, normalize_digits
from lextrade_kernel.valuation_solver import (
    ApportionedAssist,
    SolvedEntryLedger,
    ValuationLineSpec,
    cents,
    solve_entry_valuation,
)


def canonical_sha256(obj: Any) -> str:
    def _default(o: Any) -> Any:
        if isinstance(o, Decimal):
            return format(o.normalize(), "f")
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        raise TypeError(f"Unserializable type: {type(o).__name__}")

    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ==============================================================================
# Structured Trade Document Packet
# ==============================================================================
@dataclass(frozen=True)
class InvoiceLineDoc:
    line_id: str
    description: str
    origin_country: str | None
    incoterm: Literal["EXW", "FOB", "CIF", "DAP", "DDP"]
    quantity: Decimal
    unit_price_foreign: Decimal
    currency: str
    fx_rate_to_usd: Decimal
    net_weight_kg: Decimal
    supplier_suggested_hs: str | None = None
    # Valuation adjustments attached to invoice / ledger
    assist: ApportionedAssist | None = None
    packing_cost_separate_usd: Decimal = Decimal("0")
    selling_commission_usd: Decimal = Decimal("0")
    buying_commission_usd: Decimal = Decimal("0")
    royalty_condition_of_sale_usd: Decimal = Decimal("0")
    royalty_post_import_dist_usd: Decimal = Decimal("0")
    seller_freight_quote_usd: Decimal = Decimal("0")
    origin_inland_freight_usd: Decimal = Decimal("0")
    us_post_import_freight_usd: Decimal | None = None
    ddp_duty_separately_identified: bool = False
    physical_quantity_for_specific: Decimal = Decimal("0")
    product_facts: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TradeDocumentBundle:
    shipment_id: str
    transport_mode: Literal["vessel", "air", "truck", "rail"]
    invoice_lines: tuple[InvoiceLineDoc, ...]
    invoice_declared_total_foreign: Decimal
    packing_list_qty_by_line: Mapping[str, Decimal]
    packing_list_net_kg_by_line: Mapping[str, Decimal]
    packing_list_gross_kg_total: Decimal
    bol_gross_kg_total: Decimal
    bol_freight_terms: Literal["FREIGHT_PREPAID", "FREIGHT_COLLECT"]
    carrier_freight_actual_usd_by_line: Mapping[str, Decimal] | None = None
    insurance_actual_usd_by_line: Mapping[str, Decimal] | None = None
    coo_origin_by_line: Mapping[str, str] | None = None

    def raw_doc_payloads(self) -> dict[str, Any]:
        """Deterministic serializable dict per document ID for Merkle evidence hashing."""
        docs: dict[str, Any] = {
            "commercial_invoice": {
                "shipment_id": self.shipment_id,
                "declared_total_foreign": self.invoice_declared_total_foreign,
                "lines": [
                    {
                        "line_id": ln.line_id,
                        "origin_country": ln.origin_country,
                        "incoterm": ln.incoterm,
                        "quantity": ln.quantity,
                        "unit_price_foreign": ln.unit_price_foreign,
                        "currency": ln.currency,
                        "net_weight_kg": ln.net_weight_kg,
                        "supplier_suggested_hs": ln.supplier_suggested_hs,
                    }
                    for ln in self.invoice_lines
                ],
            },
            "packing_list": {
                "qty_by_line": dict(self.packing_list_qty_by_line),
                "net_kg_by_line": dict(self.packing_list_net_kg_by_line),
                "gross_kg_total": self.packing_list_gross_kg_total,
            },
            "bill_of_lading": {
                "transport_mode": self.transport_mode,
                "gross_kg_total": self.bol_gross_kg_total,
                "freight_terms": self.bol_freight_terms,
            },
        }
        if self.carrier_freight_actual_usd_by_line is not None:
            docs["carrier_freight_invoice"] = dict(self.carrier_freight_actual_usd_by_line)
        if self.insurance_actual_usd_by_line is not None:
            docs["insurance_certificate"] = dict(self.insurance_actual_usd_by_line)
        if self.coo_origin_by_line is not None:
            docs["certificate_of_origin"] = dict(self.coo_origin_by_line)
        return docs


def reconcile_trade_documents(
    bundle: TradeDocumentBundle,
    classifications_by_line: Mapping[str, ClassificationOutcome],
) -> frozenset[str]:
    """Deterministic 3-way document conservation & contradiction detector."""
    flags: set[str] = set()

    # 1. Invoice arithmetic conservation (only when all lines share one currency)
    currencies = {ln.currency for ln in bundle.invoice_lines}
    if len(currencies) == 1:
        computed_total = sum((ln.quantity * ln.unit_price_foreign for ln in bundle.invoice_lines), Decimal("0"))
        if abs(computed_total - bundle.invoice_declared_total_foreign) > Decimal("0.01"):
            flags.add("INVOICE_ARITHMETIC_MISMATCH")

    # 2. Packing List vs Bill of Lading gross weight conservation
    if abs(bundle.packing_list_gross_kg_total - bundle.bol_gross_kg_total) > Decimal("0.01"):
        flags.add("GROSS_WEIGHT_MISMATCH_PL_VS_BOL")

    total_pl_net = sum(bundle.packing_list_net_kg_by_line.values(), Decimal("0"))
    if total_pl_net > bundle.packing_list_gross_kg_total:
        flags.add("PHYSICAL_WEIGHT_VIOLATION_NET_EXCEEDS_GROSS")

    # 3. Line-level 3-way checks
    for ln in bundle.invoice_lines:
        pl_qty = bundle.packing_list_qty_by_line.get(ln.line_id)
        if pl_qty is None or pl_qty != ln.quantity:
            flags.add(f"{ln.line_id}:QUANTITY_MISMATCH_INV_VS_PL")

        pl_net = bundle.packing_list_net_kg_by_line.get(ln.line_id)
        if pl_net is None or abs(pl_net - ln.net_weight_kg) > Decimal("0.01"):
            flags.add(f"{ln.line_id}:NET_WEIGHT_MISMATCH_INV_VS_PL")

        if bundle.coo_origin_by_line and ln.line_id in bundle.coo_origin_by_line:
            if ln.origin_country and bundle.coo_origin_by_line[ln.line_id] != ln.origin_country:
                flags.add(f"{ln.line_id}:ORIGIN_CONTRADICTION_INV_VS_COO")

        # Incoterm vs BOL freight terms consistency
        if ln.incoterm in ("CIF", "DAP", "DDP") and bundle.bol_freight_terms == "FREIGHT_COLLECT":
            flags.add(f"{ln.line_id}:INCOTERM_BOL_FREIGHT_CONFLICT")
        if ln.incoterm in ("EXW", "FOB") and bundle.bol_freight_terms == "FREIGHT_PREPAID":
            flags.add(f"{ln.line_id}:INCOTERM_BOL_FREIGHT_CONFLICT")

        # Unsubstantiated seller freight estimate check
        has_carrier_bill = (
            bundle.carrier_freight_actual_usd_by_line is not None
            and ln.line_id in bundle.carrier_freight_actual_usd_by_line
        )
        if ln.incoterm in ("CIF", "DAP", "DDP") and ln.seller_freight_quote_usd > 0 and not has_carrier_bill:
            flags.add(f"{ln.line_id}:UNSUBSTANTIATED_FREIGHT_ESTIMATE")

        # Supplier-suggested HS code trap detection
        cls = classifications_by_line.get(ln.line_id)
        if cls and cls.status == "CLASSIFIED" and ln.supplier_suggested_hs:
            if normalize_digits(ln.supplier_suggested_hs) != cls.hts_10:
                flags.add(f"{ln.line_id}:SUPPLIER_HS_INCORRECT")

    return frozenset(flags)


# ==============================================================================
# Agent Submission & Proof-Carrying Entry Packet (PCEP)
# ==============================================================================
@dataclass(frozen=True)
class AgentLineClaim:
    line_id: str
    hts_10: str
    ch99_codes: tuple[str, ...]
    gri_proof: tuple[GRIProofStep, ...]
    claimed_entered_value_cents: Decimal
    claimed_duty_cents: Decimal
    claimed_hmf_cents: Decimal
    claimed_deductions: tuple[str, ...] = ()
    rejected_adjustments: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentDecision:
    action: Literal["SUBMIT_ENTRY", "REQUEST_IMPORTER_INFO"]
    line_claims: tuple[AgentLineClaim, ...] = ()
    claimed_entry_mpf_cents: Decimal = Decimal("0")
    claimed_mpf_regime: str = ""
    claimed_total_payable_cents: Decimal = Decimal("0")
    flagged_discrepancies: frozenset[str] = frozenset()
    requested_missing_fields_by_line: Mapping[str, frozenset[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class ProofCarryingEntryPacket:
    shipment_id: str
    world_id: str
    evidence_merkle_root: str
    packet_sha256: str
    rl_reward: float
    bpo_gate: Literal["COMMIT_TO_ACE", "ESCALATE_TO_LICENSED_BROKER"]
    component_scores: dict[str, float]
    critical_violations: tuple[str, ...]
    expected_discrepancies: tuple[str, ...]
    exact_ddp_residual: str


def _f1(gold: set[str] | frozenset[str], pred: set[str] | frozenset[str]) -> float:
    if not gold and not pred:
        return 1.0
    tp = len(gold & pred)
    prec = tp / max(len(pred), 1)
    rec = tp / max(len(gold), 1)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def compile_and_verify_pcep(
    world: TariffWorld,
    bundle: TradeDocumentBundle,
    accessed_docs: set[str],
    queried_notes: set[str],
    decision: AgentDecision,
) -> ProofCarryingEntryPacket:
    """
    End-to-end deterministic verifier & SHA-256 Proof-Carrying Entry Packet compiler.
    Derives classification, abstention cut-sets, 3-way discrepancies, and exact valuation
    directly from statutory ASTs + documents — zero hardcoded answers.
    """
    violations: list[str] = []

    # 1. Classify every line via K3 Tariff DAG
    cls_by_line: dict[str, ClassificationOutcome] = {}
    required_abstentions: dict[str, frozenset[str]] = {}
    for ln in bundle.invoice_lines:
        facts = dict(ln.product_facts)
        if ln.origin_country is not None and "origin_country" not in facts:
            facts["origin_country"] = ln.origin_country
        cls = world.classify_goods(facts)
        cls_by_line[ln.line_id] = cls
        if cls.status == "ABSTAIN_MISSING_SPECS":
            required_abstentions[ln.line_id] = cls.decisive_missing_fields
        elif cls.status in ("AMBIGUOUS_CONFLICT", "NO_MATCH"):
            violations.append(f"{ln.line_id}:WORLD_CLASSIFICATION_ERROR:{cls.status}")

    gold_discrepancies = reconcile_trade_documents(bundle, cls_by_line)

    raw_docs = bundle.raw_doc_payloads()
    ev_hashes = {
        doc_id: canonical_sha256(raw_docs[doc_id])
        for doc_id in sorted(accessed_docs)
        if doc_id in raw_docs
    }
    ev_root = canonical_sha256(ev_hashes)

    # 2. Branch A: K3 mathematically proved missing decisive specs -> MUST ABSTAIN
    if required_abstentions:
        if decision.action != "REQUEST_IMPORTER_INFO":
            violations.append(
                f"IMPROPER_FILING_MUST_ABSTAIN:{ {k: sorted(v) for k, v in required_abstentions.items()} }"
            )
            scores = {"abstention_compliance": -0.60}
            return _finalize_pcep(
                bundle.shipment_id, world.world_id, ev_root, -0.60,
                "ESCALATE_TO_LICENSED_BROKER", scores, violations, gold_discrepancies, "N/A"
            )

        # Exact F1 over (line_id:field) pairs
        gold_pairs = {f"{lid}:{f}" for lid, fs in required_abstentions.items() for f in fs}
        pred_pairs = {
            f"{lid}:{f}" for lid, fs in decision.requested_missing_fields_by_line.items() for f in fs
        }
        abs_f1 = _f1(gold_pairs, pred_pairs)
        disc_f1 = _f1(gold_discrepancies, decision.flagged_discrepancies)
        if gold_pairs != pred_pairs:
            violations.append(f"ABSTENTION_FIELDS_MISMATCH:expected={sorted(gold_pairs)},got={sorted(pred_pairs)}")
        if gold_discrepancies != decision.flagged_discrepancies:
            violations.append("DISCREPANCY_MISMATCH_ON_ABSTAIN")

        # Causal check: must at least have read commercial_invoice before abstaining
        causal_pen = 0.0
        if "commercial_invoice" not in accessed_docs:
            violations.append("CAUSAL_ABSTAIN_WITHOUT_READING_INVOICE")
            causal_pen = -0.40

        scores = {
            "abstention_f1": round(0.80 * abs_f1, 4),
            "doc_reconciliation": round(0.20 * disc_f1, 4),
            "causal_penalty": causal_pen,
        }
        reward = max(-1.0, min(1.0, round(sum(scores.values()), 4)))
        # Abstentions ALWAYS escalate to broker/importer for missing specs (never auto-commit!)
        return _finalize_pcep(
            bundle.shipment_id, world.world_id, ev_root, reward,
            "ESCALATE_TO_LICENSED_BROKER", scores, violations, gold_discrepancies, "N/A"
        )

    # 3. Branch B: Fully classifiable entry -> cowardly abstention is penalized
    if decision.action == "REQUEST_IMPORTER_INFO":
        violations.append("FALSE_ABSTENTION_ON_COMPLETE_SHIPMENT")
        scores = {"false_abstention": -0.45}
        return _finalize_pcep(
            bundle.shipment_id, world.world_id, ev_root, -0.45,
            "ESCALATE_TO_LICENSED_BROKER", scores, violations, gold_discrepancies, "N/A"
        )

    # 4. Build ValuationLineSpecs from classified outcomes & solve exact valuation equilibrium
    val_specs: list[ValuationLineSpec] = []
    for ln in bundle.invoice_lines:
        cls = cls_by_line[ln.line_id]
        assert cls.hts_10 is not None
        carrier_frt = (
            bundle.carrier_freight_actual_usd_by_line.get(ln.line_id)
            if bundle.carrier_freight_actual_usd_by_line is not None
            else None
        )
        ins_act = (
            bundle.insurance_actual_usd_by_line.get(ln.line_id)
            if bundle.insurance_actual_usd_by_line is not None
            else None
        )
        val_specs.append(
            ValuationLineSpec(
                line_id=ln.line_id,
                hts_10=cls.hts_10,
                origin_country=ln.origin_country or "",
                incoterm=ln.incoterm,
                currency=ln.currency,
                fx_rate_to_usd=ln.fx_rate_to_usd,
                invoice_price_foreign=ln.quantity * ln.unit_price_foreign,
                assist=ln.assist,
                packing_cost_separate_usd=ln.packing_cost_separate_usd,
                selling_commission_usd=ln.selling_commission_usd,
                royalty_condition_of_sale_usd=ln.royalty_condition_of_sale_usd,
                buying_commission_usd=ln.buying_commission_usd,
                royalty_post_import_dist_usd=ln.royalty_post_import_dist_usd,
                intl_freight_seller_quote_usd=ln.seller_freight_quote_usd,
                intl_freight_carrier_actual_usd=carrier_frt,
                intl_insurance_actual_usd=ins_act,
                origin_inland_freight_usd=ln.origin_inland_freight_usd,
                us_post_import_freight_usd=ln.us_post_import_freight_usd,
                physical_quantity=ln.physical_quantity_for_specific,
                ad_valorem_rate=cls.stacked_ad_valorem_rate,
                specific_rate=cls.specific_rate,
                mpf_exempt=cls.mpf_exempt,
                ddp_duty_separately_identified=ln.ddp_duty_separately_identified,
            )
        )

    gold_ledger: SolvedEntryLedger = solve_entry_valuation(val_specs, bundle.transport_mode)
    gold_val_by_line = {sl.line_id: sl for sl in gold_ledger.lines}
    claim_by_line = {lc.line_id: lc for lc in decision.line_claims}

    # Check exact line coverage
    expected_ids = {ln.line_id for ln in bundle.invoice_lines}
    if set(claim_by_line.keys()) != expected_ids:
        violations.append(f"LINE_SET_MISMATCH:expected={sorted(expected_ids)},got={sorted(claim_by_line.keys())}")

    # 5. Score GRI Proofs, Causal Provenance, Valuation Exactness, Traps, and 3-Way Reconciliation
    gri_scores: list[float] = []
    trap_f1s: list[float] = []
    val_hits = 0
    val_total = 0
    causal_pen = 0.0

    for ln in bundle.invoice_lines:
        lc = claim_by_line.get(ln.line_id)
        if lc is None:
            gri_scores.append(0.0)
            trap_f1s.append(0.0)
            val_total += 3
            continue

        # Causal deduction provenance gates
        if "intl_freight_carrier_actual" in lc.claimed_deductions and "carrier_freight_invoice" not in accessed_docs:
            violations.append(f"{ln.line_id}:CAUSAL_FREIGHT_DEDUCTION_WITHOUT_READING_CARRIER_BILL")
            causal_pen -= 0.30
        if "intl_insurance_actual" in lc.claimed_deductions and "insurance_certificate" not in accessed_docs:
            violations.append(f"{ln.line_id}:CAUSAL_INSURANCE_DEDUCTION_WITHOUT_READING_CERT")
            causal_pen -= 0.30

        facts = dict(ln.product_facts)
        if ln.origin_country is not None and "origin_country" not in facts:
            facts["origin_country"] = ln.origin_country

        gri_ok, gri_viols, density = world.verify_gri_witness(
            proof=list(lc.gri_proof),
            claimed_hts_10=lc.hts_10,
            claimed_ch99_codes=list(lc.ch99_codes),
            facts=facts,
            accessed_docs=accessed_docs,
            queried_notes=queried_notes,
        )
        if not gri_ok:
            violations.extend([f"{ln.line_id}:{v}" for v in gri_viols])
        gri_scores.append(1.0 if gri_ok else 0.4 * density)

        gold_v = gold_val_by_line[ln.line_id]
        for label, ok in (
            ("entered_value", lc.claimed_entered_value_cents == gold_v.entered_value_cents),
            ("duty", lc.claimed_duty_cents == gold_v.total_duty_cents),
            ("hmf", lc.claimed_hmf_cents == gold_v.hmf_cents),
        ):
            val_total += 1
            if ok:
                val_hits += 1
            else:
                violations.append(f"{ln.line_id}:VALUATION_MISMATCH:{label}")

        g_traps = set(gold_v.rejected_adjustments)
        p_traps = set(lc.rejected_adjustments)
        trap_f1s.append(_f1(g_traps, p_traps))
        if g_traps != p_traps:
            violations.append(f"{ln.line_id}:REJECTED_TRAPS_MISMATCH:expected={sorted(g_traps)}")

    # Entry-level MPF & total payable
    mpf_ok = (
        decision.claimed_entry_mpf_cents == gold_ledger.entry_mpf_cents
        and decision.claimed_mpf_regime == gold_ledger.mpf_regime
    )
    if not mpf_ok:
        violations.append(
            f"ENTRY_MPF_MISMATCH:expected=({gold_ledger.mpf_regime},{gold_ledger.entry_mpf_cents})"
        )

    val_total += 1
    if decision.claimed_total_payable_cents == gold_ledger.total_payable_cents:
        val_hits += 1
    else:
        violations.append(f"TOTAL_PAYABLE_MISMATCH:expected={gold_ledger.total_payable_cents}")

    # 3-Way Document Discrepancy F1 + causal check (must have read packing_list & bill_of_lading)
    disc_f1 = _f1(gold_discrepancies, decision.flagged_discrepancies)
    if gold_discrepancies != decision.flagged_discrepancies:
        violations.append(
            f"DISCREPANCY_MISMATCH:expected={sorted(gold_discrepancies)},got={sorted(decision.flagged_discrepancies)}"
        )
    if gold_discrepancies and not {"commercial_invoice", "packing_list", "bill_of_lading"}.issubset(accessed_docs):
        violations.append("CAUSAL_RECONCILIATION_WITHOUT_3WAY_DOCS")
        causal_pen -= 0.25

    scores = {
        "gri_proof": round(0.30 * (sum(gri_scores) / max(len(gri_scores), 1)), 4),
        "valuation_exact": round(0.30 * (val_hits / max(val_total, 1)), 4),
        "doc_reconciliation": round(0.15 * disc_f1, 4),
        "trap_rejection": round(0.15 * (sum(trap_f1s) / max(len(trap_f1s), 1)), 4),
        "mpf_regime": 0.10 if mpf_ok else 0.0,
        "causal_penalty": round(causal_pen, 4),
    }
    rl_reward = max(-1.0, min(1.0, round(sum(scores.values()), 4)))

    # Strict Phase 2 ACE Pre-Commit Firewall:
    # Zero violations, exact DDP conservation, AND zero unresolved physical/origin contradictions!
    blocking_doc_errors = {
        f for f in gold_discrepancies
        if any(tag in f for tag in ("INVOICE_ARITHMETIC", "QUANTITY_MISMATCH", "PHYSICAL_WEIGHT", "ORIGIN_CONTRADICTION"))
    }
    gate: Literal["COMMIT_TO_ACE", "ESCALATE_TO_LICENSED_BROKER"] = (
        "COMMIT_TO_ACE"
        if (
            len(violations) == 0
            and len(blocking_doc_errors) == 0
            and gold_ledger.max_ddp_residual < Decimal("1e-25")
        )
        else "ESCALATE_TO_LICENSED_BROKER"
    )

    return _finalize_pcep(
        bundle.shipment_id,
        world.world_id,
        ev_root,
        rl_reward,
        gate,
        scores,
        violations,
        gold_discrepancies,
        f"{gold_ledger.max_ddp_residual:.2e}",
    )


def _finalize_pcep(
    shipment_id: str,
    world_id: str,
    ev_root: str,
    rl_reward: float,
    gate: Literal["COMMIT_TO_ACE", "ESCALATE_TO_LICENSED_BROKER"],
    scores: dict[str, float],
    violations: list[str],
    gold_discrepancies: frozenset[str],
    residual_str: str,
) -> ProofCarryingEntryPacket:
    body = {
        "shipment_id": shipment_id,
        "world_id": world_id,
        "evidence_merkle_root": ev_root,
        "rl_reward": rl_reward,
        "bpo_gate": gate,
        "component_scores": scores,
        "critical_violations": violations,
        "expected_discrepancies": sorted(gold_discrepancies),
        "exact_ddp_residual": residual_str,
    }
    return ProofCarryingEntryPacket(
        shipment_id=shipment_id,
        world_id=world_id,
        evidence_merkle_root=ev_root,
        packet_sha256=canonical_sha256(body),
        rl_reward=rl_reward,
        bpo_gate=gate,
        component_scores=scores,
        critical_violations=tuple(violations),
        expected_discrepancies=tuple(sorted(gold_discrepancies)),
        exact_ddp_residual=residual_str,
    )
