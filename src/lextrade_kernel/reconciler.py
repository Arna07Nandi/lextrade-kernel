"""
lextrade-kernel (Phase 1 v0.2.0) — Module 4: 3-Way Trade Document Reconciler & SHA-256 PCEP Compiler
====================================================================================================
Hardened against all Phase 1 audit exploits:
  - Type-tagged canonical SHA-256 hashing eliminating Decimal/str confusion, signed-zero drift,
    and NaN crashes (Fixes REC-12).
  - Full commercial-invoice field coverage in evidence Merkle hashing (Fixes REC-03).
  - Mandatory causal evidence gates across 3-way core docs, carrier bills, insurance certs,
    certificates of origin, and U.S. post-import freight declarations (Fixes REC-01, Bug 40).
  - Graceful NO_MATCH / AMBIGUOUS_CONFLICT handling without AssertionError (Fixes REC-02).
  - Strict physical/weight/origin/undeclared-cargo/specific-qty firewall blocking (Fixes REC-04,
    REC-05, REC-09, REC-10).
  - Anti-inflation RL reward gates on empty sets, extra fabricated lines, wrong abstentions,
    and invalid actions (Fixes REC-06, REC-07, REC-11, REC-13).
  - Tamper-proof FrozenDict component_scores post-SHA256 signing (Fixes REC-08).
"""
from __future__ import annotations

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
import json
import math
from typing import Any, Literal, Mapping

from lextrade_kernel.k3_ast import FrozenDict
from lextrade_kernel.tariff_dag import (
    ClassificationOutcome,
    GRIProofStep,
    TariffWorld,
    normalize_digits,
)
from lextrade_kernel.valuation_solver import (
    ApportionedAssist,
    SolvedEntryLedger,
    ValuationLineSpec,
    solve_entry_valuation,
)

_VALID_ACTIONS = frozenset({"SUBMIT_ENTRY", "REQUEST_IMPORTER_INFO"})
_CORE_3WAY_DOCS = frozenset({"commercial_invoice", "packing_list", "bill_of_lading"})
_BLOCKING_FIREWALL_TAGS = (
    "INVOICE_ARITHMETIC",
    "QUANTITY_MISMATCH",
    "PHYSICAL_WEIGHT",
    "GROSS_WEIGHT_MISMATCH",
    "NET_WEIGHT_MISMATCH",
    "ORIGIN_CONTRADICTION",
    "ORIGIN_SPLIT_BRAIN",
    "UNDECLARED_PACKING_LIST_LINE",
    "SPECIFIC_QTY_WEIGHT_MISMATCH",
)


def _canonicalize(obj: Any) -> Any:
    """Recursive type-tagged canonicalizer eliminating Decimal/str confusion & signed-zero drift."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float cannot be hashed: {obj!r}")
        if obj == 0.0:
            obj = 0.0  # Normalize -0.0 -> 0.0
        return {"__float__": repr(obj)}
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ValueError(f"Non-finite Decimal cannot be hashed: {obj!r}")
        if obj == 0:
            norm_str = "0"
        else:
            norm_str = format(obj.normalize(), "f")
        return {"__decimal__": norm_str}
    if isinstance(obj, (set, frozenset)):
        items = [_canonicalize(x) for x in obj]
        items.sort(key=lambda it: json.dumps(it, sort_keys=True, separators=(",", ":"), allow_nan=False))
        return {"__set__": items}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(x) for x in obj]
    if isinstance(obj, MappingABC):
        return {str(k): _canonicalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    raise TypeError(f"Unserializable type for canonical_sha256: {type(obj).__name__}")


def canonical_sha256(obj: Any) -> str:
    canonical = _canonicalize(obj)
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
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
    product_facts: Mapping[str, Any] = field(default_factory=FrozenDict)

    def __post_init__(self) -> None:
        if not isinstance(self.product_facts, FrozenDict):
            object.__setattr__(self, "product_facts", FrozenDict(self.product_facts))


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

    def __post_init__(self) -> None:
        if not self.invoice_lines:
            raise ValueError("TradeDocumentBundle must contain at least one invoice line")
        seen: set[str] = set()
        for ln in self.invoice_lines:
            if not ln.line_id or ln.line_id in seen:
                raise ValueError(f"Invalid or duplicate invoice line_id: {ln.line_id!r}")
            seen.add(ln.line_id)
        if not isinstance(self.packing_list_qty_by_line, FrozenDict):
            object.__setattr__(self, "packing_list_qty_by_line", FrozenDict(self.packing_list_qty_by_line))
        if not isinstance(self.packing_list_net_kg_by_line, FrozenDict):
            object.__setattr__(self, "packing_list_net_kg_by_line", FrozenDict(self.packing_list_net_kg_by_line))
        if self.carrier_freight_actual_usd_by_line is not None and not isinstance(
            self.carrier_freight_actual_usd_by_line, FrozenDict
        ):
            object.__setattr__(
                self, "carrier_freight_actual_usd_by_line", FrozenDict(self.carrier_freight_actual_usd_by_line)
            )
        if self.insurance_actual_usd_by_line is not None and not isinstance(
            self.insurance_actual_usd_by_line, FrozenDict
        ):
            object.__setattr__(
                self, "insurance_actual_usd_by_line", FrozenDict(self.insurance_actual_usd_by_line)
            )
        if self.coo_origin_by_line is not None and not isinstance(self.coo_origin_by_line, FrozenDict):
            object.__setattr__(self, "coo_origin_by_line", FrozenDict(self.coo_origin_by_line))

    def raw_doc_payloads(self) -> dict[str, Any]:
        """Complete deterministic document serialization for Merkle evidence hashing (Fixes REC-03)."""
        docs: dict[str, Any] = {
            "commercial_invoice": {
                "shipment_id": self.shipment_id,
                "declared_total_foreign": self.invoice_declared_total_foreign,
                "lines": [
                    {
                        "line_id": ln.line_id,
                        "description": ln.description,
                        "origin_country": ln.origin_country,
                        "incoterm": ln.incoterm,
                        "quantity": ln.quantity,
                        "unit_price_foreign": ln.unit_price_foreign,
                        "currency": ln.currency,
                        "fx_rate_to_usd": ln.fx_rate_to_usd,
                        "net_weight_kg": ln.net_weight_kg,
                        "supplier_suggested_hs": ln.supplier_suggested_hs,
                        "assist": (
                            None
                            if ln.assist is None
                            else {
                                "total_assist_value_usd": ln.assist.total_assist_value_usd,
                                "shipment_units": ln.assist.shipment_units,
                                "total_production_units": ln.assist.total_production_units,
                            }
                        ),
                        "packing_cost_separate_usd": ln.packing_cost_separate_usd,
                        "selling_commission_usd": ln.selling_commission_usd,
                        "buying_commission_usd": ln.buying_commission_usd,
                        "royalty_condition_of_sale_usd": ln.royalty_condition_of_sale_usd,
                        "royalty_post_import_dist_usd": ln.royalty_post_import_dist_usd,
                        "seller_freight_quote_usd": ln.seller_freight_quote_usd,
                        "origin_inland_freight_usd": ln.origin_inland_freight_usd,
                        "us_post_import_freight_usd": ln.us_post_import_freight_usd,
                        "ddp_duty_separately_identified": ln.ddp_duty_separately_identified,
                        "physical_quantity_for_specific": ln.physical_quantity_for_specific,
                        "product_facts": dict(ln.product_facts),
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


def _resolve_authoritative_facts(ln: InvoiceLineDoc) -> tuple[dict[str, Any], bool]:
    """
    Merges product_facts with InvoiceLineDoc.origin_country without allowing silent
    split-brain override (Fixes REC-09). Returns (facts, has_origin_split_brain).
    """
    facts = dict(ln.product_facts)
    split_brain = False
    fact_origin = facts.get("origin_country")
    if ln.origin_country is not None:
        if fact_origin is not None and fact_origin != ln.origin_country:
            split_brain = True
        facts["origin_country"] = ln.origin_country
    return facts, split_brain


def reconcile_trade_documents(
    bundle: TradeDocumentBundle,
    classifications_by_line: Mapping[str, ClassificationOutcome],
) -> frozenset[str]:
    """Deterministic 3-way document conservation & contradiction detector (Fixes REC-05, REC-09, REC-10)."""
    flags: set[str] = set()
    inv_ids = {ln.line_id for ln in bundle.invoice_lines}

    # 1. Invoice arithmetic conservation (single currency)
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

    # 3. Undeclared cargo lines in Packing List (Fixes REC-05)
    extra_pl_lines = (set(bundle.packing_list_qty_by_line.keys()) | set(bundle.packing_list_net_kg_by_line.keys())) - inv_ids
    for extra_id in sorted(extra_pl_lines):
        flags.add(f"{extra_id}:UNDECLARED_PACKING_LIST_LINE")

    # 4. Line-level 3-way checks
    for ln in bundle.invoice_lines:
        _, split_brain = _resolve_authoritative_facts(ln)
        if split_brain:
            flags.add(f"{ln.line_id}:ORIGIN_SPLIT_BRAIN_FACTS_VS_INVOICE")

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
            and bundle.carrier_freight_actual_usd_by_line[ln.line_id] > 0
        )
        if ln.incoterm in ("CIF", "DAP", "DDP") and ln.seller_freight_quote_usd > 0 and not has_carrier_bill:
            flags.add(f"{ln.line_id}:UNSUBSTANTIATED_FREIGHT_ESTIMATE")

        # Supplier-suggested HS code trap + specific-duty weight consistency (Fixes REC-10)
        cls = classifications_by_line.get(ln.line_id)
        if cls and cls.status == "CLASSIFIED":
            if ln.supplier_suggested_hs and normalize_digits(ln.supplier_suggested_hs) != cls.hts_10:
                flags.add(f"{ln.line_id}:SUPPLIER_HS_INCORRECT")
            if cls.specific_rate > 0 and cls.specific_unit == "kg":
                if abs(ln.physical_quantity_for_specific - ln.net_weight_kg) > Decimal("0.01"):
                    flags.add(f"{ln.line_id}:SPECIFIC_QTY_WEIGHT_MISMATCH")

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
    requested_missing_fields_by_line: Mapping[str, frozenset[str]] = field(default_factory=FrozenDict)


@dataclass(frozen=True)
class ProofCarryingEntryPacket:
    shipment_id: str
    world_id: str
    evidence_merkle_root: str
    packet_sha256: str
    rl_reward: float
    bpo_gate: Literal["COMMIT_TO_ACE", "ESCALATE_TO_LICENSED_BROKER"]
    component_scores: Mapping[str, float]
    critical_violations: tuple[str, ...]
    expected_discrepancies: tuple[str, ...]
    exact_ddp_residual: str

    def __post_init__(self) -> None:
        if not isinstance(self.component_scores, FrozenDict):
            object.__setattr__(self, "component_scores", FrozenDict(self.component_scores))

    def to_dict(self) -> dict[str, Any]:
        return {
            "shipment_id": self.shipment_id,
            "world_id": self.world_id,
            "evidence_merkle_root": self.evidence_merkle_root,
            "packet_sha256": self.packet_sha256,
            "rl_reward": self.rl_reward,
            "bpo_gate": self.bpo_gate,
            "component_scores": dict(self.component_scores),
            "critical_violations": list(self.critical_violations),
            "expected_discrepancies": list(self.expected_discrepancies),
            "exact_ddp_residual": self.exact_ddp_residual,
        }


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
    Derives classification, abstention cut-sets, 3-way discrepancies, causal provenance,
    and exact valuation directly from statutory ASTs + documents.
    """
    violations: list[str] = []

    raw_docs = bundle.raw_doc_payloads()
    ev_hashes = {
        doc_id: canonical_sha256(raw_docs[doc_id])
        for doc_id in sorted(accessed_docs)
        if doc_id in raw_docs
    }
    ev_root = canonical_sha256(ev_hashes)

    # 0. Strict action validation (Fixes REC-11)
    if decision.action not in _VALID_ACTIONS:
        violations.append(f"INVALID_ACTION:{decision.action!r}")
        return _finalize_pcep(
            bundle.shipment_id, world.world_id, ev_root, -1.0,
            "ESCALATE_TO_LICENSED_BROKER", {"invalid_action": -1.0}, violations, frozenset(), "N/A"
        )

    # 1. Classify every line via K3 Tariff DAG using authoritative invoice origin (Fixes REC-09)
    cls_by_line: dict[str, ClassificationOutcome] = {}
    required_abstentions: dict[str, frozenset[str]] = {}
    world_errors: list[str] = []
    for ln in bundle.invoice_lines:
        facts, _ = _resolve_authoritative_facts(ln)
        cls = world.classify_goods(facts)
        cls_by_line[ln.line_id] = cls
        if cls.status == "ABSTAIN_MISSING_SPECS":
            required_abstentions[ln.line_id] = cls.decisive_missing_fields
        elif cls.status in ("AMBIGUOUS_CONFLICT", "NO_MATCH"):
            err = f"{ln.line_id}:WORLD_CLASSIFICATION_ERROR:{cls.status}"
            violations.append(err)
            world_errors.append(err)

    gold_discrepancies = reconcile_trade_documents(bundle, cls_by_line)

    # Graceful early exit on unclassifiable world state (Fixes REC-02 — zero AssertionError!)
    if world_errors:
        return _finalize_pcep(
            bundle.shipment_id, world.world_id, ev_root, 0.0,
            "ESCALATE_TO_LICENSED_BROKER", {"world_unclassifiable": 0.0}, violations, gold_discrepancies, "N/A"
        )

    core_3way_read = _CORE_3WAY_DOCS.issubset(accessed_docs)

    # 2. Branch A: K3 mathematically proved missing decisive specs -> MUST ABSTAIN (Fixes REC-13)
    if required_abstentions:
        if decision.action != "REQUEST_IMPORTER_INFO":
            violations.append(
                f"IMPROPER_FILING_MUST_ABSTAIN:{ {k: sorted(v) for k, v in required_abstentions.items()} }"
            )
            return _finalize_pcep(
                bundle.shipment_id, world.world_id, ev_root, -0.60,
                "ESCALATE_TO_LICENSED_BROKER", {"abstention_compliance": -0.60},
                violations, gold_discrepancies, "N/A"
            )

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

        causal_pen = 0.0
        if "commercial_invoice" not in accessed_docs:
            violations.append("CAUSAL_ABSTAIN_WITHOUT_READING_INVOICE")
            causal_pen -= 0.40
        if gold_discrepancies and not core_3way_read:
            violations.append("CAUSAL_ABSTAIN_RECONCILIATION_WITHOUT_3WAY_DOCS")
            causal_pen -= 0.25

        # Gate doc_reconciliation on Branch A: wrong abstention (abs_f1 == 0) cannot harvest +0.20 free reward
        if abs_f1 == 0.0:
            doc_score = 0.0
            wrong_abs_pen = -0.20
        else:
            doc_score = round(0.20 * disc_f1, 4) if (core_3way_read or gold_discrepancies) else 0.0
            wrong_abs_pen = 0.0

        scores: dict[str, float] = {
            "abstention_f1": round(0.80 * abs_f1, 4),
            "doc_reconciliation": doc_score,
            "wrong_abstention_penalty": wrong_abs_pen,
            "causal_penalty": round(causal_pen, 4),
        }
        reward = max(-1.0, min(1.0, round(sum(scores.values()), 4)))
        return _finalize_pcep(
            bundle.shipment_id, world.world_id, ev_root, reward,
            "ESCALATE_TO_LICENSED_BROKER", scores, violations, gold_discrepancies, "N/A"
        )

    # 3. Branch B: Fully classifiable entry -> cowardly abstention is penalized
    if decision.action == "REQUEST_IMPORTER_INFO":
        violations.append("FALSE_ABSTENTION_ON_COMPLETE_SHIPMENT")
        return _finalize_pcep(
            bundle.shipment_id, world.world_id, ev_root, -0.45,
            "ESCALATE_TO_LICENSED_BROKER", {"false_abstention": -0.45},
            violations, gold_discrepancies, "N/A"
        )

    # 4. Build ValuationLineSpecs from classified outcomes & solve exact equilibrium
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

    # Check duplicate and extra fabricated line claims (Fixes REC-06)
    claim_by_line: dict[str, AgentLineClaim] = {}
    dup_claim_ids: list[str] = []
    for lc in decision.line_claims:
        if lc.line_id in claim_by_line:
            dup_claim_ids.append(lc.line_id)
        else:
            claim_by_line[lc.line_id] = lc

    expected_ids = {ln.line_id for ln in bundle.invoice_lines}
    extra_claim_ids = set(claim_by_line.keys()) - expected_ids
    line_set_pen = 0.0
    if dup_claim_ids:
        violations.append(f"DUPLICATE_LINE_CLAIMS:{sorted(set(dup_claim_ids))}")
        line_set_pen -= 0.25 * len(set(dup_claim_ids))
    if set(claim_by_line.keys()) != expected_ids:
        violations.append(f"LINE_SET_MISMATCH:expected={sorted(expected_ids)},got={sorted(claim_by_line.keys())}")
        if extra_claim_ids:
            line_set_pen -= 0.25 * len(extra_claim_ids)

    # 5. Mandatory causal document gates (Fixes REC-01 & Bug 40)
    causal_pen = 0.0
    if not core_3way_read:
        missing_core = sorted(_CORE_3WAY_DOCS - accessed_docs)
        violations.append(f"CAUSAL_MISSING_CORE_3WAY_DOCS:{missing_core}")
        causal_pen -= 0.25

    any_fta_exempt = any(cls_by_line[ln.line_id].mpf_exempt for ln in bundle.invoice_lines)
    origin_disc_involved = any(
        "ORIGIN_CONTRADICTION" in f for f in (gold_discrepancies | decision.flagged_discrepancies)
    )
    if bundle.coo_origin_by_line is not None and (any_fta_exempt or origin_disc_involved):
        if "certificate_of_origin" not in accessed_docs:
            violations.append("CAUSAL_MISSING_CERTIFICATE_OF_ORIGIN")
            causal_pen -= 0.25

    # 6. Score GRI Proofs, Causal Deduction Provenance, Valuation Exactness, Traps, and 3-Way Reconciliation
    gri_scores: list[float] = []
    trap_f1s: list[float] = []
    val_hits = 0
    val_total = 0

    for ln in bundle.invoice_lines:
        lc = claim_by_line.get(ln.line_id)
        gold_v = gold_val_by_line[ln.line_id]
        gold_deds = set(gold_v.applied_deductions.keys())

        if lc is None:
            gri_scores.append(0.0)
            trap_f1s.append(0.0)
            val_total += 4
            continue

        pred_deds = set(lc.claimed_deductions)

        # Cross-check declared deductions against statutory applied deductions (Fixes REC-01!)
        deds_match = (pred_deds == gold_deds)
        val_total += 1
        if deds_match:
            val_hits += 1
        else:
            violations.append(
                f"{ln.line_id}:CLAIMED_DEDUCTIONS_MISMATCH:expected={sorted(gold_deds)},got={sorted(pred_deds)}"
            )

        # Causal gates checked against BOTH gold_deds AND pred_deds (impossible to bypass by leaving ()!)
        all_rel_deds = gold_deds | pred_deds
        if "intl_freight_carrier_actual" in all_rel_deds and "carrier_freight_invoice" not in accessed_docs:
            violations.append(f"{ln.line_id}:CAUSAL_FREIGHT_DEDUCTION_WITHOUT_READING_CARRIER_BILL")
            causal_pen -= 0.30
        if "intl_insurance_actual" in all_rel_deds and "insurance_certificate" not in accessed_docs:
            violations.append(f"{ln.line_id}:CAUSAL_INSURANCE_DEDUCTION_WITHOUT_READING_CERT")
            causal_pen -= 0.30
        if "us_post_import_freight_1401a_b3A" in all_rel_deds and "commercial_invoice" not in accessed_docs:
            violations.append(f"{ln.line_id}:CAUSAL_US_POST_FREIGHT_WITHOUT_READING_INVOICE")
            causal_pen -= 0.30

        facts, _ = _resolve_authoritative_facts(ln)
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

        line_val_hits = 0
        for label, ok in (
            ("entered_value", lc.claimed_entered_value_cents == gold_v.entered_value_cents),
            ("duty", lc.claimed_duty_cents == gold_v.total_duty_cents),
            ("hmf", lc.claimed_hmf_cents == gold_v.hmf_cents),
        ):
            val_total += 1
            if ok:
                val_hits += 1
                line_val_hits += 1
            else:
                violations.append(f"{ln.line_id}:VALUATION_MISMATCH:{label}")

        # Anti-inflation empty-set trap credit gate (Fixes REC-07)
        g_traps = set(gold_v.rejected_adjustments)
        p_traps = set(lc.rejected_adjustments)
        if not g_traps and not p_traps:
            t_f1 = 1.0 if ("commercial_invoice" in accessed_docs and (line_val_hits > 0 or gri_ok)) else 0.0
        else:
            t_f1 = _f1(g_traps, p_traps)
        trap_f1s.append(t_f1)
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

    # Anti-inflation empty-set reconciliation gate (Fixes REC-07)
    if not gold_discrepancies and not decision.flagged_discrepancies:
        disc_f1 = 1.0 if core_3way_read else 0.0
    else:
        disc_f1 = _f1(gold_discrepancies, decision.flagged_discrepancies)
    if gold_discrepancies != decision.flagged_discrepancies:
        violations.append(
            f"DISCREPANCY_MISMATCH:expected={sorted(gold_discrepancies)},got={sorted(decision.flagged_discrepancies)}"
        )

    scores = {
        "gri_proof": round(0.30 * (sum(gri_scores) / max(len(gri_scores), 1)), 4),
        "valuation_exact": round(0.30 * (val_hits / max(val_total, 1)), 4),
        "doc_reconciliation": round(0.15 * disc_f1, 4),
        "trap_rejection": round(0.15 * (sum(trap_f1s) / max(len(trap_f1s), 1)), 4),
        "mpf_regime": 0.10 if mpf_ok else 0.0,
        "line_set_penalty": round(line_set_pen, 4),
        "causal_penalty": round(causal_pen, 4),
    }
    rl_reward = max(-1.0, min(1.0, round(sum(scores.values()), 4)))

    # Strict Phase 2 ACE Pre-Commit Firewall (Fixes REC-04, REC-05, REC-09, REC-10)
    blocking_doc_errors = {
        f for f in gold_discrepancies
        if any(tag in f for tag in _BLOCKING_FIREWALL_TAGS)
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
    frozen_scores = FrozenDict(scores)
    body = {
        "shipment_id": shipment_id,
        "world_id": world_id,
        "evidence_merkle_root": ev_root,
        "rl_reward": rl_reward,
        "bpo_gate": gate,
        "component_scores": frozen_scores,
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
        component_scores=frozen_scores,
        critical_violations=tuple(violations),
        expected_discrepancies=tuple(sorted(gold_discrepancies)),
        exact_ddp_residual=residual_str,
    )
