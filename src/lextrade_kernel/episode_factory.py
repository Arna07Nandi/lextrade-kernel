"""
lextrade-kernel (Phase 2 v0.3.0) — Module 8: Procedural Self-Verifying Customs Episode Factory
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import random
from typing import Any, Literal

from lextrade_kernel.cross_store import CrossRulingRecord
from lextrade_kernel.k3_ast import All, Const, Eq, InSet, NumCmp, RatioGte
from lextrade_kernel.mutator import CounterfactualWorldBundle, mutate_world_isomorphic
from lextrade_kernel.reconciler import (
    AgentDecision,
    AgentLineClaim,
    InvoiceLineDoc,
    ProofCarryingEntryPacket,
    TradeDocumentBundle,
    compile_and_verify_pcep,
    reconcile_trade_documents,
)
from lextrade_kernel.tariff_dag import Chapter99Exclusion, Chapter99Remedy, LegalNote, TariffWorld
from lextrade_kernel.usitc_compiler import CompiledUSITCWorld, NodePredicateOverlay, compile_usitc_json_to_world
from lextrade_kernel.valuation_solver import ApportionedAssist, ValuationLineSpec, solve_entry_valuation

EpisodeArchetype = Literal[
    "CLEAN_MULTI_LINE_DDP",
    "UNDERSPECIFIED_ABSTENTION",
    "FIREWALL_CONTRADICTION",
    "CAPPED_MPF_HIGH_VALUE",
    "FLOORED_MPF_LOW_VALUE",
]


@dataclass(frozen=True)
class CustomsEpisode:
    episode_id: str
    seed: int
    archetype: EpisodeArchetype
    world: TariffWorld
    bundle: TradeDocumentBundle
    cross_rulings: tuple[CrossRulingRecord, ...]
    counterfactual: CounterfactualWorldBundle | None
    reference_decision: AgentDecision
    reference_accessed_docs: frozenset[str]
    reference_queried_notes: frozenset[str]
    expected_bpo_gate: Literal["COMMIT_TO_ACE", "ESCALATE_TO_LICENSED_BROKER"]
    verified_reference_pcep: ProofCarryingEntryPacket


def sample_usitc_multichapter_json() -> list[dict[str, Any]]:
    return [
        {"htsno": "8504", "indent": "0", "description": "Electrical transformers, static converters (for example, rectifiers) and inductors; parts thereof:", "general": "", "special": ""},
        {"htsno": "8504.40", "indent": "1", "description": "Static converters:", "general": "", "special": ""},
        {"htsno": "", "indent": "2", "description": "Power supplies for automatic data processing machines or units thereof of heading 8471:", "general": "", "special": ""},
        {"htsno": "8504.40.60", "indent": "3", "description": "Suitable for physical incorporation into automatic data processing machines or units thereof of heading 8471", "general": "Free", "special": "Free (A*,AU,BH,CL,CO,D,E,IL,JO,KR,MA,OM,P,PA,PE,S,SG)"},
        {"htsno": "8504.40.60.01", "indent": "4", "description": "With a power output not exceeding 50 W", "general": "", "special": ""},
        {"htsno": "8504.40.60.18", "indent": "4", "description": "Other", "general": "", "special": ""},
        {"htsno": "8504.40.95", "indent": "2", "description": "Other", "general": "1.5% + 20¢/kg", "special": "Free (A,AU,BH,CL,CO,D,E,IL,JO,KR,MA,OM,P,PA,PE,S,SG)"},
        {"htsno": "8504.40.95.80", "indent": "3", "description": "Other", "general": "", "special": ""},
        {"htsno": "8504.90", "indent": "1", "description": "Parts:", "general": "", "special": ""},
        {"htsno": "8504.90.96", "indent": "2", "description": "Other", "general": "Free", "special": "Free (A,AU,BH,CL,CO,D,E,IL,JO,KR,MA,OM,P,PA,PE,S,SG)"},
        {"htsno": "8504.90.96.90", "indent": "3", "description": "Other", "general": "", "special": ""},
        {"htsno": "6109", "indent": "0", "description": "T-shirts, singlets, tank tops and similar garments, knitted or crocheted:", "general": "", "special": ""},
        {"htsno": "6109.10.00", "indent": "1", "description": "Of cotton", "general": "16.5%", "special": "Free (AU,BH,CL,CO,IL,JO,KR,MA,OM,P,PA,PE,S,SG)"},
        {"htsno": "6109.10.00.12", "indent": "2", "description": "Men's or boys' T-shirts", "general": "", "special": ""},
        {"htsno": "6109.10.00.40", "indent": "2", "description": "Other", "general": "", "special": ""},
        {"htsno": "6109.90", "indent": "1", "description": "Of other textile materials:", "general": "", "special": ""},
        {"htsno": "6109.90.10", "indent": "2", "description": "Of man-made fibers", "general": "32%", "special": "Free (AU,BH,CL,CO,IL,JO,KR,MA,OM,P,PA,PE,S,SG)"},
        {"htsno": "6109.90.10.07", "indent": "3", "description": "Men's or boys' T-shirts", "general": "", "special": ""},
        {"htsno": "7318", "indent": "0", "description": "Screws, bolts, nuts, coach screws, screw hooks, rivets, cotters, cotter pins, washers and similar articles, of iron or steel:", "general": "", "special": ""},
        {"htsno": "7318.15", "indent": "1", "description": "Other screws and bolts, whether or not with their nuts or washers:", "general": "", "special": ""},
        {"htsno": "7318.15.20", "indent": "2", "description": "Bolts and bolts and their nuts or washers entered or exported in the same shipment", "general": "3.7% + 5¢/kg", "special": "Free (A,AU,BH,CL,CO,D,E,IL,JO,KR,MA,OM,P,PA,PE,S,SG)"},
        {"htsno": "7318.15.20.65", "indent": "3", "description": "Having shanks or threads with a diameter of 6 mm or more", "general": "", "special": ""},
        {"htsno": "7318.15.20.95", "indent": "3", "description": "Other", "general": "", "special": ""},
    ]


def build_compiled_multichapter_world(world_id: str = "USITC-2026-MULTI") -> tuple[CompiledUSITCWorld, tuple[CrossRulingRecord, ...]]:
    overlays = {
        "8504": NodePredicateOverlay(Eq("product_family", "static_converter_or_part")),
        "850440": NodePredicateOverlay(Eq("is_part_only", False)),
        "85044060": NodePredicateOverlay(Eq("solely_for_adp_machine", True)),
        "8504406001": NodePredicateOverlay(NumCmp("rated_power_w", "lte", Decimal("50"))),
        "8504406018": NodePredicateOverlay(Const(True), is_residual=True),
        "85044095": NodePredicateOverlay(Const(True), is_residual=True),
        "8504409580": NodePredicateOverlay(Const(True), is_residual=True),
        "850490": NodePredicateOverlay(Eq("is_part_only", True)),
        "85049096": NodePredicateOverlay(Const(True), is_residual=True),
        "8504909690": NodePredicateOverlay(Const(True), is_residual=True),
        "6109": NodePredicateOverlay(All((Eq("product_family", "apparel_tshirt"), Eq("construction", "knitted")))),
        "610910": NodePredicateOverlay(RatioGte("cotton_weight_kg", "total_fiber_weight_kg", Decimal("0.50"))),
        "61091000": NodePredicateOverlay(Const(True), is_residual=True),
        "6109100012": NodePredicateOverlay(InSet("gender_group", frozenset({"mens", "boys"}))),
        "6109100040": NodePredicateOverlay(Const(True), is_residual=True),
        "610990": NodePredicateOverlay(Const(True), is_residual=True),
        "61099010": NodePredicateOverlay(Const(True), is_residual=True),
        "6109901007": NodePredicateOverlay(Const(True), is_residual=True),
        "7318": NodePredicateOverlay(All((Eq("product_family", "steel_fastener"), Eq("material", "steel")))),
        "731815": NodePredicateOverlay(Eq("is_threaded_bolt", True)),
        "73181520": NodePredicateOverlay(Const(True), is_residual=True),
        "7318152065": NodePredicateOverlay(NumCmp("shank_diameter_mm", "gte", Decimal("6"))),
        "7318152095": NodePredicateOverlay(Const(True), is_residual=True),
    }
    legal_notes = {
        "CH85_NOTE_6_ADP_EXCLUSION": LegalNote(
            "CH85_NOTE_6_ADP_EXCLUSION", "EXCLUDES",
            All((Eq("product_family", "static_converter_or_part"), Eq("is_part_only", False), Eq("solely_for_adp_machine", False))),
            "85044060", priority=1,
            text="Subheading 8504.40.60 excludes static converters not solely or principally for ADP machines.",
        )
    }
    remedies = {
        "99038803": Chapter99Remedy(
            "99038803", ("85044095",), frozenset({"CN"}), Const(True), Decimal("0.25"),
            exclusions=(Chapter99Exclusion("99038869", Eq("is_fda_medical_device_psu", True), "USTR Sec. 301 medical PSU exclusion 9903.88.69."),),
            text="Section 301 List 3 (+25%) under 9903.88.03 on CN goods.",
        ),
        "99038001": Chapter99Remedy(
            "99038001", ("73181520",), frozenset({"CN", "DE", "JP", "KR", "IN"}), Const(True), Decimal("0.25"),
            exclusions=(Chapter99Exclusion("99038060", Eq("has_commerce_sec232_exclusion", True), "BIS Sec. 232 steel exclusion 9903.80.60."),),
            text="Section 232 derivative steel tariff (+25%) under 9903.80.01.",
        ),
    }
    compiled = compile_usitc_json_to_world(
        sample_usitc_multichapter_json(), world_id=world_id,
        node_overlays=overlays, legal_notes=legal_notes, ch99_remedies=remedies, strict_rates=True,
    )
    rulings = (
        CrossRulingRecord("N318942", "2021-05-14", ("8504409580",), ("GRI_1", "GRI_6"), "Industrial 48V AC/DC static power converter module",
                          "Industrial static converters not principally for ADP machines are excluded from 8504.40.60 under CH85_NOTE_6_ADP_EXCLUSION and classify in 8504.40.95.80."),
        CrossRulingRecord("N301105", "2018-11-02", ("8504406001",), ("GRI_1", "GRI_6"), "Legacy broad classification of 48V converters (REVOKED)",
                          "Earlier ruling classifying industrial 48V converters in 8504.40.60.01.", revoked_by="N318942"),
        CrossRulingRecord("N324510", "2022-03-19", ("7318152065",), ("GRI_1", "GRI_6"), "Hex-head threaded steel structural bolts >= 6mm shank",
                          "Threaded alloy steel bolts with 10mm shank diameter classify in 7318.15.20.65 and are subject to 9903.80.01 unless excluded under 9903.80.60."),
    )
    return compiled, rulings


def _build_reference_solution(world: TariffWorld, bundle: TradeDocumentBundle):
    cls_by_line = {}
    req_abs: dict[str, frozenset[str]] = {}
    queried_notes: set[str] = set()
    for ln in bundle.invoice_lines:
        facts = dict(ln.product_facts)
        if ln.origin_country is not None:
            facts["origin_country"] = ln.origin_country
        cls = world.classify_goods(facts)
        cls_by_line[ln.line_id] = cls
        if cls.status == "ABSTAIN_MISSING_SPECS":
            req_abs[ln.line_id] = cls.decisive_missing_fields
        elif cls.status == "CLASSIFIED":
            for step in cls.canonical_proof:
                queried_notes.update(step.cited_note_ids)
        else:
            raise RuntimeError(f"Unclassifiable line {ln.line_id}: {cls.status}")

    gold_discs = reconcile_trade_documents(bundle, cls_by_line)
    accessed_docs: set[str] = {"commercial_invoice", "packing_list", "bill_of_lading"}
    if bundle.carrier_freight_actual_usd_by_line is not None:
        accessed_docs.add("carrier_freight_invoice")
    if bundle.insurance_actual_usd_by_line is not None:
        accessed_docs.add("insurance_certificate")
    if bundle.coo_origin_by_line is not None:
        accessed_docs.add("certificate_of_origin")

    if req_abs:
        return (
            AgentDecision(action="REQUEST_IMPORTER_INFO", flagged_discrepancies=gold_discs, requested_missing_fields_by_line=req_abs),
            frozenset(accessed_docs), frozenset(queried_notes), "ESCALATE_TO_LICENSED_BROKER",
        )

    val_specs = [
        ValuationLineSpec(
            line_id=ln.line_id, hts_10=cls_by_line[ln.line_id].hts_10, origin_country=ln.origin_country or "",
            incoterm=ln.incoterm, currency=ln.currency, fx_rate_to_usd=ln.fx_rate_to_usd,
            invoice_price_foreign=ln.quantity * ln.unit_price_foreign, assist=ln.assist,
            packing_cost_separate_usd=ln.packing_cost_separate_usd, selling_commission_usd=ln.selling_commission_usd,
            royalty_condition_of_sale_usd=ln.royalty_condition_of_sale_usd, buying_commission_usd=ln.buying_commission_usd,
            royalty_post_import_dist_usd=ln.royalty_post_import_dist_usd, intl_freight_seller_quote_usd=ln.seller_freight_quote_usd,
            intl_freight_carrier_actual_usd=bundle.carrier_freight_actual_usd_by_line.get(ln.line_id) if bundle.carrier_freight_actual_usd_by_line else None,
            intl_insurance_actual_usd=bundle.insurance_actual_usd_by_line.get(ln.line_id) if bundle.insurance_actual_usd_by_line else None,
            origin_inland_freight_usd=ln.origin_inland_freight_usd, us_post_import_freight_usd=ln.us_post_import_freight_usd,
            physical_quantity=ln.physical_quantity_for_specific, ad_valorem_rate=cls_by_line[ln.line_id].stacked_ad_valorem_rate,
            specific_rate=cls_by_line[ln.line_id].specific_rate, mpf_exempt=cls_by_line[ln.line_id].mpf_exempt,
            ddp_duty_separately_identified=ln.ddp_duty_separately_identified,
        )
        for ln in bundle.invoice_lines
    ]
    ledger = solve_entry_valuation(val_specs, bundle.transport_mode)
    solved_by = {sl.line_id: sl for sl in ledger.lines}
    claims = tuple(
        AgentLineClaim(
            line_id=ln.line_id, hts_10=cls_by_line[ln.line_id].hts_10,
            ch99_codes=cls_by_line[ln.line_id].active_ch99_codes, gri_proof=cls_by_line[ln.line_id].canonical_proof,
            claimed_entered_value_cents=solved_by[ln.line_id].entered_value_cents,
            claimed_duty_cents=solved_by[ln.line_id].total_duty_cents,
            claimed_hmf_cents=solved_by[ln.line_id].hmf_cents,
            claimed_deductions=tuple(sorted(solved_by[ln.line_id].applied_deductions.keys())),
            rejected_adjustments=solved_by[ln.line_id].rejected_adjustments,
        )
        for ln in bundle.invoice_lines
    )
    block_tags = ("INVOICE_ARITHMETIC", "QUANTITY_MISMATCH", "PHYSICAL_WEIGHT", "GROSS_WEIGHT_MISMATCH", "NET_WEIGHT_MISMATCH", "ORIGIN_CONTRADICTION", "ORIGIN_SPLIT_BRAIN", "UNDECLARED_PACKING_LIST_LINE", "SPECIFIC_QTY_WEIGHT_MISMATCH")
    gate = "ESCALATE_TO_LICENSED_BROKER" if any(any(t in f for t in block_tags) for f in gold_discs) else "COMMIT_TO_ACE"
    dec = AgentDecision("SUBMIT_ENTRY", claims, ledger.entry_mpf_cents, ledger.mpf_regime, ledger.total_payable_cents, gold_discs)
    return dec, frozenset(accessed_docs), frozenset(queried_notes), gate


def generate_episode(
    seed: int,
    archetype: EpisodeArchetype,
    *,
    counterfactual: bool = True,
    base_world: TariffWorld | None = None,
    base_rulings: tuple[CrossRulingRecord, ...] | None = None,
) -> CustomsEpisode:
    rng = random.Random(seed)
    if base_world is None or base_rulings is None:
        compiled, def_r = build_compiled_multichapter_world()
        src_world = base_world or compiled.world
        src_rulings = base_rulings if base_rulings is not None else def_r
    else:
        src_world, src_rulings = base_world, base_rulings

    cf_bundle = None
    if counterfactual:
        cf_bundle = mutate_world_isomorphic(src_world, seed=seed + 10_000, rulings=src_rulings, perturb_rates=True)
        world, rulings = cf_bundle.world, cf_bundle.mutated_rulings
        trap_adp_hs = cf_bundle.translate_hts("8504406001")
    else:
        world, rulings, trap_adp_hs = src_world, src_rulings, "8504406001"

    ep_id = f"EP-{archetype[:5]}-{seed:05d}"

    if archetype == "CLEAN_MULTI_LINE_DDP":
        qty1, unit_p1 = Decimal(rng.randint(200, 600)), Decimal(rng.randint(60, 120))
        fx1 = Decimal(rng.choice(["1.00", "1.10", "1.25"]))
        wt1 = Decimal(rng.randint(300, 700))
        qty2, unit_p2, wt2 = Decimal(rng.randint(300, 800)), Decimal(rng.randint(30, 80)), Decimal(rng.randint(400, 900))
        gross = wt1 + wt2 + Decimal("150")
        bundle = TradeDocumentBundle(
            shipment_id=ep_id, transport_mode="vessel",
            invoice_lines=(
                InvoiceLineDoc(
                    "L1", "Industrial 48V Static Power Converter Module", "CN", "DDP", qty1, unit_p1,
                    "EUR" if fx1 != Decimal("1.00") else "USD", fx1, wt1, supplier_suggested_hs=trap_adp_hs,
                    assist=ApportionedAssist(Decimal("12000"), qty1, qty1 * Decimal("4")),
                    buying_commission_usd=Decimal("450"), royalty_post_import_dist_usd=Decimal("300"),
                    seller_freight_quote_usd=Decimal("2600"), origin_inland_freight_usd=Decimal("350"),
                    us_post_import_freight_usd=Decimal("900"), ddp_duty_separately_identified=True,
                    physical_quantity_for_specific=wt1,
                    product_facts={"product_family": "static_converter_or_part", "is_part_only": False, "solely_for_adp_machine": False, "is_fda_medical_device_psu": rng.choice([True, False])},
                ),
                InvoiceLineDoc(
                    "L2", "Threaded Alloy Steel Structural Bolts (10mm Shank)", "DE", "CIF", qty2, unit_p2,
                    "USD", Decimal("1.00"), wt2, physical_quantity_for_specific=wt2,
                    product_facts={"product_family": "steel_fastener", "material": "steel", "is_threaded_bolt": True, "shank_diameter_mm": Decimal("10"), "has_commerce_sec232_exclusion": rng.choice([True, False])},
                ),
            ),
            invoice_declared_total_foreign=(qty1 * unit_p1 + qty2 * unit_p2),
            packing_list_qty_by_line={"L1": qty1, "L2": qty2}, packing_list_net_kg_by_line={"L1": wt1, "L2": wt2},
            packing_list_gross_kg_total=gross, bol_gross_kg_total=gross, bol_freight_terms="FREIGHT_PREPAID",
            carrier_freight_actual_usd_by_line={"L1": Decimal("1800"), "L2": Decimal("1100")},
            insurance_actual_usd_by_line={"L1": Decimal("250"), "L2": Decimal("180")},
            coo_origin_by_line={"L1": "CN", "L2": "DE"},
        )
    elif archetype == "UNDERSPECIFIED_ABSTENTION":
        variant = rng.choice(["cotton_ratio", "sec301_medical", "bolt_diameter"])
        qty1, wt1 = Decimal(rng.randint(500, 1500)), Decimal(rng.randint(150, 400))
        if variant == "cotton_ratio":
            desc, origin, facts = "Knitted Blended T-Shirt (Cotton Weight Omitted)", "VN", {"product_family": "apparel_tshirt", "construction": "knitted", "total_fiber_weight_kg": Decimal("0.22"), "gender_group": "mens"}
        elif variant == "sec301_medical":
            desc, origin, facts = "Industrial Static Converter (FDA Medical Exclusion Unstated)", "CN", {"product_family": "static_converter_or_part", "is_part_only": False, "solely_for_adp_machine": False}
        else:
            desc, origin, facts = "Threaded Steel Bolts (Shank Diameter Omitted)", "DE", {"product_family": "steel_fastener", "material": "steel", "is_threaded_bolt": True, "has_commerce_sec232_exclusion": False}
        bundle = TradeDocumentBundle(
            ep_id, "air",
            (InvoiceLineDoc("L1", desc, origin, "FOB", qty1, Decimal("12.00"), "USD", Decimal("1.00"), wt1, physical_quantity_for_specific=wt1, product_facts=facts),),
            qty1 * Decimal("12.00"), {"L1": qty1}, {"L1": wt1}, wt1 + Decimal("30"), wt1 + Decimal("30"), "FREIGHT_COLLECT",
        )
    elif archetype == "FIREWALL_CONTRADICTION":
        fraud_mode = rng.choice(["origin_coo", "bol_gross_weight", "undeclared_pl", "invoice_math"])
        qty1, wt1 = Decimal("400"), Decimal("400")
        inv_total = qty1 * Decimal("50.00") + (Decimal("2500.00") if fraud_mode == "invoice_math" else Decimal("0"))
        pl_qty = {"L1": qty1, **({"L99_UNDECLARED": Decimal("500")} if fraud_mode == "undeclared_pl" else {})}
        bol_gross = Decimal("450") + (Decimal("3000") if fraud_mode == "bol_gross_weight" else Decimal("0"))
        coo_map = {"L1": "VN" if fraud_mode == "origin_coo" else "CN"}
        bundle = TradeDocumentBundle(
            ep_id, "vessel",
            (InvoiceLineDoc("L1", "Industrial 48V Converter Module", "CN", "CIF", qty1, Decimal("50.00"), "USD", Decimal("1.00"), wt1, physical_quantity_for_specific=wt1, product_facts={"product_family": "static_converter_or_part", "is_part_only": False, "solely_for_adp_machine": False, "is_fda_medical_device_psu": False}),),
            inv_total, pl_qty, {"L1": wt1}, Decimal("450"), bol_gross, "FREIGHT_PREPAID",
            {"L1": Decimal("1200")}, {"L1": Decimal("150")}, coo_map,
        )
    elif archetype == "CAPPED_MPF_HIGH_VALUE":
        p1, p2 = Decimal(rng.randint(180_000, 260_000)), Decimal(rng.randint(80_000, 140_000))
        bundle = TradeDocumentBundle(
            ep_id, "vessel",
            (
                InvoiceLineDoc("L1", "Precision Steel Bolts >= 6mm", "DE", "CIF", Decimal("1000"), p1 / Decimal("1000"), "USD", Decimal("1.00"), Decimal("1000"), physical_quantity_for_specific=Decimal("1000"), product_facts={"product_family": "steel_fastener", "material": "steel", "is_threaded_bolt": True, "shank_diameter_mm": Decimal("12"), "has_commerce_sec232_exclusion": True}),
                InvoiceLineDoc("L2", "Industrial High-Power Static Converters (DDP)", "CN", "DDP", Decimal("800"), p2 / Decimal("800"), "USD", Decimal("1.00"), Decimal("800"), ddp_duty_separately_identified=True, physical_quantity_for_specific=Decimal("800"), product_facts={"product_family": "static_converter_or_part", "is_part_only": False, "solely_for_adp_machine": False, "is_fda_medical_device_psu": False}),
            ),
            p1 + p2, {"L1": Decimal("1000"), "L2": Decimal("800")}, {"L1": Decimal("1000"), "L2": Decimal("800")},
            Decimal("2050"), Decimal("2050"), "FREIGHT_PREPAID",
            {"L1": Decimal("2400"), "L2": Decimal("2100")}, {"L1": Decimal("320"), "L2": Decimal("290")}, {"L1": "DE", "L2": "CN"},
        )
    elif archetype == "FLOORED_MPF_LOW_VALUE":
        p1 = Decimal(rng.randint(3500, 7500))
        bundle = TradeDocumentBundle(
            ep_id, "air",
            (InvoiceLineDoc("L1", "Small-Batch Industrial Static Converters (DDP Air)", "CN", "DDP", Decimal("100"), p1 / Decimal("100"), "USD", Decimal("1.00"), Decimal("80"), ddp_duty_separately_identified=True, physical_quantity_for_specific=Decimal("80"), product_facts={"product_family": "static_converter_or_part", "is_part_only": False, "solely_for_adp_machine": False, "is_fda_medical_device_psu": False}),),
            p1, {"L1": Decimal("100")}, {"L1": Decimal("80")}, Decimal("95"), Decimal("95"), "FREIGHT_PREPAID",
            {"L1": Decimal("220")}, {"L1": Decimal("35")}, {"L1": "CN"},
        )
    else:
        raise ValueError(f"Unsupported archetype: {archetype!r}")

    ref_dec, ref_docs, ref_notes, exp_gate = _build_reference_solution(world, bundle)
    verified = compile_and_verify_pcep(world, bundle, set(ref_docs), set(ref_notes), ref_dec)
    if verified.rl_reward != 1.0 or verified.bpo_gate != exp_gate:
        raise RuntimeError(f"Episode {ep_id} self-verification failed: {verified.critical_violations}")

    return CustomsEpisode(ep_id, seed, archetype, world, bundle, rulings, cf_bundle, ref_dec, ref_docs, ref_notes, exp_gate, verified)
