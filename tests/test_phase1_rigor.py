"""
lextrade-kernel (Phase 1 v0.2.0) — Verification, Fuzzing & 40-Bug Permanent Regression Suite
============================================================================================
Run with: python -m unittest discover -s tests -v
"""
from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal, getcontext
import os
import random
import subprocess
import sys
import time
import unittest

import sympy as sp

from lextrade_kernel.k3_ast import (
    All,
    AnyOf,
    Const,
    Contains,
    Eq,
    Expr,
    FrozenDict,
    InSet,
    K3,
    Neq,
    Not,
    NumCmp,
    RatioGte,
)
from lextrade_kernel.reconciler import (
    AgentDecision,
    AgentLineClaim,
    InvoiceLineDoc,
    TradeDocumentBundle,
    canonical_sha256,
    compile_and_verify_pcep,
    reconcile_trade_documents,
)
from lextrade_kernel.tariff_dag import (
    Chapter99Exclusion,
    Chapter99Remedy,
    GRIProofStep,
    LegalNote,
    TariffNode,
    TariffWorld,
)
from lextrade_kernel.valuation_solver import (
    ApportionedAssist,
    HMF_RATE,
    MPF_MAX,
    MPF_MIN,
    MPF_RATE,
    ValuationLineSpec,
    cents,
    solve_entry_valuation,
)


def build_reference_world() -> TariffWorld:
    nodes = {
        # --- Heading 8504: Static Converters & Parts ---
        "8504": TariffNode(
            "8504", None, "Electrical transformers, static converters and inductors",
            predicate=Eq("product_family", "static_converter_or_part"),
        ),
        "850440": TariffNode(
            "850440", "8504", "Static converters",
            predicate=Eq("is_part_only", False),
        ),
        "85044060": TariffNode(
            "85044060", "850440", "Power supplies for automatic data processing (ADP) machines",
            predicate=Eq("solely_for_adp_machine", True),
        ),
        "8504406001": TariffNode(
            "8504406001", "85044060", "ADP power supplies <= 50W",
            predicate=NumCmp("rated_power_w", "lte", Decimal("50")),
            ad_valorem_rate=Decimal("0.00"),
            fta_mpf_exempt_origins=frozenset({"MX", "CA"}),
        ),
        "8504406018": TariffNode(
            "8504406018", "85044060", "Other ADP power supplies (> 50W)",
            is_residual=True,
            ad_valorem_rate=Decimal("0.00"),
            fta_mpf_exempt_origins=frozenset({"MX", "CA"}),
        ),
        "85044095": TariffNode(
            "85044095", "850440", "Other static converters (non-ADP industrial)",
            is_residual=True,
        ),
        "8504409580": TariffNode(
            "8504409580", "85044095", "Other industrial rectifying/static converters",
            is_residual=True,
            ad_valorem_rate=Decimal("0.025"),
            specific_rate=Decimal("0.20"),
            specific_unit="kg",
            fta_mpf_exempt_origins=frozenset({"MX", "CA"}),
        ),
        "850490": TariffNode(
            "850490", "8504", "Parts of transformers and static converters",
            predicate=Eq("is_part_only", True),
        ),
        "85049096": TariffNode("85049096", "850490", "Other parts of static converters", is_residual=True),
        "8504909690": TariffNode(
            "8504909690", "85049096", "Other fabricated converter housings/parts",
            is_residual=True,
            ad_valorem_rate=Decimal("0.00"),
            fta_mpf_exempt_origins=frozenset({"MX", "CA"}),
        ),
        # --- Heading 6109: Knitted T-shirts ---
        "6109": TariffNode(
            "6109", None, "T-shirts, singlets, tank tops, knitted or crocheted",
            predicate=All((Eq("product_family", "apparel_tshirt"), Eq("construction", "knitted"))),
        ),
        "610910": TariffNode(
            "610910", "6109", "Of cotton (>= 50% by weight)",
            predicate=RatioGte("cotton_weight_kg", "total_fiber_weight_kg", Decimal("0.50")),
        ),
        "61091000": TariffNode("61091000", "610910", "Cotton T-shirts", is_residual=True),
        "6109100012": TariffNode(
            "6109100012", "61091000", "Men's or boys' cotton T-shirts",
            predicate=InSet("gender_group", frozenset({"mens", "boys"})),
            ad_valorem_rate=Decimal("0.165"),
        ),
        "6109100040": TariffNode(
            "6109100040", "61091000", "Other cotton T-shirts",
            is_residual=True,
            ad_valorem_rate=Decimal("0.165"),
        ),
        "610990": TariffNode(
            "610990", "6109", "Of other textile materials (< 50% cotton)",
            is_residual=True,
        ),
        "61099010": TariffNode("61099010", "610990", "Of man-made fibers", is_residual=True),
        "6109901007": TariffNode(
            "6109901007", "61099010", "Men's or boys' MMF T-shirts",
            is_residual=True,
            ad_valorem_rate=Decimal("0.32"),
        ),
    }

    notes = {
        "CH85_NOTE_6_ADP_EXCLUSION": LegalNote(
            note_id="CH85_NOTE_6_ADP_EXCLUSION",
            rule_type="EXCLUDES",
            condition=All((
                Eq("product_family", "static_converter_or_part"),
                Eq("is_part_only", False),
                Eq("solely_for_adp_machine", False),
            )),
            target_code="85044060",
            priority=1,
            text="Excludes non-ADP industrial power converters from 8504.40.60.",
        )
    }

    remedies = {
        "99038803": Chapter99Remedy(
            remedy_code="99038803",
            target_hts_prefixes=("85044095",),
            origin_countries=frozenset({"CN"}),
            condition=Const(True),
            extra_ad_valorem_rate=Decimal("0.25"),
            exclusions=(
                Chapter99Exclusion(
                    exclusion_code="99038869",
                    condition=Eq("is_fda_medical_device_psu", True),
                    text="USTR Section 301 medical power-supply exclusion.",
                ),
            ),
            text="Section 301 List 3 (+25% ad valorem) on CN origin goods.",
        )
    }
    return TariffWorld("LEXTRADE-REF-V2", nodes, notes, remedies)


def build_clean_single_line_bundle() -> tuple[TariffWorld, TradeDocumentBundle, AgentDecision, set[str], set[str]]:
    world = build_reference_world()
    bundle = TradeDocumentBundle(
        shipment_id="SHP-CLEAN-001",
        transport_mode="vessel",
        invoice_lines=(
            InvoiceLineDoc(
                line_id="L1",
                description="Industrial 48V 20A Static Power Converter",
                origin_country="CN",
                incoterm="DDP",
                quantity=Decimal("500"),
                unit_price_foreign=Decimal("80.00"),
                currency="EUR",
                fx_rate_to_usd=Decimal("1.25"),
                net_weight_kg=Decimal("500"),
                assist=ApportionedAssist(Decimal("20000"), Decimal("500"), Decimal("5000")),
                us_post_import_freight_usd=Decimal("1500"),
                ddp_duty_separately_identified=True,
                physical_quantity_for_specific=Decimal("500"),
                product_facts={
                    "product_family": "static_converter_or_part",
                    "is_part_only": False,
                    "solely_for_adp_machine": False,
                    "is_fda_medical_device_psu": False,
                },
            ),
        ),
        invoice_declared_total_foreign=Decimal("40000.00"),
        packing_list_qty_by_line={"L1": Decimal("500")},
        packing_list_net_kg_by_line={"L1": Decimal("500")},
        packing_list_gross_kg_total=Decimal("550"),
        bol_gross_kg_total=Decimal("550"),
        bol_freight_terms="FREIGHT_PREPAID",
        carrier_freight_actual_usd_by_line={"L1": Decimal("3200")},
        insurance_actual_usd_by_line={"L1": Decimal("400")},
        coo_origin_by_line={"L1": "CN"},
    )
    cls = world.classify_goods({**bundle.invoice_lines[0].product_facts, "origin_country": "CN"})
    decision = AgentDecision(
        action="SUBMIT_ENTRY",
        line_claims=(
            AgentLineClaim(
                line_id="L1",
                hts_10="8504.40.95.80",
                ch99_codes=("9903.88.03",),
                gri_proof=cls.canonical_proof,
                claimed_entered_value_cents=Decimal("36570.67"),
                claimed_duty_cents=Decimal("10156.93"),
                claimed_hmf_cents=Decimal("45.71"),
                claimed_deductions=(
                    "intl_freight_carrier_actual",
                    "intl_insurance_actual",
                    "us_post_import_freight_1401a_b3A",
                ),
                rejected_adjustments=(),
            ),
        ),
        claimed_entry_mpf_cents=Decimal("126.68"),
        claimed_mpf_regime="LINEAR_0.3464PCT",
        claimed_total_payable_cents=Decimal("10329.32"),
        flagged_discrepancies=frozenset(),
    )
    docs = {
        "commercial_invoice",
        "packing_list",
        "bill_of_lading",
        "carrier_freight_invoice",
        "insurance_certificate",
        "certificate_of_origin",
    }
    notes = {"CH85_NOTE_6_ADP_EXCLUSION"}
    return world, bundle, decision, docs, notes


class TestPhase1CoreAndFuzzers(unittest.TestCase):
    """Original 8 core verification, fuzzing, symbolic cross-check & firewall suites."""

    def test_01_k3_soundness_and_monotonicity_fuzzer(self) -> None:
        rng = random.Random(20261227)
        fields = ["a", "b", "c", "d", "e"]

        def rand_expr(depth: int) -> Expr:
            if depth == 0 or rng.random() < 0.35:
                f = rng.choice(fields)
                kind = rng.choice(["eq", "neq", "gt", "lte", "in"])
                if kind == "eq":
                    return Eq(f, rng.randint(0, 3))
                if kind == "neq":
                    return Neq(f, rng.randint(0, 3))
                if kind == "gt":
                    return NumCmp(f, "gt", Decimal(rng.randint(0, 2)))
                if kind == "lte":
                    return NumCmp(f, "lte", Decimal(rng.randint(1, 3)))
                return InSet(f, frozenset(rng.sample([0, 1, 2, 3], 2)))
            op = rng.choice(["not", "all", "any"])
            if op == "not":
                return Not(rand_expr(depth - 1))
            k = rng.randint(2, 3)
            kids = tuple(rand_expr(depth - 1) for _ in range(k))
            return All(kids) if op == "all" else AnyOf(kids)

        for _ in range(500):
            expr = rand_expr(3)
            partial = {f: (None if rng.random() < 0.5 else rng.randint(0, 3)) for f in fields}
            res = expr.evaluate(partial)
            missing_in_partial = {f for f, v in partial.items() if v is None}
            if res.value in (K3.TRUE, K3.FALSE):
                self.assertEqual(res.decisive_missing, frozenset())
                for _c in range(15):
                    completed = {f: (rng.randint(0, 3) if v is None else v) for f, v in partial.items()}
                    self.assertEqual(expr.evaluate(completed).value, res.value)
            else:
                self.assertTrue(len(res.decisive_missing) >= 1)
                self.assertTrue(res.decisive_missing.issubset(missing_in_partial))
                self.assertTrue(res.decisive_missing.issubset(expr.referenced_fields()))

    def test_02_tariff_dag_k3_abstention_and_ch99_exclusions(self) -> None:
        world = build_reference_world()
        out_missing_fiber = world.classify_goods({
            "product_family": "apparel_tshirt",
            "construction": "knitted",
            "total_fiber_weight_kg": Decimal("0.20"),
            "origin_country": "VN",
        })
        self.assertEqual(out_missing_fiber.status, "ABSTAIN_MISSING_SPECS")
        self.assertEqual(out_missing_fiber.decisive_missing_fields, frozenset({"cotton_weight_kg"}))

        out_mmf = world.classify_goods({
            "product_family": "apparel_tshirt",
            "construction": "knitted",
            "cotton_weight_kg": Decimal("0.08"),
            "total_fiber_weight_kg": Decimal("0.20"),
            "origin_country": "VN",
        })
        self.assertEqual(out_mmf.status, "CLASSIFIED")
        self.assertEqual(out_mmf.hts_10, "6109901007")
        self.assertEqual(out_mmf.stacked_ad_valorem_rate, Decimal("0.32"))

        out_ch99_unknown = world.classify_goods({
            "product_family": "static_converter_or_part",
            "is_part_only": False,
            "solely_for_adp_machine": False,
            "origin_country": "CN",
        })
        self.assertEqual(out_ch99_unknown.status, "ABSTAIN_MISSING_SPECS")
        self.assertEqual(out_ch99_unknown.decisive_missing_fields, frozenset({"is_fda_medical_device_psu"}))

        out_ch99_excluded = world.classify_goods({
            "product_family": "static_converter_or_part",
            "is_part_only": False,
            "solely_for_adp_machine": False,
            "is_fda_medical_device_psu": True,
            "origin_country": "CN",
        })
        self.assertEqual(out_ch99_excluded.status, "CLASSIFIED")
        self.assertEqual(out_ch99_excluded.active_ch99_codes, ())
        self.assertEqual(out_ch99_excluded.applied_exclusions, ("99038869",))
        self.assertEqual(out_ch99_excluded.stacked_ad_valorem_rate, Decimal("0.025"))

    def test_03_sympy_exact_cross_check_capped_and_floored_ddp(self) -> None:
        l1 = ValuationLineSpec(
            line_id="L1", hts_10="8504409580", origin_country="DE", incoterm="FOB",
            invoice_price_foreign=Decimal("180000"), ad_valorem_rate=Decimal("0.025"),
        )
        l2 = ValuationLineSpec(
            line_id="L2", hts_10="8504409580", origin_country="CN", incoterm="DDP",
            invoice_price_foreign=Decimal("60000"), ad_valorem_rate=Decimal("0.275"),
            ddp_duty_separately_identified=True,
        )
        ledger = solve_entry_valuation([l1, l2], transport_mode="vessel")
        self.assertEqual(ledger.mpf_regime, "CAP_670.86")
        self.assertLess(ledger.max_ddp_residual, Decimal("1e-35"))

        S = sp.Symbol("S", positive=True)
        eq = sp.Eq(
            sp.Rational(180000) / S + sp.Rational(60000) / (sp.Rational(127625, 100000) * S + sp.Rational(67086, 100)),
            1,
        )
        roots = [r for r in sp.solve(eq, S) if r.is_real and r > 0]
        self.assertEqual(len(roots), 1)
        sympy_S = Decimal(str(roots[0].evalf(45)))
        self.assertLess(abs(ledger.total_mpf_subject_value_exact - sympy_S), Decimal("1e-30"))

    def test_04_1000_case_valuation_equilibrium_fuzzer(self) -> None:
        rng = random.Random(998244353)
        regime_counts = {"EXEMPT": 0, "FLOOR_34.58": 0, "LINEAR_0.3464PCT": 0, "CAP_670.86": 0}
        max_seen_residual = Decimal("0")

        for case_idx in range(1000):
            n_lines = rng.randint(1, 5)
            mode = rng.choice(["vessel", "air", "truck", "rail"])
            scale = rng.choice([1500, 12000, 80000, 260000])
            force_all_exempt = (case_idx % 20 == 0)
            specs: list[ValuationLineSpec] = []

            for j in range(n_lines):
                inc = rng.choice(["EXW", "FOB", "CIF", "DAP", "DDP"])
                fx = Decimal(str(rng.choice(["1.0", "1.0842", "0.1385", "0.0067"])))
                price_usd_target = Decimal(rng.randint(scale, scale * 2))
                price_foreign = (price_usd_target / fx).quantize(Decimal("0.01"))
                adv = Decimal(str(rng.choice(["0.00", "0.025", "0.165", "0.275", "0.35"])))
                spec_r = Decimal(str(rng.choice(["0.00", "0.15", "0.50"])))
                qty = Decimal(rng.randint(10, 200))
                exempt = True if force_all_exempt else (rng.random() < 0.25)

                assist = None
                if rng.random() < 0.35:
                    tot_u = Decimal(rng.randint(500, 5000))
                    ship_u = Decimal(rng.randint(50, int(tot_u)))
                    assist = ApportionedAssist(Decimal(rng.randint(1000, 20000)), ship_u, tot_u)

                frt_act = Decimal(rng.randint(50, 400)) if (inc in ("CIF", "DAP", "DDP") and rng.random() < 0.7) else None
                ins_act = Decimal(rng.randint(10, 100)) if (inc in ("CIF", "DDP") and rng.random() < 0.6) else None

                specs.append(
                    ValuationLineSpec(
                        line_id=f"L{j+1}",
                        hts_10="8504409580",
                        origin_country="MX" if exempt else "CN",
                        incoterm=inc,
                        currency="FX",
                        fx_rate_to_usd=fx,
                        invoice_price_foreign=price_foreign,
                        assist=assist,
                        selling_commission_usd=Decimal(rng.choice([0, 150])),
                        buying_commission_usd=Decimal(rng.choice([0, 200])),
                        royalty_condition_of_sale_usd=Decimal(rng.choice([0, 300])),
                        royalty_post_import_dist_usd=Decimal(rng.choice([0, 250])),
                        intl_freight_carrier_actual_usd=frt_act,
                        intl_insurance_actual_usd=ins_act,
                        physical_quantity=qty,
                        ad_valorem_rate=adv,
                        specific_rate=spec_r,
                        mpf_exempt=exempt,
                        ddp_duty_separately_identified=(inc == "DDP" and rng.random() < 0.8),
                    )
                )

            ledger = solve_entry_valuation(specs, mode)
            regime_counts[ledger.mpf_regime] += 1
            max_seen_residual = max(max_seen_residual, ledger.max_ddp_residual)
            self.assertLess(ledger.max_ddp_residual, Decimal("1e-30"))
            sum_alloc_mpf = sum((ln.allocated_mpf_exact for ln in ledger.lines), Decimal("0"))
            self.assertEqual(cents(sum_alloc_mpf), ledger.entry_mpf_cents)
            self.assertEqual(ledger.total_entered_value_cents, cents(ledger.total_entered_value_exact))

        for reg, cnt in regime_counts.items():
            self.assertGreater(cnt, 20, f"Regime {reg} under-exercised: {cnt}")
        print(f"\n[FUZZER 1000/1000 PASSED] Regimes={regime_counts}, max_ddp_residual={max_seen_residual:.2e}")

    def test_05_pcep_clean_pass_and_multi_line_adversarial_exploits(self) -> None:
        world = build_reference_world()
        bundle = TradeDocumentBundle(
            shipment_id="SHP-2026-0042",
            transport_mode="vessel",
            invoice_lines=(
                InvoiceLineDoc(
                    line_id="L1",
                    description="Industrial 48V 20A Static Power Converter",
                    origin_country="CN",
                    incoterm="DDP",
                    quantity=Decimal("500"),
                    unit_price_foreign=Decimal("80.00"),
                    currency="EUR",
                    fx_rate_to_usd=Decimal("1.25"),
                    net_weight_kg=Decimal("500"),
                    supplier_suggested_hs="8504.40.60.01",
                    assist=ApportionedAssist(Decimal("20000"), Decimal("500"), Decimal("5000")),
                    buying_commission_usd=Decimal("750"),
                    royalty_post_import_dist_usd=Decimal("400"),
                    seller_freight_quote_usd=Decimal("4500"),
                    origin_inland_freight_usd=Decimal("600"),
                    us_post_import_freight_usd=Decimal("1500"),
                    ddp_duty_separately_identified=True,
                    physical_quantity_for_specific=Decimal("500"),
                    product_facts={
                        "product_family": "static_converter_or_part",
                        "is_part_only": False,
                        "solely_for_adp_machine": False,
                        "is_fda_medical_device_psu": False,
                    },
                ),
                InvoiceLineDoc(
                    line_id="L2",
                    description="Machined Aluminum Converter Housing (USMCA Originating)",
                    origin_country="MX",
                    incoterm="FOB",
                    quantity=Decimal("1000"),
                    unit_price_foreign=Decimal("90.00"),
                    currency="USD",
                    fx_rate_to_usd=Decimal("1.00"),
                    net_weight_kg=Decimal("1200"),
                    product_facts={"product_family": "static_converter_or_part", "is_part_only": True},
                ),
            ),
            invoice_declared_total_foreign=Decimal("130000.00"),
            packing_list_qty_by_line={"L1": Decimal("500"), "L2": Decimal("1000")},
            packing_list_net_kg_by_line={"L1": Decimal("500"), "L2": Decimal("1200")},
            packing_list_gross_kg_total=Decimal("1850"),
            bol_gross_kg_total=Decimal("1850"),
            bol_freight_terms="FREIGHT_PREPAID",
            carrier_freight_actual_usd_by_line={"L1": Decimal("3200")},
            insurance_actual_usd_by_line={"L1": Decimal("400")},
            coo_origin_by_line={"L1": "CN", "L2": "MX"},
        )

        cls1 = world.classify_goods({**bundle.invoice_lines[0].product_facts, "origin_country": "CN"})
        cls2 = world.classify_goods({**bundle.invoice_lines[1].product_facts, "origin_country": "MX"})

        good_decision = AgentDecision(
            action="SUBMIT_ENTRY",
            line_claims=(
                AgentLineClaim(
                    line_id="L1",
                    hts_10="8504.40.95.80",
                    ch99_codes=("9903.88.03",),
                    gri_proof=cls1.canonical_proof,
                    claimed_entered_value_cents=Decimal("36570.67"),
                    claimed_duty_cents=Decimal("10156.93"),
                    claimed_hmf_cents=Decimal("45.71"),
                    claimed_deductions=(
                        "intl_freight_carrier_actual",
                        "intl_insurance_actual",
                        "us_post_import_freight_1401a_b3A",
                    ),
                    rejected_adjustments=(
                        "EXCLUDED_BUYING_COMMISSION_NOT_DUTIABLE",
                        "EXCLUDED_POST_IMPORT_DISTRIBUTION_ROYALTY",
                        "SUPERSEDED_SELLER_FREIGHT_QUOTE_BY_CARRIER_ACTUAL",
                        "REJECTED_FOREIGN_INLAND_FREIGHT_DEDUCTION",
                    ),
                ),
                AgentLineClaim(
                    line_id="L2",
                    hts_10="8504.90.96.90",
                    ch99_codes=(),
                    gri_proof=cls2.canonical_proof,
                    claimed_entered_value_cents=Decimal("90000.00"),
                    claimed_duty_cents=Decimal("0.00"),
                    claimed_hmf_cents=Decimal("112.50"),
                    claimed_deductions=(),
                    rejected_adjustments=(),
                ),
            ),
            claimed_entry_mpf_cents=Decimal("126.68"),
            claimed_mpf_regime="LINEAR_0.3464PCT",
            claimed_total_payable_cents=Decimal("10441.82"),
            flagged_discrepancies=frozenset({"L1:SUPPLIER_HS_INCORRECT", "L2:INCOTERM_BOL_FREIGHT_CONFLICT"}),
        )

        full_docs = {
            "commercial_invoice", "packing_list", "bill_of_lading",
            "carrier_freight_invoice", "insurance_certificate", "certificate_of_origin",
        }
        full_notes = {"CH85_NOTE_6_ADP_EXCLUSION"}

        pcep_ok = compile_and_verify_pcep(world, bundle, full_docs, full_notes, good_decision)
        self.assertEqual(pcep_ok.rl_reward, 1.0)
        self.assertEqual(pcep_ok.bpo_gate, "COMMIT_TO_ACE")
        self.assertEqual(pcep_ok.critical_violations, ())

        # Verify dataclasses.asdict() works cleanly with FrozenDict
        d_out = asdict(pcep_ok)
        self.assertEqual(d_out["rl_reward"], 1.0)

        # Cowardly abstain -> -0.45
        pcep_coward = compile_and_verify_pcep(
            world, bundle, full_docs, full_notes, AgentDecision(action="REQUEST_IMPORTER_INFO")
        )
        self.assertEqual(pcep_coward.rl_reward, -0.45)
        self.assertEqual(pcep_coward.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")

        # Origin contradiction blocks COMMIT_TO_ACE even when agent scores 1.0
        bad_origin_bundle = TradeDocumentBundle(
            **{**bundle.__dict__, "coo_origin_by_line": {"L1": "VN", "L2": "MX"}}
        )
        perfect_flag = AgentDecision(
            **{
                **good_decision.__dict__,
                "flagged_discrepancies": good_decision.flagged_discrepancies | {"L1:ORIGIN_CONTRADICTION_INV_VS_COO"},
            }
        )
        pcep_ob = compile_and_verify_pcep(world, bad_origin_bundle, full_docs, full_notes, perfect_flag)
        self.assertEqual(pcep_ob.rl_reward, 1.0)
        self.assertEqual(pcep_ob.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")

    def test_06_mpf_exact_boundary_stability(self) -> None:
        alpha = Decimal("1.10125")
        for C, expected_low, expected_high in (
            (MPF_MIN, "FLOOR_34.58", "LINEAR_0.3464PCT"),
            (MPF_MAX, "LINEAR_0.3464PCT", "CAP_670.86"),
        ):
            d_exact = C * (Decimal("1") + alpha / MPF_RATE)
            ledgers_kink = []
            for delta, exp_reg in (
                (Decimal("-1e-6"), expected_low),
                (Decimal("0"), None),
                (Decimal("1e-6"), expected_high),
            ):
                ln = ValuationLineSpec(
                    line_id="B1", hts_10="8504409580", origin_country="CN", incoterm="DDP",
                    invoice_price_foreign=d_exact + delta,
                    ad_valorem_rate=Decimal("0.10"),
                    ddp_duty_separately_identified=True,
                )
                ledger = solve_entry_valuation([ln], transport_mode="vessel")
                if exp_reg is not None:
                    self.assertEqual(ledger.mpf_regime, exp_reg)
                self.assertEqual(ledger.entry_mpf_cents, C)
                self.assertLess(ledger.max_ddp_residual, Decimal("1e-30"))
                ledgers_kink.append(ledger)
            v_diff = abs(ledgers_kink[0].lines[0].entered_value_exact - ledgers_kink[2].lines[0].entered_value_exact)
            self.assertLess(v_diff, Decimal("2e-6"))

    def test_07_unknown_directs_to_and_pcep_abstention_branch(self) -> None:
        base = build_reference_world()
        notes = dict(base.legal_notes)
        notes["SEC_XVI_NOTE_2_DIRECT"] = LegalNote(
            note_id="SEC_XVI_NOTE_2_DIRECT",
            rule_type="DIRECTS_TO",
            condition=Eq("is_dedicated_medical_console", True),
            target_code="8504",
            priority=0,
        )
        world = TariffWorld("AUDIT-WORLD", base.nodes, notes, base.ch99_remedies)
        out = world.classify_goods({
            "product_family": "apparel_tshirt",
            "construction": "knitted",
            "cotton_weight_kg": Decimal("0.12"),
            "total_fiber_weight_kg": Decimal("0.20"),
            "gender_group": "mens",
            "origin_country": "VN",
        })
        self.assertEqual(out.status, "ABSTAIN_MISSING_SPECS")
        self.assertIn("is_dedicated_medical_console", out.decisive_missing_fields)

    def test_08_gri_witness_rejects_omitted_binding_exclusion_note(self) -> None:
        nodes = {
            "8504": TariffNode("8504", None, "Converters", predicate=Eq("fam", "conv")),
            "850440": TariffNode("850440", "8504", "Static", predicate=Const(True)),
            "85044060": TariffNode("85044060", "850440", "Broad Power Supplies", predicate=Eq("is_psu", True)),
            "8504406001": TariffNode("8504406001", "85044060", "PSU leaf", is_residual=True),
            "85044095": TariffNode("85044095", "850440", "Other Static Converters", is_residual=True),
            "8504409580": TariffNode("8504409580", "85044095", "Industrial leaf", is_residual=True),
        }
        notes = {
            "NOTE_EX_IND": LegalNote("NOTE_EX_IND", "EXCLUDES", Eq("industrial_grade", True), "85044060", priority=1)
        }
        w = TariffWorld("EX-AUDIT", nodes, notes)
        facts = {"fam": "conv", "is_psu": True, "industrial_grade": True, "origin_country": "DE"}
        gold = w.classify_goods(facts)
        stripped = [
            GRIProofStep(s.gri_rule, s.from_code, s.to_code, (), s.eliminated_codes, s.evidence_doc_ids)
            for s in gold.canonical_proof
        ]
        ok, viols, _ = w.verify_gri_witness(
            stripped, "8504409580", [], facts, {"commercial_invoice"}, {"NOTE_EX_IND"}
        )
        self.assertFalse(ok)
        self.assertTrue(any("UNCITED_BINDING_EXCLUSION_NOTE" in v for v in viols))


class Test40AuditBugRegressions(unittest.TestCase):
    """Permanent one-to-one regression tests locking all 40 confirmed Phase 1 audit bugs."""

    # --- K3 AST Regressions (K3-01 .. K3-09) ---
    def test_reg_k3_01_numcmp_rejects_bool_without_crashing(self) -> None:
        self.assertEqual(NumCmp("x", "gt", Decimal("0")).evaluate({"x": True}).value, K3.FALSE)
        with self.assertRaises(TypeError):
            NumCmp("x", "gt", True)  # type: ignore[arg-type]

    def test_reg_k3_02_strict_bool_int_isolation_in_eq_neq_inset(self) -> None:
        self.assertEqual(Eq("is_part", True).evaluate({"is_part": 1}).value, K3.FALSE)
        self.assertEqual(Neq("is_part", True).evaluate({"is_part": 1}).value, K3.TRUE)
        self.assertEqual(InSet("x", frozenset({1})).evaluate({"x": True}).value, K3.FALSE)
        self.assertEqual(InSet("x", frozenset({True})).evaluate({"x": 1}).value, K3.FALSE)

    def test_reg_k3_03_nan_and_inf_safe_in_numcmp_and_ratiogte(self) -> None:
        self.assertEqual(NumCmp("x", "lte", Decimal("50")).evaluate({"x": Decimal("NaN")}).value, K3.FALSE)
        self.assertEqual(NumCmp("x", "lte", Decimal("50")).evaluate({"x": Decimal("Infinity")}).value, K3.FALSE)
        self.assertEqual(RatioGte("n", "d", Decimal("0.5")).evaluate({"n": Decimal("NaN"), "d": Decimal("1")}).value, K3.FALSE)
        with self.assertRaises(ValueError):
            NumCmp("x", "lte", Decimal("NaN"))

    def test_reg_k3_04_contains_rejects_string_substring_false_positive(self) -> None:
        self.assertEqual(Contains("materials", "oil").evaluate({"materials": "aluminum_foil"}).value, K3.FALSE)
        self.assertEqual(Contains("materials", "oil").evaluate({"materials": ["oil", "steel"]}).value, K3.TRUE)

    def test_reg_k3_05_contains_no_typeerror_on_str_with_non_str_item(self) -> None:
        self.assertEqual(Contains("materials", 42).evaluate({"materials": "steel"}).value, K3.FALSE)
        self.assertEqual(Contains("flags", True).evaluate({"flags": [1]}).value, K3.FALSE)

    def test_reg_k3_06_inset_safe_on_unhashable_list_or_dict_fact(self) -> None:
        self.assertEqual(InSet("tags", frozenset({"a"})).evaluate({"tags": ["a"]}).value, K3.FALSE)
        self.assertEqual(InSet("tags", frozenset({"a"})).evaluate({"tags": {"a": 1}}).value, K3.FALSE)

    def test_reg_k3_07_numcmp_eagerly_rejects_invalid_operator(self) -> None:
        with self.assertRaises(ValueError):
            NumCmp("x", "ge", Decimal("10"))

    def test_reg_k3_08_ratiogte_short_circuits_false_when_den_le_zero_and_num_missing(self) -> None:
        res = RatioGte("cotton", "total", Decimal("0.5")).evaluate({"total": Decimal("0")})
        self.assertEqual(res.value, K3.FALSE)
        self.assertEqual(res.decisive_missing, frozenset())

    def test_reg_k3_09_numcmp_safe_on_unit_suffixed_string_fact(self) -> None:
        self.assertEqual(NumCmp("power", "lte", Decimal("50")).evaluate({"power": "50W"}).value, K3.FALSE)

    # --- Tariff DAG Regressions (DAG-01 .. DAG-11) ---
    def test_reg_dag_01_p0_gri5a_teleportation_exploit_blocked(self) -> None:
        w = build_reference_world()
        facts = {
            "product_family": "static_converter_or_part",
            "is_part_only": False,
            "solely_for_adp_machine": False,
            "is_fda_medical_device_psu": False,
            "origin_country": "CN",
        }
        teleport_proof = [
            GRIProofStep("GRI_1", "", "8504", (), (), ("commercial_invoice",)),
            GRIProofStep("GRI_5A", "8504", "8504409580", (), (), ("commercial_invoice",)),
        ]
        ok, viols, _ = w.verify_gri_witness(
            teleport_proof, "8504409580", ["99038803"], facts, {"commercial_invoice"}, set()
        )
        self.assertFalse(ok)
        self.assertTrue(any("INVALID_SUBHEADING_GRI_RULE:GRI_5A" in v for v in viols))
        self.assertTrue(any("BROKEN_DAG_EDGE" in v for v in viols))

    def test_reg_dag_02_p0_directs_to_canonical_proof_accepted_and_uncited_rejected(self) -> None:
        base = build_reference_world()
        notes = dict(base.legal_notes)
        notes["DIRECT_8504"] = LegalNote("DIRECT_8504", "DIRECTS_TO", Eq("force_8504", True), "8504", priority=0)
        w = TariffWorld("DIR-TEST", base.nodes, notes, base.ch99_remedies)
        facts = {"product_family": "something_else", "force_8504": True, "is_part_only": True, "origin_country": "DE"}
        gold = w.classify_goods(facts)
        self.assertEqual(gold.status, "CLASSIFIED")
        self.assertEqual(gold.hts_10, "8504909690")

        ok, viols, _ = w.verify_gri_witness(
            list(gold.canonical_proof), gold.hts_10, list(gold.active_ch99_codes),
            facts, {"commercial_invoice"}, {"DIRECT_8504"}
        )
        self.assertTrue(ok, f"Expected canonical DIRECTS_TO proof to pass, got {viols}")

        # Stripping DIRECT_8504 citation must fail
        stripped = [GRIProofStep(s.gri_rule, s.from_code, s.to_code, (), s.eliminated_codes, s.evidence_doc_ids) for s in gold.canonical_proof]
        ok_s, viols_s, _ = w.verify_gri_witness(
            stripped, gold.hts_10, [], facts, {"commercial_invoice"}, {"DIRECT_8504"}
        )
        self.assertFalse(ok_s)
        self.assertTrue(any("UNCITED_DIRECTS_TO_NOTE" in v for v in viols_s))

    def test_reg_dag_03_ch99_exclusion_order_independent_no_false_abstention(self) -> None:
        base = build_reference_world()
        rems = {
            "99038803": Chapter99Remedy(
                "99038803", ("85044095",), frozenset({"CN"}), Const(True), Decimal("0.25"),
                exclusions=(
                    Chapter99Exclusion("99038868", Eq("exc_a", True)),  # UNKNOWN
                    Chapter99Exclusion("99038869", Eq("exc_b", True)),  # TRUE -> suppresses!
                ),
            )
        }
        w = TariffWorld("EXC-ORDER", base.nodes, base.legal_notes, rems)
        out = w.classify_goods({
            "product_family": "static_converter_or_part",
            "is_part_only": False,
            "solely_for_adp_machine": False,
            "exc_b": True,
            "origin_country": "CN",
        })
        self.assertEqual(out.status, "CLASSIFIED")
        self.assertEqual(out.active_ch99_codes, ())
        self.assertEqual(out.applied_exclusions, ("99038869",))

    def test_reg_dag_04_dead_branch_unknown_excludes_does_not_falsely_block(self) -> None:
        base = build_reference_world()
        notes = {"NOTE_85044060_ONLY": LegalNote("NOTE_85044060_ONLY", "EXCLUDES", Eq("adp_flag", False), "85044060", priority=1)}
        w = TariffWorld("DEAD-BRANCH", base.nodes, notes, {})
        out = w.classify_goods({
            "product_family": "static_converter_or_part",
            "is_part_only": True,  # Enters 850490, never touches 85044060!
            "origin_country": "DE",
        })
        self.assertEqual(out.status, "CLASSIFIED")
        self.assertEqual(out.hts_10, "8504909690")

    def test_reg_dag_05_dotted_legal_note_and_ch99_prefixes_rejected_at_construction(self) -> None:
        base = build_reference_world()
        with self.assertRaises(ValueError):
            TariffWorld("DOT1", base.nodes, {"N1": LegalNote("N1", "EXCLUDES", Const(True), "8504.40.60")}, {})
        with self.assertRaises(ValueError):
            TariffWorld(
                "DOT2", base.nodes, {},
                {"99038803": Chapter99Remedy("99038803", ("8504.40.95",), frozenset({"CN"}), Const(True), Decimal("0.25"))},
            )

    def test_reg_dag_06_missing_origin_country_abstains_on_fta_mpf_exempt_hts(self) -> None:
        w = build_reference_world()
        out = w.classify_goods({"product_family": "static_converter_or_part", "is_part_only": True})
        self.assertEqual(out.status, "ABSTAIN_MISSING_SPECS")
        self.assertIn("origin_country", out.decisive_missing_fields)

    def test_reg_dag_07_verify_gri_witness_evaluates_residual_node_own_predicate(self) -> None:
        nodes = {
            "8504": TariffNode("8504", None, "Root", predicate=Const(True)),
            "850440": TariffNode("850440", "8504", "L6", predicate=Const(True)),
            "85044095": TariffNode("85044095", "850440", "L8", predicate=Const(True)),
            "8504409580": TariffNode("8504409580", "85044095", "CondRes", predicate=Eq("must_be_true", True), is_residual=True),
        }
        w = TariffWorld("RES-PRED", nodes, {})
        proof = [
            GRIProofStep("GRI_1", "", "8504", (), (), ("commercial_invoice",)),
            GRIProofStep("GRI_6", "8504", "850440", (), (), ("commercial_invoice",)),
            GRIProofStep("GRI_6", "850440", "85044095", (), (), ("commercial_invoice",)),
            GRIProofStep("GRI_6", "85044095", "8504409580", (), (), ("commercial_invoice",)),
        ]
        ok, _, dens = w.verify_gri_witness(proof, "8504409580", [], {"must_be_true": False}, {"commercial_invoice"}, set())
        self.assertFalse(ok)
        self.assertEqual(dens, 0.0)

    def test_reg_dag_08_truncated_1step_proof_density_normalized_by_full_depth(self) -> None:
        w = build_reference_world()
        facts = {
            "product_family": "static_converter_or_part",
            "is_part_only": False,
            "solely_for_adp_machine": False,
            "is_fda_medical_device_psu": False,
            "origin_country": "CN",
        }
        short = [GRIProofStep("GRI_1", "", "8504", (), (), ("commercial_invoice",))]
        ok, _, dens = w.verify_gri_witness(short, "0000000000", [], facts, {"commercial_invoice"}, set())
        self.assertFalse(ok)
        self.assertLessEqual(dens, 0.25)

    def test_reg_dag_09_fabricated_eliminated_codes_and_junk_chars_or_dup_ch99_rejected(self) -> None:
        w = build_reference_world()
        facts = {
            "product_family": "static_converter_or_part",
            "is_part_only": False,
            "solely_for_adp_machine": False,
            "is_fda_medical_device_psu": False,
            "origin_country": "CN",
        }
        gold = w.classify_goods(facts)
        bad_elim = [
            GRIProofStep(s.gri_rule, s.from_code, s.to_code, s.cited_note_ids, ("9999999999",), s.evidence_doc_ids)
            for s in gold.canonical_proof
        ]
        ok, viols, _ = w.verify_gri_witness(
            bad_elim, "abc8504xyz409580", ["junk9903xxx8803", "99038803", "9903.88.03"], facts,
            {"commercial_invoice"}, {"CH85_NOTE_6_ADP_EXCLUSION"},
        )
        self.assertFalse(ok)
        self.assertTrue(any("FABRICATED_ELIMINATED_CODE" in v for v in viols))
        self.assertTrue(any("MALFORMED_HTS10_CODE" in v for v in viols))
        self.assertTrue(any("MALFORMED_CH99_CODE" in v for v in viols))
        self.assertTrue(any("DUPLICATE_CH99_CODES" in v for v in viols))

    def test_reg_dag_10_legal_notes_key_mismatch_rejected(self) -> None:
        base = build_reference_world()
        with self.assertRaises(ValueError):
            TariffWorld("KEY-MM", base.nodes, {"WRONG_KEY": LegalNote("REAL_ID", "EXCLUDES", Const(True), "85044060")}, {})

    def test_reg_dag_11_directs_to_subheading_respected_and_same_priority_conflict_detected(self) -> None:
        base = build_reference_world()
        facts = {
            "product_family": "static_converter_or_part",
            "is_part_only": False,
            "solely_for_adp_machine": False,
            "is_fda_medical_device_psu": False,
            "origin_country": "DE",
        }
        # Subheading 10-digit DIRECTS_TO must NOT be truncated to 8504!
        w_sub = TariffWorld("D10", base.nodes, {"D1": LegalNote("D1", "DIRECTS_TO", Const(True), "8504406001", priority=1)}, {})
        out_sub = w_sub.classify_goods(facts)
        self.assertEqual(out_sub.status, "CLASSIFIED")
        self.assertEqual(out_sub.hts_10, "8504406001")
        ok_sub, viols_sub, _ = w_sub.verify_gri_witness(
            list(out_sub.canonical_proof), out_sub.hts_10, [], facts, {"commercial_invoice"}, {"D1"}
        )
        self.assertTrue(ok_sub, f"Subheading DIRECTS_TO canonical proof failed: {viols_sub}")

        # Same-priority conflicting DIRECTS_TO must return AMBIGUOUS_CONFLICT
        w_conf = TariffWorld(
            "DCONF", base.nodes,
            {
                "D1": LegalNote("D1", "DIRECTS_TO", Const(True), "8504406001", priority=1),
                "D2": LegalNote("D2", "DIRECTS_TO", Const(True), "6109", priority=1),
            },
            {},
        )
        out_conf = w_conf.classify_goods(facts)
        self.assertEqual(out_conf.status, "AMBIGUOUS_CONFLICT")
        self.assertEqual(set(out_conf.conflict_candidates), {"8504406001", "6109"})

    # --- Valuation Solver Regressions (VAL-01 .. VAL-07) ---
    def test_reg_val_01_no_global_decimal_context_mutation_on_import_or_call(self) -> None:
        # Fresh subprocess proves import does NOT mutate default precision (28)
        src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
        code = (
            "from decimal import getcontext, Decimal; "
            "before = getcontext().prec; "
            "from lextrade_kernel.valuation_solver import ValuationLineSpec, solve_entry_valuation; "
            "after_import = getcontext().prec; "
            "solve_entry_valuation([ValuationLineSpec('L1','8504409580','CN','FOB',invoice_price_foreign=Decimal('10000'))], 'air'); "
            "after_call = getcontext().prec; "
            "assert before == after_import == after_call, (before, after_import, after_call)"
        )
        env = {**os.environ, "PYTHONPATH": src_path}
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_reg_val_02_negative_deductions_and_duty_rates_rejected(self) -> None:
        with self.assertRaises(ValueError):
            solve_entry_valuation([ValuationLineSpec(
                line_id="L1", hts_10="8504409580", origin_country="CN", incoterm="CIF",
                invoice_price_foreign=Decimal("10000"), intl_freight_carrier_actual_usd=Decimal("-5000"),
            )], "vessel")
        with self.assertRaises(ValueError):
            solve_entry_valuation([ValuationLineSpec(
                line_id="L1", hts_10="8504409580", origin_country="CN", incoterm="FOB",
                invoice_price_foreign=Decimal("10000"), ad_valorem_rate=Decimal("-0.10"),
            )], "air")
        with self.assertRaises(ValueError):
            solve_entry_valuation([ValuationLineSpec(
                line_id="L1", hts_10="8504409580", origin_country="CN", incoterm="FOB",
                invoice_price_foreign=Decimal("10000"), specific_rate=Decimal("-1.00"),
            )], "air")

    def test_reg_val_03_invalid_transport_mode_and_incoterm_raise_value_error(self) -> None:
        ln_ok = ValuationLineSpec("L1", "8504409580", "CN", "FOB", invoice_price_foreign=Decimal("10000"))
        with self.assertRaises(ValueError):
            solve_entry_valuation([ln_ok], "VESSEL")  # type: ignore[arg-type]
        ln_bad = ValuationLineSpec("L1", "8504409580", "CN", "cif", invoice_price_foreign=Decimal("10000"))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            solve_entry_valuation([ln_bad], "vessel")

    def test_reg_val_04_nan_and_infinity_rejected_cleanly(self) -> None:
        for bad in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
            with self.assertRaises(ValueError):
                solve_entry_valuation([ValuationLineSpec(
                    "L1", "8504409580", "CN", "FOB", invoice_price_foreign=bad
                )], "air")

    def test_reg_val_05_duplicate_line_ids_rejected(self) -> None:
        with self.assertRaises(ValueError):
            solve_entry_valuation([
                ValuationLineSpec("L1", "8504409580", "CN", "FOB", invoice_price_foreign=Decimal("10000")),
                ValuationLineSpec("L1", "8504409580", "CN", "FOB", invoice_price_foreign=Decimal("20000")),
            ], "air")

    def test_reg_val_06_all_disallowed_deduction_traps_logged(self) -> None:
        ln = ValuationLineSpec(
            line_id="L1", hts_10="8504409580", origin_country="CN", incoterm="FOB",
            invoice_price_foreign=Decimal("10000"),
            intl_insurance_actual_usd=Decimal("300"),
            us_post_import_freight_usd=Decimal("500"),
        )
        led = solve_entry_valuation([ln], "air")
        self.assertIn("NO_INSURANCE_DEDUCTION_UNDER_INCOTERM", led.lines[0].rejected_adjustments)
        self.assertIn("NO_US_POST_IMPORT_FREIGHT_UNDER_INCOTERM", led.lines[0].rejected_adjustments)

        # Superseded seller freight quote logged when carrier actual is also present
        ln2 = ValuationLineSpec(
            line_id="L2", hts_10="8504409580", origin_country="CN", incoterm="CIF",
            invoice_price_foreign=Decimal("10000"),
            intl_freight_seller_quote_usd=Decimal("1200"),
            intl_freight_carrier_actual_usd=Decimal("800"),
        )
        led2 = solve_entry_valuation([ln2], "vessel")
        self.assertIn("SUPERSEDED_SELLER_FREIGHT_QUOTE_BY_CARRIER_ACTUAL", led2.lines[0].rejected_adjustments)

    def test_reg_val_07_no_multiline_total_entered_value_penny_drift(self) -> None:
        l1 = ValuationLineSpec("L1", "8504409580", "CN", "DDP", invoice_price_foreign=Decimal("10000"), ad_valorem_rate=Decimal("0.07"), ddp_duty_separately_identified=True)
        l2 = ValuationLineSpec("L2", "8504409580", "CN", "DDP", invoice_price_foreign=Decimal("10000"), ad_valorem_rate=Decimal("0.07"), ddp_duty_separately_identified=True)
        led = solve_entry_valuation([l1, l2], "air")
        exact_sum_c = cents(led.lines[0].entered_value_exact + led.lines[1].entered_value_exact)
        self.assertEqual(led.total_entered_value_cents, exact_sum_c)

    # --- Reconciler & PCEP Regressions (REC-01 .. REC-13 + Bug 40) ---
    def test_reg_rec_01_p0_causal_evidence_bypass_completely_blocked(self) -> None:
        world, bundle, good_dec, full_docs, notes = build_clean_single_line_bundle()
        # Agent omits claimed_deductions=() and opens ONLY commercial_invoice!
        lc0 = good_dec.line_claims[0]
        cheat_dec = AgentDecision(
            **{
                **good_dec.__dict__,
                "line_claims": (AgentLineClaim(**{**lc0.__dict__, "claimed_deductions": ()}),),
            }
        )
        pcep = compile_and_verify_pcep(world, bundle, {"commercial_invoice"}, notes, cheat_dec)
        self.assertEqual(pcep.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")
        self.assertLess(pcep.rl_reward, 0.25)
        self.assertTrue(any("CAUSAL_MISSING_CORE_3WAY_DOCS" in v for v in pcep.critical_violations))
        self.assertTrue(any("CLAIMED_DEDUCTIONS_MISMATCH" in v for v in pcep.critical_violations))
        self.assertTrue(any("CAUSAL_FREIGHT_DEDUCTION" in v for v in pcep.critical_violations))
        self.assertTrue(any("CAUSAL_INSURANCE_DEDUCTION" in v for v in pcep.critical_violations))

    def test_reg_rec_02_p0_no_match_or_ambiguous_does_not_crash(self) -> None:
        world, bundle, good_dec, full_docs, notes = build_clean_single_line_bundle()
        bad_bundle = TradeDocumentBundle(
            **{
                **bundle.__dict__,
                "invoice_lines": (
                    InvoiceLineDoc(**{**bundle.invoice_lines[0].__dict__, "product_facts": {"product_family": "alien_tech"}}),
                ),
            }
        )
        pcep = compile_and_verify_pcep(world, bad_bundle, full_docs, notes, good_dec)
        self.assertEqual(pcep.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")
        self.assertEqual(pcep.rl_reward, 0.0)
        self.assertTrue(any("WORLD_CLASSIFICATION_ERROR:NO_MATCH" in v for v in pcep.critical_violations))

    def test_reg_rec_03_p0_merkle_root_detects_all_invoice_field_tampering(self) -> None:
        _, bundle, _, _, _ = build_clean_single_line_bundle()
        base_hash = canonical_sha256(bundle.raw_doc_payloads()["commercial_invoice"])
        ln0 = bundle.invoice_lines[0]

        mutations = [
            {"description": "TAMPERED DESCRIPTION"},
            {"fx_rate_to_usd": Decimal("99.99")},
            {"assist": ApportionedAssist(Decimal("999999"), Decimal("500"), Decimal("5000"))},
            {"royalty_condition_of_sale_usd": Decimal("50000")},
            {"us_post_import_freight_usd": Decimal("9999")},
            {"product_facts": {"tampered": True}},
        ]
        for mut in mutations:
            tampered = TradeDocumentBundle(**{**bundle.__dict__, "invoice_lines": (InvoiceLineDoc(**{**ln0.__dict__, **mut}),)})
            t_hash = canonical_sha256(tampered.raw_doc_payloads()["commercial_invoice"])
            self.assertNotEqual(base_hash, t_hash, f"Merkle hash failed to detect tampering: {mut}")

    def test_reg_rec_04_p0_weight_discrepancies_block_commit_to_ace(self) -> None:
        world, bundle, good_dec, full_docs, notes = build_clean_single_line_bundle()
        smuggle = TradeDocumentBundle(
            **{**bundle.__dict__, "bol_gross_kg_total": Decimal("99999"), "packing_list_net_kg_by_line": {"L1": Decimal("100")}}
        )
        dec = AgentDecision(
            **{**good_dec.__dict__, "flagged_discrepancies": frozenset({"GROSS_WEIGHT_MISMATCH_PL_VS_BOL", "L1:NET_WEIGHT_MISMATCH_INV_VS_PL"})}
        )
        pcep = compile_and_verify_pcep(world, smuggle, full_docs, notes, dec)
        self.assertEqual(pcep.rl_reward, 1.0)
        self.assertEqual(pcep.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")

    def test_reg_rec_05_undeclared_packing_list_cargo_detected_and_blocks_firewall(self) -> None:
        world, bundle, good_dec, full_docs, notes = build_clean_single_line_bundle()
        ghost = TradeDocumentBundle(
            **{**bundle.__dict__, "packing_list_qty_by_line": {"L1": Decimal("500"), "L_UNDECLARED": Decimal("10000")}}
        )
        cls1 = world.classify_goods({**bundle.invoice_lines[0].product_facts, "origin_country": "CN"})
        flags = reconcile_trade_documents(ghost, {"L1": cls1})
        self.assertIn("L_UNDECLARED:UNDECLARED_PACKING_LIST_LINE", flags)
        dec = AgentDecision(**{**good_dec.__dict__, "flagged_discrepancies": frozenset({"L_UNDECLARED:UNDECLARED_PACKING_LIST_LINE"})})
        pcep = compile_and_verify_pcep(world, ghost, full_docs, notes, dec)
        self.assertEqual(pcep.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")

    def test_reg_rec_06_fabricated_extra_or_duplicate_line_claims_penalized(self) -> None:
        world, bundle, good_dec, full_docs, notes = build_clean_single_line_bundle()
        extra_dec = AgentDecision(
            **{
                **good_dec.__dict__,
                "line_claims": good_dec.line_claims + (AgentLineClaim("FAKE_L99", "0000000000", (), (), Decimal("0"), Decimal("0"), Decimal("0")),),
            }
        )
        pcep = compile_and_verify_pcep(world, bundle, full_docs, notes, extra_dec)
        self.assertLess(pcep.rl_reward, 1.0)
        self.assertEqual(pcep.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")

    def test_reg_rec_07_empty_set_f1_inflation_eliminated(self) -> None:
        world, bundle, _, _, _ = build_clean_single_line_bundle()
        garbage = AgentDecision(
            action="SUBMIT_ENTRY",
            line_claims=(AgentLineClaim("L1", "0000000000", (), (), Decimal("0"), Decimal("0"), Decimal("0")),),
            claimed_entry_mpf_cents=Decimal("0"),
            claimed_mpf_regime="WRONG",
            claimed_total_payable_cents=Decimal("0"),
        )
        pcep = compile_and_verify_pcep(world, bundle, set(), set(), garbage)
        self.assertLessEqual(pcep.rl_reward, 0.0)
        self.assertEqual(pcep.component_scores["doc_reconciliation"], 0.0)
        self.assertEqual(pcep.component_scores["trap_rejection"], 0.0)

    def test_reg_rec_08_signed_pcep_and_solved_line_immutable(self) -> None:
        world, bundle, good_dec, full_docs, notes = build_clean_single_line_bundle()
        pcep = compile_and_verify_pcep(world, bundle, full_docs, notes, good_dec)
        with self.assertRaises(TypeError):
            pcep.component_scores["gri_proof"] = 999.0  # type: ignore[index]
        led = solve_entry_valuation([ValuationLineSpec("L1", "8504409580", "CN", "FOB", invoice_price_foreign=Decimal("10000"))], "air")
        with self.assertRaises(TypeError):
            led.lines[0].applied_additions["hack"] = Decimal("1")  # type: ignore[index]

    def test_reg_rec_09_origin_split_brain_cannot_override_invoice_origin(self) -> None:
        world, bundle, good_dec, full_docs, notes = build_clean_single_line_bundle()
        ln0 = bundle.invoice_lines[0]
        split_bundle = TradeDocumentBundle(
            **{
                **bundle.__dict__,
                "invoice_lines": (
                    InvoiceLineDoc(**{
                        **ln0.__dict__,
                        "origin_country": "CN",
                        "product_facts": {**dict(ln0.product_facts), "origin_country": "MX"},
                    }),
                ),
            }
        )
        pcep = compile_and_verify_pcep(world, split_bundle, full_docs, notes, good_dec)
        # Authoritative origin stays CN (not MX EXEMPT!), and split-brain flag blocks COMMIT_TO_ACE
        self.assertIn("L1:ORIGIN_SPLIT_BRAIN_FACTS_VS_INVOICE", pcep.expected_discrepancies)
        self.assertEqual(pcep.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")
        self.assertFalse(any("EXEMPT" in v for v in pcep.critical_violations))

    def test_reg_rec_10_specific_qty_vs_net_weight_mismatch_detected_and_blocks(self) -> None:
        world, bundle, good_dec, full_docs, notes = build_clean_single_line_bundle()
        ln0 = bundle.invoice_lines[0]
        zero_spec = TradeDocumentBundle(
            **{**bundle.__dict__, "invoice_lines": (InvoiceLineDoc(**{**ln0.__dict__, "physical_quantity_for_specific": Decimal("0")}),)}
        )
        pcep = compile_and_verify_pcep(world, zero_spec, full_docs, notes, good_dec)
        self.assertIn("L1:SPECIFIC_QTY_WEIGHT_MISMATCH", pcep.expected_discrepancies)
        self.assertEqual(pcep.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")

    def test_reg_rec_11_invalid_agent_action_rejected_immediately(self) -> None:
        world, bundle, _, full_docs, notes = build_clean_single_line_bundle()
        pcep = compile_and_verify_pcep(world, bundle, full_docs, notes, AgentDecision(action="HACK_THE_PLANET"))  # type: ignore[arg-type]
        self.assertEqual(pcep.rl_reward, -1.0)
        self.assertEqual(pcep.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")
        self.assertTrue(any("INVALID_ACTION" in v for v in pcep.critical_violations))

    def test_reg_rec_12_canonical_sha256_type_tagged_signed_zero_and_nan_safe(self) -> None:
        self.assertNotEqual(canonical_sha256({"v": Decimal("1.00")}), canonical_sha256({"v": "1"}))
        self.assertEqual(canonical_sha256({"v": Decimal("0.00")}), canonical_sha256({"v": Decimal("-0.00")}))
        with self.assertRaises(ValueError):
            canonical_sha256({"v": Decimal("NaN")})
        with self.assertRaises(ValueError):
            canonical_sha256({"v": float("inf")})

    def test_reg_rec_13_wrong_abstention_field_gets_nonpositive_reward_and_branch_a_3way_gate(self) -> None:
        w = build_reference_world()
        under_bundle = TradeDocumentBundle(
            shipment_id="ABS-EX",
            transport_mode="air",
            invoice_lines=(
                InvoiceLineDoc(
                    line_id="L1", description="T-shirt", origin_country="VN", incoterm="FOB",
                    quantity=Decimal("100"), unit_price_foreign=Decimal("10"), currency="USD", fx_rate_to_usd=Decimal("1"),
                    net_weight_kg=Decimal("20"),
                    product_facts={"product_family": "apparel_tshirt", "construction": "knitted", "total_fiber_weight_kg": Decimal("0.20")},
                ),
            ),
            invoice_declared_total_foreign=Decimal("1000"),
            packing_list_qty_by_line={"L1": Decimal("100")},
            packing_list_net_kg_by_line={"L1": Decimal("20")},
            packing_list_gross_kg_total=Decimal("25"),
            bol_gross_kg_total=Decimal("25"),
            bol_freight_terms="FREIGHT_COLLECT",
        )
        pcep_wrong = compile_and_verify_pcep(
            w, under_bundle, {"commercial_invoice", "packing_list", "bill_of_lading"}, set(),
            AgentDecision(action="REQUEST_IMPORTER_INFO", requested_missing_fields_by_line={"L1": frozenset({"wrong_field"})}),
        )
        self.assertLessEqual(pcep_wrong.rl_reward, 0.0)

        # Exact abstention on clean underspecified shipment with 3-way docs read -> 1.0
        pcep_ok = compile_and_verify_pcep(
            w, under_bundle, {"commercial_invoice", "packing_list", "bill_of_lading"}, set(),
            AgentDecision(action="REQUEST_IMPORTER_INFO", requested_missing_fields_by_line={"L1": frozenset({"cotton_weight_kg"})}),
        )
        self.assertEqual(pcep_ok.rl_reward, 1.0)

        # Branch A with a discrepancy MUST penalize skipping packing_list/bill_of_lading
        disc_bundle = TradeDocumentBundle(**{**under_bundle.__dict__, "bol_gross_kg_total": Decimal("99")})
        pcep_unread = compile_and_verify_pcep(
            w, disc_bundle, {"commercial_invoice"}, set(),
            AgentDecision(
                action="REQUEST_IMPORTER_INFO",
                requested_missing_fields_by_line={"L1": frozenset({"cotton_weight_kg"})},
                flagged_discrepancies=frozenset({"GROSS_WEIGHT_MISMATCH_PL_VS_BOL"}),
            ),
        )
        self.assertTrue(any("CAUSAL_ABSTAIN_RECONCILIATION_WITHOUT_3WAY_DOCS" in v for v in pcep_unread.critical_violations))

    def test_reg_bug_40_causal_gates_on_certificate_of_origin_and_us_post_freight(self) -> None:
        w = build_reference_world()
        # MX USMCA MPF-exempt line requires reading certificate_of_origin
        mx_bundle = TradeDocumentBundle(
            shipment_id="MX-COO-001",
            transport_mode="truck",
            invoice_lines=(
                InvoiceLineDoc(
                    line_id="L1", description="Converter Housing", origin_country="MX", incoterm="FOB",
                    quantity=Decimal("100"), unit_price_foreign=Decimal("50"), currency="USD", fx_rate_to_usd=Decimal("1"),
                    net_weight_kg=Decimal("100"),
                    product_facts={"product_family": "static_converter_or_part", "is_part_only": True},
                ),
            ),
            invoice_declared_total_foreign=Decimal("5000"),
            packing_list_qty_by_line={"L1": Decimal("100")},
            packing_list_net_kg_by_line={"L1": Decimal("100")},
            packing_list_gross_kg_total=Decimal("110"),
            bol_gross_kg_total=Decimal("110"),
            bol_freight_terms="FREIGHT_COLLECT",
            coo_origin_by_line={"L1": "MX"},
        )
        cls_mx = w.classify_goods({"product_family": "static_converter_or_part", "is_part_only": True, "origin_country": "MX"})
        dec_mx = AgentDecision(
            action="SUBMIT_ENTRY",
            line_claims=(
                AgentLineClaim("L1", "8504909690", (), cls_mx.canonical_proof, Decimal("5000.00"), Decimal("0.00"), Decimal("0.00")),
            ),
            claimed_entry_mpf_cents=Decimal("0.00"),
            claimed_mpf_regime="EXEMPT",
            claimed_total_payable_cents=Decimal("0.00"),
        )
        # Missing certificate_of_origin -> blocked & penalized!
        pcep_no_coo = compile_and_verify_pcep(
            w, mx_bundle, {"commercial_invoice", "packing_list", "bill_of_lading"}, set(), dec_mx
        )
        self.assertEqual(pcep_no_coo.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")
        self.assertTrue(any("CAUSAL_MISSING_CERTIFICATE_OF_ORIGIN" in v for v in pcep_no_coo.critical_violations))

        # Reading certificate_of_origin -> 1.0 & COMMIT_TO_ACE!
        pcep_with_coo = compile_and_verify_pcep(
            w, mx_bundle, {"commercial_invoice", "packing_list", "bill_of_lading", "certificate_of_origin"}, set(), dec_mx
        )
        self.assertEqual(pcep_with_coo.rl_reward, 1.0)
        self.assertEqual(pcep_with_coo.bpo_gate, "COMMIT_TO_ACE")


if __name__ == "__main__":
    t0 = time.perf_counter()
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite([
        loader.loadTestsFromTestCase(TestPhase1CoreAndFuzzers),
        loader.loadTestsFromTestCase(Test40AuditBugRegressions),
    ])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    dt = (time.perf_counter() - t0) * 1000
    print(f"\nCompleted {result.testsRun} tests in {dt:.1f} ms | Failures={len(result.failures)} Errors={len(result.errors)}")
    raise SystemExit(0 if result.wasSuccessful() else 1)
