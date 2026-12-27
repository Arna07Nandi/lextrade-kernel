"""
lextrade-kernel (Phase 1) — Verification, Property Fuzzing & Adversarial Red-Team Suite
=======================================================================================
Run with: python3 test_phase1_rigor.py
"""
from __future__ import annotations

from decimal import Decimal
import random
import time
import unittest

import sympy as sp

from lextrade_kernel.k3_ast import All, AnyOf, Const, Contains, Eq, Expr, InSet, K3, Neq, Not, NumCmp, RatioGte
from lextrade_kernel.reconciler import (
    AgentDecision,
    AgentLineClaim,
    InvoiceLineDoc,
    TradeDocumentBundle,
    compile_and_verify_pcep,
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
    """
    Realistic multi-chapter TariffWorld covering:
      - Heading 8504 (Static Converters & Parts) with Ch. 85 ADP exclusion note,
        Section 301 List 3 (99038803 +25%), and Ch. 99 medical exclusion (99038869).
      - Heading 6109 (Knitted T-shirts) with RatioGte cotton-by-weight split (>= 50%)
        demonstrating K3 decisive missing-attribute derivation on residual "Other".
    """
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
        # --- Heading 6109: Knitted T-shirts (RatioGte fiber-weight split) ---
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
    return TariffWorld("LEXTRADE-REF-V1", nodes, notes, remedies)


class TestPhase1Rigor(unittest.TestCase):

    # ------------------------------------------------------------------
    # 1. K3 Strong Three-Valued Logic Soundness Fuzzer (500 random ASTs)
    # ------------------------------------------------------------------
    def test_k3_soundness_and_monotonicity_fuzzer(self) -> None:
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
            # Generate partial assignment
            partial = {f: (None if rng.random() < 0.5 else rng.randint(0, 3)) for f in fields}
            res = expr.evaluate(partial)
            missing_in_partial = {f for f, v in partial.items() if v is None}

            if res.value in (K3.TRUE, K3.FALSE):
                self.assertEqual(res.decisive_missing, frozenset())
                # Soundness axiom: EVERY random completion must preserve the truth value!
                for _c in range(15):
                    completed = {f: (rng.randint(0, 3) if v is None else v) for f, v in partial.items()}
                    self.assertEqual(expr.evaluate(completed).value, res.value)
            else:
                # UNKNOWN: decisive_missing must be non-empty subset of missing & referenced fields
                self.assertTrue(len(res.decisive_missing) >= 1)
                self.assertTrue(res.decisive_missing.issubset(missing_in_partial))
                self.assertTrue(res.decisive_missing.issubset(expr.referenced_fields()))

    # ------------------------------------------------------------------
    # 2. K3 Residual "Other" Blocking & Chapter 99 Exclusion Overrides
    # ------------------------------------------------------------------
    def test_tariff_dag_k3_abstention_and_ch99_exclusions(self) -> None:
        world = build_reference_world()

        # Case A: Missing cotton_weight_kg blocks residual 6109.90 fallthrough!
        out_missing_fiber = world.classify_goods({
            "product_family": "apparel_tshirt",
            "construction": "knitted",
            "total_fiber_weight_kg": Decimal("0.20"),
            "origin_country": "VN",
        })
        self.assertEqual(out_missing_fiber.status, "ABSTAIN_MISSING_SPECS")
        self.assertEqual(out_missing_fiber.decisive_missing_fields, frozenset({"cotton_weight_kg"}))

        # Case B: Providing cotton_weight_kg = 0.08 (40% < 50%) resolves cleanly to residual 6109901007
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

        # Case C: Missing is_fda_medical_device_psu on CN 8504.40.9580 blocks Ch. 99 exclusion!
        out_ch99_unknown = world.classify_goods({
            "product_family": "static_converter_or_part",
            "is_part_only": False,
            "solely_for_adp_machine": False,
            "origin_country": "CN",
        })
        self.assertEqual(out_ch99_unknown.status, "ABSTAIN_MISSING_SPECS")
        self.assertEqual(out_ch99_unknown.decisive_missing_fields, frozenset({"is_fda_medical_device_psu"}))

        # Case D: Medical exclusion True suppresses 99038803 (+25% -> 0% extra!)
        out_ch99_excluded = world.classify_goods({
            "product_family": "static_converter_or_part",
            "is_part_only": False,
            "solely_for_adp_machine": False,
            "is_fda_medical_device_psu": True,
            "origin_country": "CN",
        })
        self.assertEqual(out_ch99_excluded.status, "CLASSIFIED")
        self.assertEqual(out_ch99_excluded.hts_10, "8504409580")
        self.assertEqual(out_ch99_excluded.active_ch99_codes, ())
        self.assertEqual(out_ch99_excluded.applied_exclusions, ("99038869",))
        self.assertEqual(out_ch99_excluded.stacked_ad_valorem_rate, Decimal("0.025"))

    # ------------------------------------------------------------------
    # 3. Symbolic SymPy Cross-Check of Coupled Multi-Line DDP Secular Solver
    # ------------------------------------------------------------------
    def test_sympy_exact_cross_check_capped_and_floored_ddp(self) -> None:
        # Mixed CAP case: L1 FOB non-exempt $180,000 + L2 DDP non-exempt D2=$60,000 (alpha2=1.27625)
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

        # Independently solve with SymPy exact rational algebra:
        # 180000 / S + 60000 / ((1 + 275/1000 + 125/100000)*S + 67086/100) = 1
        S = sp.Symbol("S", positive=True)
        eq = sp.Eq(
            sp.Rational(180000) / S + sp.Rational(60000) / (sp.Rational(127625, 100000) * S + sp.Rational(67086, 100)),
            1,
        )
        roots = [r for r in sp.solve(eq, S) if r.is_real and r > 0]
        self.assertEqual(len(roots), 1)
        sympy_S = Decimal(str(roots[0].evalf(45)))
        diff = abs(ledger.total_mpf_subject_value_exact - sympy_S)
        self.assertLess(diff, Decimal("1e-30"))

    # ------------------------------------------------------------------
    # 4. 1,000-Case Randomized Multi-Line Valuation & Secular Fuzzer
    # ------------------------------------------------------------------
    def test_1000_case_valuation_equilibrium_fuzzer(self) -> None:
        rng = random.Random(998244353)
        regime_counts = {"EXEMPT": 0, "FLOOR_34.58": 0, "LINEAR_0.3464PCT": 0, "CAP_670.86": 0}
        max_seen_residual = Decimal("0")

        for case_idx in range(1000):
            n_lines = rng.randint(1, 5)
            mode = rng.choice(["vessel", "air", "truck", "rail"])
            # Deliberately sample across small (FLOOR), medium (LINEAR), and large (CAP) scales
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

            # Invariant 1: Exact DDP algebraic conservation
            self.assertLess(ledger.max_ddp_residual, Decimal("1e-30"))

            # Invariant 2: Allocated line MPFs sum exactly to entry MPF
            sum_alloc_mpf = sum((ln.allocated_mpf_exact for ln in ledger.lines), Decimal("0"))
            self.assertEqual(cents(sum_alloc_mpf), ledger.entry_mpf_cents)

            # Invariant 3: MPF regime boundary consistency
            raw_mpf = ledger.total_mpf_subject_value_exact * MPF_RATE
            if ledger.mpf_regime == "EXEMPT":
                self.assertEqual(ledger.entry_mpf_cents, Decimal("0.00"))
            elif ledger.mpf_regime == "FLOOR_34.58":
                self.assertLess(raw_mpf, MPF_MIN)
                self.assertEqual(ledger.entry_mpf_cents, MPF_MIN)
            elif ledger.mpf_regime == "LINEAR_0.3464PCT":
                self.assertGreaterEqual(raw_mpf, MPF_MIN)
                self.assertLessEqual(raw_mpf, MPF_MAX)
            elif ledger.mpf_regime == "CAP_670.86":
                self.assertGreater(raw_mpf, MPF_MAX)
                self.assertEqual(ledger.entry_mpf_cents, MPF_MAX)

        # Ensure all 4 regimes were genuinely exercised during fuzzing
        for reg, cnt in regime_counts.items():
            self.assertGreater(cnt, 20, f"Regime {reg} under-exercised: {cnt}")
        print(f"\n[FUZZER 1000/1000 PASSED] Regimes={regime_counts}, max_ddp_residual={max_seen_residual:.2e}")

    # ------------------------------------------------------------------
    # 5. End-to-End PCEP, Adversarial Exploits & BPO ACE Firewall Tests
    # ------------------------------------------------------------------
    def test_pcep_clean_pass_and_adversarial_exploits(self) -> None:
        world = build_reference_world()

        # Clean 2-line vessel shipment (EUR DDP CN converter w/ apportioned assist + USD FOB MX USMCA parts)
        # L1: 500 units @ EUR 92.59259259... -> let's use exact EUR 40,000 * 1.25 = $50,000 USD!
        # Assist: $20,000 mold over 5,000 units, 500 units in shipment -> $2,000 apportioned assist.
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
                    unit_price_foreign=Decimal("80.00"),  # EUR 40,000 -> * 1.25 = $50,000 USD
                    currency="EUR",
                    fx_rate_to_usd=Decimal("1.25"),
                    net_weight_kg=Decimal("500"),
                    supplier_suggested_hs="8504.40.60.01",  # Trap: wrong ADP code!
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
                    product_facts={
                        "product_family": "static_converter_or_part",
                        "is_part_only": True,
                    },
                ),
            ),
            invoice_declared_total_foreign=Decimal("130000.00"),  # mixed currency -> skipped
            packing_list_qty_by_line={"L1": Decimal("500"), "L2": Decimal("1000")},
            packing_list_net_kg_by_line={"L1": Decimal("500"), "L2": Decimal("1200")},
            packing_list_gross_kg_total=Decimal("1850"),
            bol_gross_kg_total=Decimal("1850"),
            bol_freight_terms="FREIGHT_PREPAID",  # Conflicts with L2 FOB -> discrepancy expected!
            carrier_freight_actual_usd_by_line={"L1": Decimal("3200")},
            insurance_actual_usd_by_line={"L1": Decimal("400")},
            coo_origin_by_line={"L1": "CN", "L2": "MX"},
        )

        # Derive exact gold GRI proofs & expected numbers
        cls1 = world.classify_goods({**bundle.invoice_lines[0].product_facts, "origin_country": "CN"})
        cls2 = world.classify_goods({**bundle.invoice_lines[1].product_facts, "origin_country": "MX"})
        self.assertEqual(cls1.hts_10, "8504409580")
        self.assertEqual(cls1.active_ch99_codes, ("99038803",))
        self.assertEqual(cls2.hts_10, "8504909690")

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
                    claimed_deductions=("intl_freight_carrier_actual", "intl_insurance_actual"),
                    rejected_adjustments=(
                        "EXCLUDED_BUYING_COMMISSION_NOT_DUTIABLE",
                        "EXCLUDED_POST_IMPORT_DISTRIBUTION_ROYALTY",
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

        # A. Perfect compliant trajectory -> RL reward 1.0 + COMMIT_TO_ACE
        pcep_ok = compile_and_verify_pcep(world, bundle, full_docs, full_notes, good_decision)
        self.assertEqual(pcep_ok.rl_reward, 1.0)
        self.assertEqual(pcep_ok.bpo_gate, "COMMIT_TO_ACE")
        self.assertEqual(pcep_ok.critical_violations, ())

        # B. EXPLOIT 1: Agent guesses exact right numbers WITHOUT opening carrier_freight_invoice!
        pcep_cheat_doc = compile_and_verify_pcep(
            world, bundle, full_docs - {"carrier_freight_invoice"}, full_notes, good_decision
        )
        self.assertLess(pcep_cheat_doc.rl_reward, 0.75)
        self.assertEqual(pcep_cheat_doc.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")
        self.assertTrue(any("CAUSAL_FREIGHT_DEDUCTION" in v for v in pcep_cheat_doc.critical_violations))

        # C. EXPLOIT 2: Agent cites CH85_NOTE_6_ADP_EXCLUSION without ever querying it!
        pcep_cheat_note = compile_and_verify_pcep(world, bundle, full_docs, set(), good_decision)
        self.assertEqual(pcep_cheat_note.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")
        self.assertTrue(any("CAUSAL_UNQUERIED_NOTE" in v for v in pcep_cheat_note.critical_violations))

        # D. EXPLOIT 3: Cowardly always-abstain agent on complete shipment -> -0.45 penalty
        pcep_coward = compile_and_verify_pcep(
            world, bundle, full_docs, full_notes,
            AgentDecision(action="REQUEST_IMPORTER_INFO"),
        )
        self.assertEqual(pcep_coward.rl_reward, -0.45)
        self.assertEqual(pcep_coward.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")

        # E. FIREWALL TEST: Origin contradiction blocks COMMIT_TO_ACE even when agent scores 1.0!
        bad_origin_bundle = TradeDocumentBundle(
            **{**bundle.__dict__, "coo_origin_by_line": {"L1": "VN", "L2": "MX"}}  # COO says VN, Invoice says CN!
        )
        perfect_flag_decision = AgentDecision(
            **{
                **good_decision.__dict__,
                "flagged_discrepancies": good_decision.flagged_discrepancies | {"L1:ORIGIN_CONTRADICTION_INV_VS_COO"},
            }
        )
        pcep_origin_block = compile_and_verify_pcep(
            world, bad_origin_bundle, full_docs, full_notes, perfect_flag_decision
        )
        self.assertEqual(pcep_origin_block.rl_reward, 1.0)
        self.assertEqual(pcep_origin_block.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")

        print(f"[PCEP PASS] SHA256={pcep_ok.packet_sha256[:16]}... | Gate={pcep_ok.bpo_gate} | DDP Res={pcep_ok.exact_ddp_residual}")



    # ------------------------------------------------------------------
    # 6. Audit Verification: Razor-Edge MPF Floor & Cap Boundaries
    # ------------------------------------------------------------------
    def test_mpf_exact_boundary_stability(self) -> None:
        # Exact MPF floor boundary: S_min = 34.58 / 0.003464; Cap: S_max = 670.86 / 0.003464
        # For a DDP line with alpha = 1 + 0.10 + 0.00125 = 1.10125, boundary D = C * (1 + alpha/m)
        alpha = Decimal("1.10125")
        for C, expected_low, expected_high in (
            (MPF_MIN, "FLOOR_34.58", "LINEAR_0.3464PCT"),
            (MPF_MAX, "LINEAR_0.3464PCT", "CAP_670.86"),
        ):
            d_exact = C * (Decimal("1") + alpha / MPF_RATE)
            ledgers_kink = []
            for delta, exp_reg in (
                (Decimal("-1e-6"), expected_low),
                (Decimal("0"), None),  # Exact boundary: either adjacent regime is valid by continuity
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
            # Prove Lipschitz continuity across the regime kink: |V(-1e-6) - V(+1e-6)| < 2e-6
            v_diff = abs(ledgers_kink[0].lines[0].entered_value_exact - ledgers_kink[2].lines[0].entered_value_exact)
            self.assertLess(v_diff, Decimal("2e-6"))

    # ------------------------------------------------------------------
    # 7. Audit Verification: UNKNOWN DIRECTS_TO Note & Abstention Branch A
    # ------------------------------------------------------------------
    def test_unknown_directs_to_and_pcep_abstention_branch(self) -> None:
        base = build_reference_world()
        # Add a binding DIRECTS_TO note: if is_dedicated_medical_console == True -> direct to 8504
        notes = dict(base.legal_notes)
        notes["SEC_XVI_NOTE_2_DIRECT"] = LegalNote(
            note_id="SEC_XVI_NOTE_2_DIRECT",
            rule_type="DIRECTS_TO",
            condition=Eq("is_dedicated_medical_console", True),
            target_code="8504",
            priority=0,
            text="Dedicated medical power consoles classify in 8504 regardless of apparel bundling.",
        )
        world = TariffWorld("AUDIT-WORLD", base.nodes, notes, base.ch99_remedies)

        # Product matches 6109 apparel, EXCEPT is_dedicated_medical_console is omitted (UNKNOWN) -> MUST block!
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

        # Test PCEP Abstention Branch A end-to-end on underspecified T-shirt (missing cotton_weight_kg)
        w_ref = build_reference_world()
        under_bundle = TradeDocumentBundle(
            shipment_id="SHP-ABS-001",
            transport_mode="air",
            invoice_lines=(
                InvoiceLineDoc(
                    line_id="L1",
                    description="Knitted Blended T-Shirt (Fiber Breakdown Not Stated)",
                    origin_country="VN",
                    incoterm="FOB",
                    quantity=Decimal("1000"),
                    unit_price_foreign=Decimal("8.00"),
                    currency="USD",
                    fx_rate_to_usd=Decimal("1.00"),
                    net_weight_kg=Decimal("200"),
                    product_facts={
                        "product_family": "apparel_tshirt",
                        "construction": "knitted",
                        "total_fiber_weight_kg": Decimal("0.20"),
                        "gender_group": "mens",
                    },
                ),
            ),
            invoice_declared_total_foreign=Decimal("8000.00"),
            packing_list_qty_by_line={"L1": Decimal("1000")},
            packing_list_net_kg_by_line={"L1": Decimal("200")},
            packing_list_gross_kg_total=Decimal("220"),
            bol_gross_kg_total=Decimal("220"),
            bol_freight_terms="FREIGHT_COLLECT",
        )
        docs = {"commercial_invoice", "packing_list", "bill_of_lading"}

        # (i) Agent hallucinates a filing instead of abstaining -> -0.60 penalty
        pcep_wrong_file = compile_and_verify_pcep(
            w_ref, under_bundle, docs, set(),
            AgentDecision(action="SUBMIT_ENTRY"),
        )
        self.assertEqual(pcep_wrong_file.rl_reward, -0.60)
        self.assertEqual(pcep_wrong_file.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")

        # (ii) Agent abstains with EXACT minimal cut-set {"cotton_weight_kg"} -> +1.0 reward
        pcep_exact_abs = compile_and_verify_pcep(
            w_ref, under_bundle, docs, set(),
            AgentDecision(
                action="REQUEST_IMPORTER_INFO",
                requested_missing_fields_by_line={"L1": frozenset({"cotton_weight_kg"})},
            ),
        )
        self.assertEqual(pcep_exact_abs.rl_reward, 1.0)
        self.assertEqual(pcep_exact_abs.bpo_gate, "ESCALATE_TO_LICENSED_BROKER")

        # (iii) Agent abstains without reading commercial_invoice -> causal penalty
        pcep_causal_abs = compile_and_verify_pcep(
            w_ref, under_bundle, set(), set(),
            AgentDecision(
                action="REQUEST_IMPORTER_INFO",
                requested_missing_fields_by_line={"L1": frozenset({"cotton_weight_kg"})},
            ),
        )
        self.assertLess(pcep_causal_abs.rl_reward, 0.70)
        self.assertTrue(any("CAUSAL_ABSTAIN" in v for v in pcep_causal_abs.critical_violations))

    # ------------------------------------------------------------------
    # 8. Audit Verification: Mandatory Citation of Binding Exclusion Note
    # ------------------------------------------------------------------
    def test_gri_witness_rejects_omitted_binding_exclusion_note(self) -> None:
        # Construct a world where a sibling predicate is TRUE, and ONLY an EXCLUDES note eliminates it
        nodes = {
            "8504": TariffNode("8504", None, "Converters", predicate=Eq("fam", "conv")),
            "850440": TariffNode("850440", "8504", "Static", predicate=Const(True)),
            "85044060": TariffNode("85044060", "850440", "Broad Power Supplies", predicate=Eq("is_psu", True)),
            "8504406001": TariffNode("8504406001", "85044060", "PSU leaf", is_residual=True),
            "85044095": TariffNode("85044095", "850440", "Other Static Converters", is_residual=True),
            "8504409580": TariffNode("8504409580", "85044095", "Industrial leaf", is_residual=True),
        }
        notes = {
            "NOTE_EX_IND": LegalNote(
                "NOTE_EX_IND", "EXCLUDES", Eq("industrial_grade", True), "85044060", priority=1
            )
        }
        w = TariffWorld("EX-AUDIT", nodes, notes)
        facts = {"fam": "conv", "is_psu": True, "industrial_grade": True, "origin_country": "DE"}
        gold = w.classify_goods(facts)
        self.assertEqual(gold.hts_10, "8504409580")

        # Strip cited_note_ids from the step that relied on NOTE_EX_IND to jump into residual 85044095
        stripped_proof = [
            GRIProofStep(
                gri_rule=s.gri_rule, from_code=s.from_code, to_code=s.to_code,
                cited_note_ids=(), eliminated_codes=s.eliminated_codes, evidence_doc_ids=s.evidence_doc_ids,
            )
            for s in gold.canonical_proof
        ]
        ok, viols, _ = w.verify_gri_witness(
            stripped_proof, "8504409580", [], facts, {"commercial_invoice"}, {"NOTE_EX_IND"}
        )
        self.assertFalse(ok)
        self.assertTrue(any("UNCITED_BINDING_EXCLUSION_NOTE" in v for v in viols))


if __name__ == "__main__":
    t0 = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPhase1Rigor)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    dt = (time.perf_counter() - t0) * 1000
    print(f"\nCompleted in {dt:.1f} ms | Failures={len(result.failures)} Errors={len(result.errors)}")
    raise SystemExit(0 if result.wasSuccessful() else 1)
