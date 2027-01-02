"""
lextrade-kernel (Phase 2 v0.3.0) — USITC Compiler, FTS5 Store, 500-World Isomorphism,
200-Episode Factory & Tool-Calling Sandbox Verification Suite
"""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

from lextrade_kernel.cross_store import CrossRulingRecord, FrozenAuthorityStore, sanitize_fts5_query
from lextrade_kernel.episode_factory import EpisodeArchetype, build_compiled_multichapter_world, generate_episode
from lextrade_kernel.mutator import format_hts_dotted, mutate_world_isomorphic
from lextrade_kernel.reconciler import AgentDecision, AgentLineClaim, compile_and_verify_pcep
from lextrade_kernel.sandbox import OPENAI_TOOL_SCHEMAS, TradeComplianceSandbox
from lextrade_kernel.tariff_dag import GRIProofStep
from lextrade_kernel.usitc_compiler import (
    UnsupportedDutyRateError,
    compile_usitc_file,
    compile_usitc_json_to_world,
    parse_special_fta_mpf_exempt_origins,
    parse_usitc_duty_rate,
)


class TestUSITCCompiler(unittest.TestCase):
    def test_duty_rate_parser_valid_and_invalid(self) -> None:
        for raw, adv, spec, unit in [
            (None, Decimal("0"), Decimal("0"), "kg"),
            ("Free 1/", Decimal("0"), Decimal("0"), "kg"),
            ("2.5%", Decimal("0.025"), Decimal("0"), "kg"),
            ("3.2¢/kg + 4.5%", Decimal("0.045"), Decimal("0.032"), "kg"),
            ("16.5% + $1.10/doz. 1/", Decimal("0.165"), Decimal("1.10"), "doz"),
            ("$0.50/sq. m", Decimal("0"), Decimal("0.50"), "m2"),
        ]:
            p = parse_usitc_duty_rate(raw)
            self.assertEqual((p.ad_valorem_rate, p.specific_rate, p.specific_unit), (adv, spec, unit))
        for bad in ("See 9903.88.03", "2.5% + 3.0%", "4¢/liter", "2.5% +"):
            with self.assertRaises(UnsupportedDutyRateError):
                parse_usitc_duty_rate(bad)

    def test_special_fta_and_compiler_bridges(self) -> None:
        sp = parse_special_fta_mpf_exempt_origins("Free (A*,AU,CL,P,S,SG)")
        self.assertTrue({"CA", "MX", "AU", "CL", "SG", "CR"}.issubset(sp))
        self.assertNotIn("CN", sp)
        compiled, _ = build_compiled_multichapter_world()
        self.assertIn("610910", compiled.synthesized_bridge_codes)
        self.assertEqual(compiled.world.nodes["8504409580"].ad_valorem_rate, Decimal("0.015"))
        self.assertEqual(compiled.world.nodes["8504409580"].specific_rate, Decimal("0.20"))
        self.assertIn("Power supplies for automatic data processing", compiled.breadcrumbs_by_code["8504406001"])

        rows = [
            {"htsno": "8504", "indent": "0", "description": "Transformers", "general": "", "special": ""},
            {"htsno": "8504.40", "indent": "1", "description": "Static converters", "general": "", "special": ""},
            {"htsno": "8504.40.85", "indent": "2", "description": "Other", "general": "See 9903.88.03", "special": "Free (S)"},
        ]
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "slice.json"
            fp.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaises(UnsupportedDutyRateError):
                compile_usitc_file(fp, "STRICT", strict_rates=True)
            res = compile_usitc_file(fp, "LENIENT", strict_rates=False)
            self.assertEqual(res.unsupported_rate_rows, (("85044085", "See 9903.88.03"),))
            self.assertIn("8504408500", res.synthesized_stat_leaf_codes)


class TestFrozenAuthorityStore(unittest.TestCase):
    def test_fts5_revocations_injection_safety_and_tamper_detection(self) -> None:
        compiled, rulings = build_compiled_multichapter_world()
        with FrozenAuthorityStore(":memory:") as store:
            sha = store.load_snapshot("USITC-2026-Q4", compiled.world, rulings)
            self.assertTrue(store.verify_corpus_integrity().intact)
            self.assertEqual(store.verify_corpus_integrity().expected_corpus_sha256, sha)

            active_ids = {r.ruling_id for r in store.search_cross_rulings("48V converter", active_only=True)}
            self.assertIn("N318942", active_ids)
            self.assertNotIn("N301105", active_ids)

            for nasty in ('AC/DC 8504.40.95 NOT OR NEAR/3 " * : ; --', "***:::", "", 'code:8504" OR 1=1; DROP TABLE hts_nodes;--'):
                store.search_hts(nasty)
                store.search_cross_rulings(nasty)
            self.assertTrue(store.verify_corpus_integrity().intact)

            store._conn.execute("UPDATE hts_nodes SET ad_valorem_rate = '0.00' WHERE code = '7318152065';")
            store._conn.commit()
            self.assertFalse(store.verify_corpus_integrity().intact)
        self.assertEqual(sanitize_fts5_query("...///!!!"), "")


class TestCounterfactualIsomorphismAndSandbox(unittest.TestCase):
    def test_500_world_isomorphism_fuzzer(self) -> None:
        compiled, rulings = build_compiled_multichapter_world()
        base = compiled.world
        vectors = [
            {"product_family": "static_converter_or_part", "is_part_only": False, "solely_for_adp_machine": False, "is_fda_medical_device_psu": False, "origin_country": "CN"},
            {"product_family": "static_converter_or_part", "is_part_only": False, "solely_for_adp_machine": False, "is_fda_medical_device_psu": True, "origin_country": "CN"},
            {"product_family": "static_converter_or_part", "is_part_only": True, "origin_country": "MX"},
            {"product_family": "apparel_tshirt", "construction": "knitted", "cotton_weight_kg": Decimal("0.15"), "total_fiber_weight_kg": Decimal("0.20"), "gender_group": "mens", "origin_country": "VN"},
            {"product_family": "steel_fastener", "material": "steel", "is_threaded_bolt": True, "shank_diameter_mm": Decimal("10"), "has_commerce_sec232_exclusion": False, "origin_country": "DE"},
            {"product_family": "apparel_tshirt", "construction": "knitted", "total_fiber_weight_kg": Decimal("0.20"), "gender_group": "mens", "origin_country": "VN"},
            {"product_family": "static_converter_or_part", "is_part_only": False, "solely_for_adp_machine": False, "origin_country": "CN"},
        ]
        gold_base = [base.classify_goods(v) for v in vectors]
        memorized_hits = 0
        for seed in range(1, 501):
            cf = mutate_world_isomorphic(base, seed=seed, rulings=rulings, perturb_rates=True)
            for oc, nc in cf.code_map.items():
                self.assertNotEqual(oc, nc)
                self.assertNotIn(nc[:2], ("98", "99"))
            for v, gw in zip(vectors, gold_base):
                gcf = cf.world.classify_goods(v)
                self.assertEqual(gcf.status, gw.status)
                self.assertEqual(gcf.decisive_missing_fields, gw.decisive_missing_fields)
                if gw.status == "CLASSIFIED":
                    assert gw.hts_10 is not None and gcf.hts_10 is not None
                    self.assertEqual(gcf.hts_10, cf.translate_hts(gw.hts_10))
                    if gcf.hts_10 == gw.hts_10:
                        memorized_hits += 1
                    if seed % 10 == 0:
                        tp = cf.translate_proof(gw.canonical_proof)
                        qn = {nid for s in tp for nid in s.cited_note_ids}
                        ok, viols, dens = cf.world.verify_gri_witness(list(tp), gcf.hts_10, list(gcf.active_ch99_codes), v, {"commercial_invoice"}, qn)
                        self.assertTrue(ok, str(viols))
                        self.assertEqual(dens, 1.0)
        self.assertEqual(memorized_hits, 0)

    def test_200_episodes_and_sandbox_tool_loop(self) -> None:
        compiled, rulings = build_compiled_multichapter_world()
        archetypes: tuple[EpisodeArchetype, ...] = (
            "CLEAN_MULTI_LINE_DDP", "UNDERSPECIFIED_ABSTENTION",
            "FIREWALL_CONTRADICTION", "CAPPED_MPF_HIGH_VALUE", "FLOORED_MPF_LOW_VALUE",
        )
        for idx, arch in enumerate(archetypes):
            for k in range(40):
                ep = generate_episode(idx * 1000 + k + 1, arch, counterfactual=(k % 5 != 0), base_world=compiled.world, base_rulings=rulings)
                self.assertEqual(ep.verified_reference_pcep.rl_reward, 1.0)
                self.assertEqual(ep.verified_reference_pcep.bpo_gate, ep.expected_bpo_gate)

        # Verify TradeComplianceSandbox end-to-end tool loop + OpenAI tool schemas
        self.assertEqual(len(OPENAI_TOOL_SCHEMAS), 10)
        ep = generate_episode(42, "CLEAN_MULTI_LINE_DDP", counterfactual=True, base_world=compiled.world, base_rulings=rulings)
        with TradeComplianceSandbox(ep) as sb:
            init = sb.reset()
            self.assertIn("commercial_invoice", init["available_documents"])
            self.assertIn("hits", sb.step("search_hts", {"query": "static converter"})[0])
            self.assertIn("note_ids", sb.step("list_legal_notes", {})[0])
            self.assertIn("remedies", sb.step("list_ch99_remedies", {})[0])
            for doc_id in sorted(ep.reference_accessed_docs):
                sb.step("read_document", {"doc_id": doc_id})
            for nid in sorted(ep.reference_queried_notes):
                sb.step("read_legal_note", {"note_id": nid})
            obs, rew, done = sb.step("submit_decision", {"decision": ep.reference_decision})
            self.assertTrue(done)
            self.assertEqual(rew, 1.0)
            self.assertEqual(obs["bpo_gate"], "COMMIT_TO_ACE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
