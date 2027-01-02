"""Reliability & adversarial fuzzing regression tests for TradeComplianceSandbox (v0.3.3)."""
from __future__ import annotations

import unittest

import lextrade_kernel
from lextrade_kernel.episode_factory import build_compiled_multichapter_world, generate_episode
from lextrade_kernel.sandbox import TradeComplianceSandbox


class TestSandboxReliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.compiled, cls.rulings = build_compiled_multichapter_world()
        cls.ep = generate_episode(
            seed=100,
            archetype="CLEAN_MULTI_LINE_DDP",
            counterfactual=True,
            base_world=cls.compiled.world,
            base_rulings=cls.rulings,
        )

    def test_search_limit_clamping_and_bad_types(self) -> None:
        for bad_lim in [-5, 0, 10**9, "abc", None, True]:
            with TradeComplianceSandbox(self.ep, max_steps=20) as sb:
                sb.reset()
                obs1, rew1, done1 = sb.step("search_hts", {"query": "cotton", "limit": bad_lim})
                obs2, rew2, done2 = sb.step("search_cross_rulings", {"query": "cotton", "limit": bad_lim})
                self.assertIn("hits", obs1)
                self.assertIn("rulings", obs2)
                self.assertLessEqual(len(obs1["hits"]), 50)
                self.assertLessEqual(len(obs2["rulings"]), 50)
                self.assertEqual(rew1, 0.0)
                self.assertFalse(done1 or done2)

    def test_malformed_submit_decision_never_crashes(self) -> None:
        malformed_payloads = [
            {"action": "SUBMIT_ENTRY", "line_claims": "oops"},
            {"action": "SUBMIT_ENTRY", "line_claims": [123, None, "bad"]},
            {"action": "SUBMIT_ENTRY", "line_claims": [{"line_id": "L1", "gri_proof": "bad"}]},
            {"action": "SUBMIT_ENTRY", "line_claims": [{"line_id": "L1", "gri_proof": [42]}]},
            {"action": "REQUEST_IMPORTER_INFO", "requested_missing_fields_by_line": "bad"},
            {"action": "SUBMIT_ENTRY", "flagged_discrepancies": "NOT_A_LIST"},
        ]
        for payload in malformed_payloads:
            with TradeComplianceSandbox(self.ep, max_steps=20) as sb:
                sb.reset()
                obs, rew, done = sb.step("submit_decision", payload)
                self.assertTrue(done)
                self.assertLessEqual(rew, 0.0)
                self.assertIn("packet_sha256", obs)

    def test_replay_trace_reproduces_exact_pcep_hash(self) -> None:
        with TradeComplianceSandbox(self.ep) as sb:
            sb.reset()
            for doc_id in sorted(self.ep.reference_accessed_docs):
                sb.step("read_document", {"doc_id": doc_id})
            for nid in sorted(self.ep.reference_queried_notes):
                sb.step("read_legal_note", {"note_id": nid})
            _obs, rew, done = sb.step("submit_decision", {"decision": self.ep.reference_decision})
            self.assertTrue(done)
            self.assertEqual(rew, 1.0)
            orig_pcep = sb.final_pcep
            recorded_trace = list(sb.trace)

        assert orig_pcep is not None
        # Replay with serializable decision payload (not Python object) via episode reference
        replayed = TradeComplianceSandbox.replay_trace(self.ep, recorded_trace[:-1])
        self.assertIsNone(replayed)  # No submit_decision yet

        # Replay full trace including oracle decision
        full_trace = recorded_trace[:-1] + [{"tool": "submit_decision", "args": {"decision": self.ep.reference_decision}}]
        replayed_full = TradeComplianceSandbox.replay_trace(self.ep, full_trace)
        assert replayed_full is not None
        self.assertEqual(replayed_full.packet_sha256, orig_pcep.packet_sha256)
        self.assertEqual(replayed_full.rl_reward, 1.0)

    def test_public_exports_include_core_symbols(self) -> None:
        self.assertIn("TradeComplianceSandbox", lextrade_kernel.__all__)
        self.assertIn("compile_and_verify_pcep", lextrade_kernel.__all__)
        self.assertEqual(lextrade_kernel.__version__, "0.3.3")


if __name__ == "__main__":
    unittest.main()
