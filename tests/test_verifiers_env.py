"""Unit tests for lextrade_kernel.verifiers_env (Prime Intellect verifiers adapter)."""
from __future__ import annotations

import json
import unittest

from lextrade_kernel.verifiers_env import (
    LexTradeRolloutController,
    build_episode_rows,
    pass_at_1_metric,
    pcep_reward_func,
)


class TestVerifiersEnvAdapter(unittest.TestCase):
    def test_build_episode_rows_structure(self) -> None:
        rows = build_episode_rows(num_episodes=5, seed_start=100, counterfactual=True)
        self.assertEqual(len(rows), 5)
        for row in rows:
            self.assertEqual(len(row["prompt"]), 2)
            self.assertEqual(row["prompt"][0]["role"], "system")
            self.assertEqual(row["prompt"][1]["role"], "user")
            self.assertIn("recommended_max_turns", row["info"])
            self.assertGreaterEqual(row["info"]["recommended_max_turns"], 24)

    def test_controller_handles_malformed_json_explicitly(self) -> None:
        rows = build_episode_rows(num_episodes=1, seed_start=100, counterfactual=True)
        ctrl = LexTradeRolloutController()
        state = {"info": rows[0]["info"]}
        bad_msg = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_bad_1",
                    "function": {"name": "read_document", "arguments": "{not valid json"},
                }
            ],
        }
        resps, state = ctrl.env_response([bad_msg], state)
        self.assertEqual(len(resps), 1)
        payload = json.loads(resps[0]["content"])
        self.assertEqual(payload["error"], "INVALID_JSON_ARGUMENTS")
        self.assertFalse(ctrl.is_completed(state))
        state["_lextrade_sandbox"].close()

    def test_controller_oracle_rollout_scores_one(self) -> None:
        rows = build_episode_rows(num_episodes=1, seed_start=101, counterfactual=True)
        ctrl = LexTradeRolloutController()
        state = {"info": rows[0]["info"]}
        ctrl.ensure_sandbox(state)
        ep = state["_lextrade_episode"]

        tool_calls = []
        idx = 0
        for doc_id in sorted(ep.reference_accessed_docs):
            tool_calls.append({
                "id": f"c_{idx}",
                "function": {"name": "read_document", "arguments": json.dumps({"doc_id": doc_id})},
            })
            idx += 1
        for nid in sorted(ep.reference_queried_notes):
            tool_calls.append({
                "id": f"c_{idx}",
                "function": {"name": "read_legal_note", "arguments": json.dumps({"note_id": nid})},
            })
            idx += 1

        _, state = ctrl.env_response([{"role": "assistant", "tool_calls": tool_calls}], state)
        self.assertFalse(ctrl.is_completed(state))

        # Submit oracle decision directly via sandbox
        sb = state["_lextrade_sandbox"]
        obs, rew, done = sb.step("submit_decision", {"decision": ep.reference_decision})
        self.assertTrue(done)
        self.assertEqual(rew, 1.0)
        state["final_rl_reward"] = rew
        state["final_passed"] = (rew == 1.0 and obs["bpo_gate"] == ep.expected_bpo_gate)
        self.assertEqual(pcep_reward_func(state), 1.0)
        self.assertEqual(pass_at_1_metric(state), 1.0)
        sb.close()


if __name__ == "__main__":
    unittest.main()
