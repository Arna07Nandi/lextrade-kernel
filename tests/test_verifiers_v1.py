"""Unit tests for lextrade_kernel.verifiers_v1 (Prime Intellect verifiers v1 Taskset)."""
from __future__ import annotations

import unittest

from lextrade_kernel.verifiers_v1 import build_v1_task_specs


class TestVerifiersV1Taskset(unittest.TestCase):
    def test_build_v1_task_specs_returns_all_five_archetypes(self) -> None:
        specs = build_v1_task_specs(num_episodes=5, seed_start=100, counterfactual=True)
        self.assertEqual(len(specs), 5)
        archetypes = {s["archetype"] for s in specs}
        self.assertEqual(len(archetypes), 5)
        for idx, spec in enumerate(specs):
            self.assertEqual(spec["idx"], idx)
            self.assertIn("EPISODE PACKET:", spec["prompt"])
            self.assertGreaterEqual(spec["recommended_max_turns"], 24)


if __name__ == "__main__":
    unittest.main()
