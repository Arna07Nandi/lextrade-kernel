"""
lextrade-kernel (v0.3.3) — Prime Intellect `verifiers.v1` Taskset & Stateful MCP Toolset
========================================================================================
Native `verifiers.v1` implementation using `vf.State` synchronization and deterministic
`TradeComplianceSandbox.replay_trace()` so tool servers and task scoring stay 100%
decoupled across subprocess/remote MCP runtimes.

Core `lextrade-kernel` remains zero-dependency.
"""
from __future__ import annotations

import json
from typing import Any

from lextrade_kernel.episode_factory import (
    CustomsEpisode,
    EpisodeArchetype,
    build_compiled_multichapter_world,
    generate_episode,
)
from lextrade_kernel.sandbox import TradeComplianceSandbox
from lextrade_kernel.verifiers_env import (
    ARCHETYPES,
    DEFAULT_SYSTEM_PROMPT,
    recommended_max_turns,
)


def build_v1_task_specs(
    num_episodes: int = 20,
    seed_start: int = 100,
    counterfactual: bool = True,
) -> list[dict[str, Any]]:
    """Framework-agnostic builder for v1 TaskData rows (testable without `verifiers` installed)."""
    compiled, rulings = build_compiled_multichapter_world()
    specs: list[dict[str, Any]] = []
    for i in range(num_episodes):
        seed = seed_start + i
        arch: EpisodeArchetype = ARCHETYPES[i % len(ARCHETYPES)]
        ep = generate_episode(
            seed=seed,
            archetype=arch,
            counterfactual=counterfactual,
            base_world=compiled.world,
            base_rulings=rulings,
        )
        with TradeComplianceSandbox(ep, max_steps=recommended_max_turns(ep) + 4) as sb:
            init_obs = sb.reset()
        prompt_text = f"{DEFAULT_SYSTEM_PROMPT}\n\nEPISODE PACKET:\n{json.dumps(init_obs, indent=2)}"
        specs.append({
            "idx": i,
            "prompt": prompt_text,
            "episode_id": ep.episode_id,
            "seed": seed,
            "archetype": arch,
            "counterfactual": counterfactual,
            "expected_bpo_gate": ep.expected_bpo_gate,
            "recommended_max_turns": recommended_max_turns(ep),
        })
    return specs


def _rebuild_episode(seed: int, archetype: EpisodeArchetype, counterfactual: bool = True) -> CustomsEpisode:
    compiled, rulings = build_compiled_multichapter_world()
    return generate_episode(
        seed=seed,
        archetype=archetype,
        counterfactual=counterfactual,
        base_world=compiled.world,
        base_rulings=rulings,
    )


try:
    import verifiers.v1 as vf  # type: ignore[import-not-found]
    _HAS_VERIFIERS_V1 = True
except ImportError:
    vf = None  # type: ignore[assignment]
    _HAS_VERIFIERS_V1 = False


if _HAS_VERIFIERS_V1:

    class LexTradeState(vf.State):  # type: ignore[misc]
        """JSON-serializable rollout state synchronized between MCP Toolset and Task scoring."""
        seed: int = 100
        archetype: str = "CLEAN_MULTI_LINE_DDP"
        counterfactual: bool = True
        tool_trace: list[dict[str, Any]] = []


    class LexTradeTaskData(vf.TaskData):  # type: ignore[misc]
        """Immutable per-episode metadata for a LexTrade customs task."""
        episode_id: str
        seed: int
        archetype: str
        counterfactual: bool = True
        expected_bpo_gate: str
        recommended_max_turns: int = 30


    class LexTradeTasksetConfig(vf.TasksetConfig):  # type: ignore[misc]
        """CLI / TOML configurable parameters for LexTradeTaskset."""
        num_episodes: int = 20
        seed_start: int = 100
        counterfactual: bool = True


    class LexTradeToolset(vf.Toolset[vf.ToolsetConfig, LexTradeState]):  # type: ignore[misc]
        """Stateful 10-tool U.S. Customs Broker MCP Toolset synced via vf.State."""

        def _dispatch(self, name: str, args: dict[str, Any]) -> str:
            ep = _rebuild_episode(
                seed=self.state.seed,
                archetype=self.state.archetype,  # type: ignore[arg-type]
                counterfactual=self.state.counterfactual,
            )
            trace = list(self.state.tool_trace)
            with TradeComplianceSandbox(ep, max_steps=max(64, len(trace) + 4)) as sb:
                sb.reset()
                for prev in trace:
                    if sb.done:
                        break
                    sb.step(str(prev.get("tool", "")), prev.get("args") or {})
                if sb.done:
                    obs: dict[str, Any] = {"error": "EPISODE_ALREADY_TERMINATED"}
                else:
                    obs, _rew, _done = sb.step(name, args)
                    trace.append({"tool": name, "args": args})
                    self.state.tool_trace = trace
            return json.dumps(obs)

        @vf.tool
        async def list_documents(self) -> str:
            """List all available trade document IDs in the shipment packet."""
            return self._dispatch("list_documents", {})

        @vf.tool
        async def read_document(self, doc_id: str) -> str:
            """Read a specific trade document (commercial_invoice, packing_list, bill_of_lading, etc.)."""
            return self._dispatch("read_document", {"doc_id": doc_id})

        @vf.tool
        async def search_hts(self, query: str, limit: int = 8) -> str:
            """Full-text search over the frozen HTS tariff schedule for this episode."""
            return self._dispatch("search_hts", {"query": query, "limit": limit})

        @vf.tool
        async def get_hts_node(self, code: str) -> str:
            """Inspect a specific HTS code (4/6/8/10 digits), its rates, children, and residual status."""
            return self._dispatch("get_hts_node", {"code": code})

        @vf.tool
        async def list_legal_notes(self) -> str:
            """List all binding Chapter and Section legal note IDs in this tariff world."""
            return self._dispatch("list_legal_notes", {})

        @vf.tool
        async def read_legal_note(self, note_id: str) -> str:
            """Read the full text of a binding legal note before citing it in a GRI proof."""
            return self._dispatch("read_legal_note", {"note_id": note_id})

        @vf.tool
        async def search_cross_rulings(self, query: str, limit: int = 5) -> str:
            """Search frozen CBP CROSS rulings for precedent on similar merchandise."""
            return self._dispatch("search_cross_rulings", {"query": query, "limit": limit})

        @vf.tool
        async def lookup_cross_ruling(self, ruling_id: str) -> str:
            """Look up a specific CBP CROSS ruling by ID, including revocation status."""
            return self._dispatch("lookup_cross_ruling", {"ruling_id": ruling_id})

        @vf.tool
        async def list_ch99_remedies(self) -> str:
            """List active Chapter 99 Section 301/232 remedies and exclusions in this tariff world."""
            return self._dispatch("list_ch99_remedies", {})

        @vf.tool
        async def submit_decision(self, decision: dict[str, Any]) -> str:
            """Submit the final SUBMIT_ENTRY or REQUEST_IMPORTER_INFO decision for PCEP verification."""
            return self._dispatch("submit_decision", decision)


    class LexTradeTask(vf.Task[LexTradeTaskData, vf.TaskConfig, LexTradeState]):  # type: ignore[misc]
        """Single deterministic U.S. customs episode with pure-trace PCEP replay scoring."""

        async def setup(self, trace: Any, runtime: Any) -> None:
            trace.state.seed = self.data.seed
            trace.state.archetype = self.data.archetype
            trace.state.counterfactual = self.data.counterfactual
            trace.state.tool_trace = []

        async def finalize(self, trace: Any) -> None:
            """Deterministically replay trace.state.tool_trace to compute and store PCEP results."""
            info = getattr(trace, "info", None)
            if info is None:
                info = {}
            ep = _rebuild_episode(
                seed=self.data.seed,
                archetype=self.data.archetype,  # type: ignore[arg-type]
                counterfactual=self.data.counterfactual,
            )
            pcep = TradeComplianceSandbox.replay_trace(ep, list(trace.state.tool_trace))
            if pcep is None:
                info["lextrade_rl_reward"] = -1.0
                info["lextrade_bpo_gate"] = "ESCALATE_TO_LICENSED_BROKER"
                info["lextrade_passed"] = False
                info["lextrade_violations"] = ["TIMEOUT_WITHOUT_SUBMIT_DECISION"]
            else:
                info["lextrade_rl_reward"] = float(pcep.rl_reward)
                info["lextrade_bpo_gate"] = pcep.bpo_gate
                info["lextrade_passed"] = bool(
                    pcep.rl_reward == 1.0 and pcep.bpo_gate == ep.expected_bpo_gate
                )
                info["lextrade_violations"] = list(pcep.critical_violations)
                info["lextrade_packet_sha256"] = pcep.packet_sha256

        @vf.reward
        async def pcep_reward(self, trace: Any) -> float:
            """Dense Proof-Carrying Entry Packet RL reward in [-1.0, 1.0]."""
            info = getattr(trace, "info", None) or {}
            return float(info.get("lextrade_rl_reward", -1.0))

        @vf.metric
        async def pass_at_1(self, trace: Any) -> float:
            """Exact-pass binary metric (1.0 iff rl_reward == 1.0 and bpo_gate matches)."""
            info = getattr(trace, "info", None) or {}
            return 1.0 if info.get("lextrade_passed", False) else 0.0


    class LexTradeTaskset(vf.Taskset[LexTradeTask, LexTradeTasksetConfig]):  # type: ignore[misc]
        """Prime Intellect Environments Hub Taskset for U.S. customs compliance RL."""

        def load(self) -> list[LexTradeTask]:
            specs = build_v1_task_specs(
                num_episodes=self.config.num_episodes,
                seed_start=self.config.seed_start,
                counterfactual=self.config.counterfactual,
            )
            return [
                LexTradeTask(LexTradeTaskData(**spec), self.config.task)
                for spec in specs
            ]


    __all__ = [
        "LexTradeState",
        "LexTradeTaskData",
        "LexTradeTasksetConfig",
        "LexTradeToolset",
        "LexTradeTask",
        "LexTradeTaskset",
        "build_v1_task_specs",
    ]
else:
    __all__ = ["build_v1_task_specs"]
