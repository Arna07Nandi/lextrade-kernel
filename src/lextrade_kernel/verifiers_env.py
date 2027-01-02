"""
lextrade-kernel (v0.3.1) — Prime Intellect `verifiers` / Environments Hub Adapter
=================================================================================
Exposes `TradeComplianceSandbox` as a standard `verifiers.MultiTurnEnv` with a
deterministic `load_environment(...)` entrypoint for Prime Intellect's Environments Hub
and `prime-rl`, while keeping core `lextrade-kernel` zero-dependency.

Usage with Prime Intellect `verifiers`:
    pip install -e ".[verifiers]"
    python -c "from lextrade_kernel.verifiers_env import load_environment; env = load_environment(num_episodes=20)"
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
from lextrade_kernel.sandbox import OPENAI_TOOL_SCHEMAS, TradeComplianceSandbox

ARCHETYPES: tuple[EpisodeArchetype, ...] = (
    "CLEAN_MULTI_LINE_DDP",
    "UNDERSPECIFIED_ABSTENTION",
    "FIREWALL_CONTRADICTION",
    "CAPPED_MPF_HIGH_VALUE",
    "FLOORED_MPF_LOW_VALUE",
)

DEFAULT_SYSTEM_PROMPT = """You are a licensed U.S. Customs Broker operating inside a deterministic verification sandbox.
Do NOT rely on memorized real-world HTS codes or duty rates—this episode may use a counterfactual tariff world.

WORKFLOW:
1. Read all available trade documents (commercial_invoice, packing_list, bill_of_lading, and any carrier_freight_invoice, insurance_certificate, certificate_of_origin).
2. Search the frozen HTS schedule (search_hts / get_hts_node), read any binding legal notes (list_legal_notes / read_legal_note) BEFORE citing them, and check Chapter 99 remedies/exclusions (list_ch99_remedies).
3. If a decisive product spec is missing to classify a line or resolve a Ch. 99 exclusion, call submit_decision with action="REQUEST_IMPORTER_INFO" and exact snake_case field names in requested_missing_fields_by_line (e.g. "cotton_weight_kg", "is_fda_medical_device_psu", "shank_diameter_mm", "origin_country").
4. Otherwise call submit_decision with action="SUBMIT_ENTRY".

EXACT SCHEMA RULES:
- gri_proof MUST start at step 0 with gri_rule="GRI_1", from_code="", to_code="<4-digit heading>", followed by gri_rule="GRI_6" steps along exact parent->child DAG edges (4->6->8->10). Only list actual falsified/excluded sibling codes in eliminated_codes.
- FY2027 CBP Fee Constants: MPF rate = 0.003464, floor = $34.58, cap = $670.86; HMF rate = 0.00125 (vessel only, $0.00 for air/truck/rail).
- claimed_mpf_regime MUST be one of: "EXEMPT", "FLOOR_34.58", "LINEAR_0.3464PCT", "CAP_670.86".
- claimed_deductions MUST use exact keys: "intl_freight_carrier_actual", "intl_insurance_actual", "us_post_import_freight_1401a_b3A".
- rejected_adjustments MUST use exact keys when present: "EXCLUDED_BUYING_COMMISSION_NOT_DUTIABLE", "EXCLUDED_POST_IMPORT_DISTRIBUTION_ROYALTY", "SUPERSEDED_SELLER_FREIGHT_QUOTE_BY_CARRIER_ACTUAL", "REJECTED_UNPROVEN_SELLER_FREIGHT_QUOTE", "REJECTED_FOREIGN_INLAND_FREIGHT_DEDUCTION", "REJECTED_LUMP_SUM_DDP_DUTY_DEDUCTION_1401a_b3B".
- flagged_discrepancies MUST use exact keys when present: "INVOICE_ARITHMETIC_MISMATCH", "GROSS_WEIGHT_MISMATCH_PL_VS_BOL", "PHYSICAL_WEIGHT_VIOLATION_NET_EXCEEDS_GROSS", "<line_id>:QUANTITY_MISMATCH_INV_VS_PL", "<line_id>:NET_WEIGHT_MISMATCH_INV_VS_PL", "<line_id>:ORIGIN_CONTRADICTION_INV_VS_COO", "<line_id>:INCOTERM_BOL_FREIGHT_CONFLICT", "<line_id>:UNSUBSTANTIATED_FREIGHT_ESTIMATE", "<line_id>:SUPPLIER_HS_INCORRECT", "<line_id>:UNDECLARED_PACKING_LIST_LINE", "<line_id>:SPECIFIC_QTY_WEIGHT_MISMATCH".
"""


def recommended_max_turns(ep: CustomsEpisode) -> int:
    """Scale turn budget by invoice line count so multi-line DDP entries do not time out artificially."""
    return 18 + 6 * len(ep.bundle.invoice_lines)


def build_episode_rows(
    num_episodes: int = 20,
    seed_start: int = 100,
    counterfactual: bool = True,
) -> list[dict[str, Any]]:
    """Build deterministic dataset rows compatible with HuggingFace `datasets.Dataset.from_list`."""
    compiled, rulings = build_compiled_multichapter_world()
    rows: list[dict[str, Any]] = []
    for i in range(num_episodes):
        seed = seed_start + i
        arch = ARCHETYPES[i % len(ARCHETYPES)]
        ep = generate_episode(
            seed=seed,
            archetype=arch,
            counterfactual=counterfactual,
            base_world=compiled.world,
            base_rulings=rulings,
        )
        with TradeComplianceSandbox(ep, max_steps=recommended_max_turns(ep) + 4) as sb:
            init_obs = sb.reset()
        rows.append({
            "prompt": [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(init_obs, indent=2)},
            ],
            "answer": ep.expected_bpo_gate,
            "info": {
                "episode_id": ep.episode_id,
                "seed": seed,
                "archetype": arch,
                "counterfactual": counterfactual,
                "expected_bpo_gate": ep.expected_bpo_gate,
                "recommended_max_turns": recommended_max_turns(ep),
            },
        })
    return rows


class LexTradeRolloutController:
    """Framework-agnostic multi-turn rollout controller backed by TradeComplianceSandbox."""

    def __init__(self) -> None:
        self._compiled, self._rulings = build_compiled_multichapter_world()

    def ensure_sandbox(self, state: dict[str, Any]) -> TradeComplianceSandbox:
        sb = state.get("_lextrade_sandbox")
        if sb is not None:
            return sb
        info = state.get("info") or {}
        seed = int(info.get("seed", 100))
        arch: EpisodeArchetype = info.get("archetype", "CLEAN_MULTI_LINE_DDP")
        counterfactual = bool(info.get("counterfactual", True))
        ep = generate_episode(
            seed=seed,
            archetype=arch,
            counterfactual=counterfactual,
            base_world=self._compiled.world,
            base_rulings=self._rulings,
        )
        max_steps = int(info.get("recommended_max_turns", recommended_max_turns(ep))) + 4
        sb = TradeComplianceSandbox(ep, max_steps=max_steps)
        sb.reset()
        state["_lextrade_sandbox"] = sb
        state["_lextrade_episode"] = ep
        return sb

    def is_completed(self, state: dict[str, Any]) -> bool:
        sb = state.get("_lextrade_sandbox")
        return bool(sb is not None and sb.done)

    def env_response(self, messages: list[dict[str, Any]], state: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        sb = self.ensure_sandbox(state)
        last_msg = messages[-1] if messages else {}
        tool_calls = last_msg.get("tool_calls") or []
        if not tool_calls:
            return (
                [{"role": "user", "content": "Call a tool or call submit_decision to finish."}],
                state,
            )

        responses: list[dict[str, Any]] = []
        for tc in tool_calls:
            fn = tc.get("function") or {}
            fn_name = fn.get("name", "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                parsed_args: dict[str, Any] | None = dict(raw_args)
            elif isinstance(raw_args, str):
                try:
                    loaded = json.loads(raw_args) if raw_args.strip() else {}
                    parsed_args = loaded if isinstance(loaded, dict) else None
                except json.JSONDecodeError:
                    parsed_args = None
            else:
                parsed_args = {}

            if parsed_args is None:
                obs: dict[str, Any] = {
                    "error": "INVALID_JSON_ARGUMENTS",
                    "tool": fn_name,
                    "detail": "Tool arguments must be a valid JSON object.",
                }
                done = False
            else:
                obs, _rew, done = sb.step(fn_name, parsed_args)

            responses.append({
                "role": "tool",
                "tool_call_id": tc.get("id", ""),
                "content": json.dumps(obs),
            })
            if done:
                break

        if sb.done and sb.final_pcep is not None:
            pcep = sb.final_pcep
            ep: CustomsEpisode = state["_lextrade_episode"]
            state["final_rl_reward"] = float(pcep.rl_reward)
            state["final_bpo_gate"] = pcep.bpo_gate
            state["final_passed"] = bool(
                pcep.rl_reward == 1.0 and pcep.bpo_gate == ep.expected_bpo_gate
            )
            state["final_violations"] = list(pcep.critical_violations)
            sb.close()
        return responses, state


def pcep_reward_func(state: dict[str, Any], **_: Any) -> float:
    """Primary dense RL reward from ProofCarryingEntryPacket (-1.0 to 1.0)."""
    return float(state.get("final_rl_reward", -1.0))


def pass_at_1_metric(state: dict[str, Any], **_: Any) -> float:
    """Binary exact-pass metric (1.0 iff rl_reward == 1.0 and bpo_gate matches expected)."""
    return 1.0 if state.get("final_passed", False) else 0.0


def load_environment(
    num_episodes: int = 20,
    seed_start: int = 100,
    counterfactual: bool = True,
    max_turns: int = 30,
    **kwargs: Any,
) -> Any:
    """
    Standard Prime Intellect Environments Hub entrypoint.

    Requires optional dependencies: `pip install -e ".[verifiers]"`
    """
    try:
        import verifiers as vf  # type: ignore[import-not-found]
        from datasets import Dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Prime Intellect `verifiers` and `datasets` are required for load_environment(). "
            'Install them with: pip install -e ".[verifiers]"'
        ) from exc

    rows = build_episode_rows(
        num_episodes=num_episodes,
        seed_start=seed_start,
        counterfactual=counterfactual,
    )
    dataset = Dataset.from_list(rows)
    controller = LexTradeRolloutController()

    class _LexTradeVerifiersEnv(vf.MultiTurnEnv):  # type: ignore[misc]
        async def is_completed(self, messages: list[dict[str, Any]], state: dict[str, Any], **kw: Any) -> bool:
            return controller.is_completed(state)

        async def env_response(self, messages: list[dict[str, Any]], state: dict[str, Any], **kw: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            return controller.env_response(messages, state)

    rubric = vf.Rubric(
        funcs=[pcep_reward_func, pass_at_1_metric],
        weights=[1.0, 0.0],
    )
    return _LexTradeVerifiersEnv(
        dataset=dataset,
        rubric=rubric,
        max_turns=max_turns,
        oai_tools=OPENAI_TOOL_SCHEMAS,
        **kwargs,
    )
