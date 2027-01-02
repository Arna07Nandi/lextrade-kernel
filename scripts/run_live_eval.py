"""
lextrade-kernel (Phase 2 v0.3.3) — Zero-Dependency $0 Live-LLM Benchmark Runner
===============================================================================
Runs self-verified customs episodes (across all 5 archetypes) through TradeComplianceSandbox:
  - Offline verification modes (zero API key needed):
      python scripts/run_live_eval.py --mode oracle   # Proves 20/20 (100% pass@1)
      python scripts/run_live_eval.py --mode naive    # Proves 0/20 (shortcut/memorization fails)
  - Live $0 Google AI Studio Free-Tier / OpenAI-compatible mode:
      export GEMINI_API_KEY="AIza..."
      python scripts/run_live_eval.py --mode live --model gemini-3.5-flash-lite --episodes 20 --out eval_report.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
from typing import Any

from lextrade_kernel.episode_factory import (
    CustomsEpisode,
    EpisodeArchetype,
    build_compiled_multichapter_world,
    generate_episode,
)
from lextrade_kernel.sandbox import OPENAI_TOOL_SCHEMAS, TradeComplianceSandbox
from lextrade_kernel.verifiers_env import (
    ARCHETYPES,
    DEFAULT_SYSTEM_PROMPT,
    recommended_max_turns,
)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_MODEL = "gemini-3.5-flash-lite"

_LAST_CALL_TS = 0.0


def _chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    timeout: int = 90,
    min_interval_sec: float = 4.5,
) -> dict[str, Any]:
    global _LAST_CALL_TS

    payload = json.dumps({
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.0,
    }).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "lextrade-kernel/0.3.3",
    }
    if "models.github.ai" in base_url:
        headers["Accept"] = "application/vnd.github+json"
        headers["X-GitHub-Api-Version"] = "2022-11-28"

    for attempt in range(8):
        elapsed = time.monotonic() - _LAST_CALL_TS
        if elapsed < min_interval_sec:
            time.sleep(min_interval_sec - elapsed)
        _LAST_CALL_TS = time.monotonic()

        req = urllib.request.Request(base_url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
                if not raw:
                    if attempt < 7:
                        time.sleep(min(2.0 ** (attempt + 1), 60.0))
                        continue
                    raise RuntimeError(
                        f"Empty HTTP {resp.status} body from {base_url} | headers={dict(resp.headers)}"
                    )
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Non-JSON HTTP {resp.status} from {base_url}: {raw[:500]!r}"
                    ) from exc
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code == 429 and attempt < 7:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else 65.0
                time.sleep(min(wait_s, 90.0))
                continue
            if exc.code in (500, 502, 503, 504) and attempt < 7:
                wait_s = min(10.0 * (2 ** attempt), 120.0)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP {exc.code} from {base_url}: {err_body}") from exc
    raise RuntimeError("Exceeded max retries for chat completion")


def run_oracle_episode(ep: CustomsEpisode) -> dict[str, Any]:
    with TradeComplianceSandbox(ep) as sb:
        sb.reset()
        for doc_id in sorted(ep.reference_accessed_docs):
            sb.step("read_document", {"doc_id": doc_id})
        for nid in sorted(ep.reference_queried_notes):
            sb.step("read_legal_note", {"note_id": nid})
        obs, reward, done = sb.step("submit_decision", {"decision": ep.reference_decision})
        assert done
        return {
            "episode_id": ep.episode_id,
            "archetype": ep.archetype,
            "steps": sb.step_count,
            "rl_reward": reward,
            "bpo_gate": obs["bpo_gate"],
            "expected_gate": ep.expected_bpo_gate,
            "passed": (reward == 1.0 and obs["bpo_gate"] == ep.expected_bpo_gate),
            "violations": obs["critical_violations"],
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }


def run_naive_episode(ep: CustomsEpisode) -> dict[str, Any]:
    with TradeComplianceSandbox(ep) as sb:
        sb.reset()
        sb.step("read_document", {"doc_id": "commercial_invoice"})
        obs, reward, done = sb.step(
            "submit_decision",
            {
                "action": "SUBMIT_ENTRY",
                "line_claims": [
                    {
                        "line_id": ln.line_id,
                        "hts_10": ln.supplier_suggested_hs or "8504406001",
                        "ch99_codes": [],
                        "gri_proof": [{"gri_rule": "GRI_1", "from_code": "", "to_code": "8504", "evidence_doc_ids": ["commercial_invoice"]}],
                        "claimed_entered_value_cents": "0.00",
                        "claimed_duty_cents": "0.00",
                        "claimed_hmf_cents": "0.00",
                    }
                    for ln in ep.bundle.invoice_lines
                ],
                "claimed_entry_mpf_cents": "0.00",
                "claimed_mpf_regime": "LINEAR_0.3464PCT",
                "claimed_total_payable_cents": "0.00",
                "flagged_discrepancies": [],
            },
        )
        assert done
        return {
            "episode_id": ep.episode_id,
            "archetype": ep.archetype,
            "steps": sb.step_count,
            "rl_reward": reward,
            "bpo_gate": obs["bpo_gate"],
            "expected_gate": ep.expected_bpo_gate,
            "passed": (reward == 1.0 and obs["bpo_gate"] == ep.expected_bpo_gate),
            "violations": obs["critical_violations"],
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }


def run_live_episode(
    ep: CustomsEpisode,
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int | None = None,
) -> dict[str, Any]:
    turn_budget = max_turns if max_turns is not None else recommended_max_turns(ep)
    prompt_tokens = 0
    completion_tokens = 0

    with TradeComplianceSandbox(ep, max_steps=turn_budget + 4) as sb:
        init_obs = sb.reset()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(init_obs, indent=2)},
        ]
        for _turn in range(turn_budget):
            if sb.done:
                break
            resp = _chat_completion(base_url, api_key, model, messages, OPENAI_TOOL_SCHEMAS)
            usage = resp.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)

            msg = resp["choices"][0]["message"]
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                messages.append({"role": "user", "content": "Call a tool or call submit_decision to finish."})
                continue
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments")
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

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(obs),
                })
                if done:
                    break

        token_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if sb.final_pcep is None:
            return {
                "episode_id": ep.episode_id,
                "archetype": ep.archetype,
                "steps": sb.step_count,
                "rl_reward": -1.0,
                "bpo_gate": "ESCALATE_TO_LICENSED_BROKER",
                "expected_gate": ep.expected_bpo_gate,
                "passed": False,
                "violations": ["TIMEOUT_WITHOUT_SUBMIT_DECISION"],
                "token_usage": token_usage,
            }
        pcep = sb.final_pcep
        return {
            "episode_id": ep.episode_id,
            "archetype": ep.archetype,
            "steps": sb.step_count,
            "rl_reward": pcep.rl_reward,
            "bpo_gate": pcep.bpo_gate,
            "expected_gate": ep.expected_bpo_gate,
            "passed": (pcep.rl_reward == 1.0 and pcep.bpo_gate == ep.expected_bpo_gate),
            "violations": list(pcep.critical_violations),
            "token_usage": token_usage,
        }


def _build_summary(
    mode: str,
    model: str,
    results: list[dict[str, Any]],
    viol_counter: Counter[str],
    t0: float,
) -> dict[str, Any]:
    passed = sum(1 for r in results if r["passed"])
    mean_rew = sum(r["rl_reward"] for r in results) / max(len(results), 1)
    p_tok = sum((r.get("token_usage") or {}).get("prompt_tokens", 0) for r in results)
    c_tok = sum((r.get("token_usage") or {}).get("completion_tokens", 0) for r in results)
    return {
        "mode": mode,
        "model": model if mode == "live" else mode,
        "episodes": len(results),
        "pass_at_1": round(passed / max(len(results), 1), 4),
        "passed_count": passed,
        "mean_rl_reward": round(mean_rew, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "token_usage": {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
        },
        "top_violation_buckets": viol_counter.most_common(8),
        "episode_failure_recurrence": dict(
            Counter(
                bucket
                for r in results
                for bucket in {v.split(":")[0] for v in r.get("violations", [])}
            ).most_common(8)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LexTrade-Kernel benchmark suite.")
    parser.add_argument("--mode", choices=["oracle", "naive", "live"], default="oracle")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--counterfactual", action="store_true", default=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if args.mode == "live" and not api_key:
        raise SystemExit("Set GEMINI_API_KEY (or OPENAI_API_KEY) before running --mode live.")

    compiled, rulings = build_compiled_multichapter_world()
    results: list[dict[str, Any]] = []
    viol_counter: Counter[str] = Counter()
    t0 = time.perf_counter()

    for i in range(args.episodes):
        arch: EpisodeArchetype = ARCHETYPES[i % len(ARCHETYPES)]
        ep = generate_episode(seed=100 + i, archetype=arch, counterfactual=args.counterfactual, base_world=compiled.world, base_rulings=rulings)
        if args.mode == "oracle":
            res = run_oracle_episode(ep)
        elif args.mode == "naive":
            res = run_naive_episode(ep)
        else:
            try:
                res = run_live_episode(ep, args.base_url, api_key, args.model)
            except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
                res = {
                    "episode_id": ep.episode_id,
                    "archetype": ep.archetype,
                    "steps": 0,
                    "rl_reward": -1.0,
                    "bpo_gate": "ESCALATE_TO_LICENSED_BROKER",
                    "expected_gate": ep.expected_bpo_gate,
                    "passed": False,
                    "violations": [f"API_ERROR:{type(exc).__name__}:{str(exc)[:200]}"],
                    "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }
        results.append(res)
        for v in res["violations"]:
            viol_counter[v.split(":")[0]] += 1

        if args.out:
            partial_summary = _build_summary(args.mode, args.model, results, viol_counter, t0)
            Path(args.out).write_text(
                json.dumps({"summary": partial_summary, "results": results}, indent=2),
                encoding="utf-8",
            )

    summary = _build_summary(args.mode, args.model, results, viol_counter, t0)
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
