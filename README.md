# lextrade-kernel (v0.3.3)

Deterministic U.S. customs classification, statutory valuation, and Proof-Carrying Entry Packet (PCEP) verification kernel—packaged as a contamination-proof RL environment and pre-commit compliance firewall.

## Architecture

Zero runtime dependencies (Python 3.10+ standard library only). Built across two layers:

* **Formal Verification Core (Phase 1):**
  * **Kleene $K_3$ Statutory AST (`k3_ast.py`):** Exact three-valued logic (`TRUE`, `FALSE`, `UNKNOWN`) for missing-spec abstention.
  * **Typed HTSUS Tariff DAG (`tariff_dag.py`):** Strict GRI 1–6 proof-step verification, chapter/section legal notes, and Chapter 99 Section 301/232 remedies & exclusions.
  * **50-Digit Statutory Valuation Solver (`valuation_solver.py`):** Scoped `decimal.localcontext()` solver for 19 U.S.C. § 1401a & DDP fixed-point duty/MPF/HMF calculations (FY2027 CBP constants: MPF `0.3464%`, floor `$34.58`, cap `$670.86`; HMF `0.125%` vessel-only).
  * **3-Way Document Reconciler & PCEP Compiler (`reconciler.py`):** Cross-checks Commercial Invoice, Packing List, Bill of Lading, freight/insurance docs, and COO; emits a SHA-256 `ProofCarryingEntryPacket` with `COMMIT_TO_ACE` vs. `ESCALATE_TO_LICENSED_BROKER` gating.
* **Counterfactual RL Environment & Tool Sandbox (Phase 2 + v0.3.3):**
  * **USITC HTSUS JSON Compiler (`usitc_compiler.py`):** Compiles USITC JSON tariff schedules into typed DAGs with FTA/SPI MPF-exemption parsing.
  * **Frozen Authority Store (`cross_store.py`):** SQLite FTS5 store for HTSUS nodes and CBP CROSS rulings with revocation tracking and tamper detection.
  * **Alpha-Equivalent Counterfactual Mutator (`mutator.py`):** Applies Sattolo derangements to tariff codes so LLMs cannot pass via pretraining HTS memorization.
  * **Procedural Episode Generator (`episode_factory.py`):** Self-verified episodes across 5 archetypes (`CLEAN_MULTI_LINE_DDP`, `UNDERSPECIFIED_ABSTENTION`, `FIREWALL_CONTRADICTION`, `CAPPED_MPF_HIGH_VALUE`, `FLOORED_MPF_LOW_VALUE`).
  * **10-Tool Sandbox (`sandbox.py`):** Multi-turn broker loop (`TradeComplianceSandbox`) with causal tracking of accessed documents and read legal notes.
  * **Prime Intellect `verifiers` Adapter (`verifiers_env.py`):** Optional `load_environment()` entrypoint for `verifiers.MultiTurnEnv` / Environments Hub.

## Live Benchmark Baseline (20 Counterfactual Episodes)

Evaluated across 20 procedurally generated, alpha-equivalent counterfactual tariff worlds (4 episodes per archetype, zero pretraining HTS recall, zero API errors) via `scripts/run_live_eval.py`:

| Agent / Model | Pass@1 | Mean RL Reward | Notes |
| :--- | :---: | :---: | :--- |
| **Naive Shortcut Baseline** | 0.0% (0/20) | -0.818 | Skips 3-way docs & uses supplier HS |
| **`gemini-3.5-flash-lite`** | **20.0% (4/20)** | **0.234** | **4/4 on abstention; 0/16 on fileable valuation** |
| **Verified Oracle** | 100.0% (20/20) | 1.000 | Deterministic solver + full PCEP proof |

### Per-Archetype Breakdown (`gemini-3.5-flash-lite`)

| Archetype | Pass@1 | Mean RL Reward | Avg Steps | Primary Failure Mode |
| :--- | :---: | :---: | :---: | :--- |
| **`UNDERSPECIFIED_ABSTENTION`** | **4/4 (100.0%)** | **1.000** | 11.2 | None (exact $K_3$ abstention) |
| **`FLOORED_MPF_LOW_VALUE`** | 0/4 (0.0%) | 0.525 | 15.5 | DDP fixed-point & MPF floor math |
| **`FIREWALL_CONTRADICTION`** | 0/4 (0.0%) | 0.270 | 17.5 | Valuation math + missed 3-way fraud flags |
| **`CAPPED_MPF_HIGH_VALUE`** | 0/4 (0.0%) | -0.042 | 20.8 | Multi-line valuation + turn-budget timeouts |
| **`CLEAN_MULTI_LINE_DDP`** | 0/4 (0.0%) | -0.583 | 21.8 | Multi-line DDP math, Ch. 99 stacking & timeouts |

> **Note on Reward Shaping & Abstention:** The reward is dense (partial credit across classification, GRI proof, valuation, and reconciliation), not binary. Unjustified abstention on fileable entries is penalized—`gemini-3.5-flash-lite` only abstained on the 4 genuinely underspecified episodes and attempted `SUBMIT_ENTRY` on the other 16, earning partial credit for counterfactual HTS classification while failing statutory valuation math.

### Top Failure Modes (20-Episode Trace Summary)
1. **19 U.S.C. § 1401a & DDP Fixed-Point Valuation:** 44 line valuation mismatches, 12 entry MPF mismatches, 12 total payable mismatches.
2. **GRI Sibling-Elimination Hallucinations:** 12 fabricated eliminated codes.
3. **Multi-Line Turn-Budget Exhaustion:** 4 timeouts on 2-line DDP/Capped MPF shipments (addressed in v0.3.3 via dynamic line-scaled turn budgets).
4. **3-Way Reconciliation & Ch. 99 Stacking:** 3 missed discrepancy flags, 2 missed Section 301/232 stacks.

## What Changed in v0.3.3

* Added Prime Intellect `verifiers` adapter (`src/lextrade_kernel/verifiers_env.py`) with `load_environment()` under optional `pip install -e ".[verifiers]"`.
* Scaled live-eval turn budget dynamically by invoice line count (`18 + 6 * len(invoice_lines)`).
* Replaced silent JSON parse fallback in tool-calling loops with explicit `INVALID_JSON_ARGUMENTS` error observations.
* Added per-episode and aggregate token usage logging (`prompt_tokens`, `completion_tokens`, `total_tokens`) in `scripts/run_live_eval.py`.
* Added `4.5s` RPM pacer, `65s` 429 / `120s` 503 backoff, per-episode error isolation, and incremental `eval_report.json` flushing.
* Expanded test suite to **57/57 passing tests** (`tests/test_phase1_rigor.py`, `tests/test_phase2_rigor.py`, `tests/test_verifiers_env.py`).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Run the full 57-test verification & regression suite
python -m unittest discover -s tests -v

# Run offline deterministic baselines (no API key required)
python scripts/run_live_eval.py --mode oracle --episodes 20
python scripts/run_live_eval.py --mode naive --episodes 20

# Run live benchmark against Gemini free tier (or any OpenAI-compatible endpoint)
export GEMINI_API_KEY="AIza..."
python scripts/run_live_eval.py --mode live --model gemini-3.5-flash-lite --episodes 20 --out eval_report.json
```

### Prime Intellect `verifiers` Usage

```bash
pip install -e ".[verifiers]"
# Native Prime Intellect verifiers v1 (0.5.x+) Taskset
uv run vf-validate lextrade-kernel --runtime.type subprocess -n 1
uv run vf-run lextrade-kernel -n 2 -r 1
```

## CI & Live Eval Workflows

* **`.github/workflows/ci.yml`:** Runs across `ubuntu-latest`, `macos-latest`, `windows-latest` (Python 3.10–3.13) and `ubuntu-24.04-arm` (Python 3.12) with `PYTHONUTF8=1`.
* **`.github/workflows/live-eval.yml`:** Manual `workflow_dispatch` benchmark runner using `GEMINI_API_KEY` secret and uploading `eval_report.json` traces.
