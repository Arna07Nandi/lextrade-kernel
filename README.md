# lextrade-kernel (Phase 1 — v0.2.0 Hardened)

Dual-use deterministic U.S. customs classification, statutory valuation, and Proof-Carrying Entry Packet (PCEP) verification kernel.

Designed for two roles with one shared formal core:
1. **Phase 1 (RL Environments):** Anti-reward-hacking reward engine with strict causal tool-access auditing, DAG-sound GRI witness checking, and exact $K_3$ abstention grading.
2. **Phase 2 (AI-Native BPO):** Zero-tolerance pre-commit firewall (`COMMIT_TO_ACE` vs. `ESCALATE_TO_LICENSED_BROKER`) with full-payload type-tagged SHA-256 evidence Merkle roots.

## What Changed in v0.2.0

All 40 confirmed bugs from the Phase 1 adversarial audit are patched and locked with permanent regression tests in `tests/test_phase1_rigor.py`:
* **P0 Exploit & Firewall Fixes:** Closed `GRI_5A` DAG-teleportation (`DAG-01`), causal evidence bypass (`REC-01`), Merkle tampering blindspots (`REC-03`), weight-discrepancy firewall approvals (`REC-04`), `NO_MATCH`/`AMBIGUOUS_CONFLICT` crash (`REC-02`), and `DIRECTS_TO` self-rejection (`DAG-02`).
* **P1 Statutory & Legal Logic Fixes:** Lazy branch-scoped `UNKNOWN` exclusion checks, order-independent Ch. 99 exclusions, FTA missing-origin abstention, residual predicate verification, subheading `DIRECTS_TO` conflict detection, undeclared packing-list cargo detection, origin split-brain guards, and `$/kg` specific-duty reconciliation.
* **P2 Valuation & $K_3$ Safety Fixes:** Scoped `decimal.localcontext()` (zero global mutation), strict non-negative finite Decimal validation, bool/int type isolation, unhashable/`NaN`/string-safe AST evaluation, and zero penny drift on multi-line entered value totals.
* **P3 Reward & Crypto Hygiene Fixes:** Normalized proof density, extra/duplicate line penalties, empty-set F1 anti-inflation gates, tamper-proof `FrozenDict` on signed PCEPs, type-tagged `canonical_sha256`, and causal COO/U.S.-freight gates.

## Quick Start

Zero runtime dependencies (Python 3.10+ standard library only). `sympy` is used only in `tests/test_phase1_rigor.py` as an independent symbolic cross-check.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Run the full verification, fuzzing & 40-bug regression suite
python -m unittest discover -s tests -v

# Run the end-to-end PCEP demo
python examples/quickstart.py
```

## All-OS CI Matrix

GitHub Actions (`.github/workflows/ci.yml`) runs across `ubuntu-latest`, `macos-latest`, `windows-latest` (Python 3.10–3.13) and `ubuntu-24.04-arm` (Python 3.12) with `PYTHONUTF8=1`.
