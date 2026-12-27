# lextrade-kernel (Phase 1)

Dual-use deterministic U.S. customs classification, statutory valuation, and Proof-Carrying Entry Packet (PCEP) verification kernel.

Designed for two roles with one shared formal core:
1. **Phase 1 (RL Environments):** Anti-reward-hacking reward engine with causal tool-access auditing and exact $K_3$ abstention grading.
2. **Phase 2 (AI-Native BPO):** Zero-tolerance pre-commit firewall (`COMMIT_TO_ACE` vs. `ESCALATE_TO_LICENSED_BROKER`) with SHA-256 evidence Merkle roots.

## Architecture

```text
lextrade-kernel/
├── src/lextrade_kernel/
│   ├── k3_ast.py            # Kleene strong 3-valued logic AST & decisive missing-field derivation
│   ├── tariff_dag.py        # Typed HTSUS DAG, residual "Other" blocking, Ch. 99 exclusions & GRI witness verifier
│   ├── valuation_solver.py  # 50-digit Decimal 19 U.S.C. § 1401a + Analytic Regime Partition + DDP secular solver
│   └── reconciler.py        # 3-way document conservation graph & canonical SHA-256 PCEP compiler
├── examples/
│   └── quickstart.py        # End-to-end runnable shipment verification example
└── tests/
    └── test_phase1_rigor.py # 500-AST K3 fuzzer, 1,000-entry valuation fuzzer, SymPy cross-check & red-team exploits
```

## Quick Start

Zero runtime dependencies (Python 3.10+ standard library only). `sympy` is only needed to run the independent symbolic cross-check in `tests/test_phase1_rigor.py`.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Run the full verification & fuzzing suite (8 suites, 1,500+ randomized cases)
python -m unittest discover -s tests -v

# Run the end-to-end PCEP demo
python examples/quickstart.py
```

## Without Installing (`PYTHONPATH`)

```bash
PYTHONPATH=src python3 examples/quickstart.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## All-OS CI Matrix

GitHub Actions (`.github/workflows/ci.yml`) runs the full verification suite and quickstart across:
* **Linux x64:** `ubuntu-latest` (Python 3.10–3.13)
* **Linux ARM64:** `ubuntu-24.04-arm` (Python 3.12)
* **macOS Apple Silicon:** `macos-latest` (Python 3.10–3.13)
* **Windows x64:** `windows-latest` (Python 3.10–3.13, with `PYTHONUTF8=1`)
