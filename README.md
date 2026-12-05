# Autonomous Multi-Agent Portfolio Management System

Enterprise-grade multi-agent asset management engine executing continuous, suitability-enforced portfolio optimization across **50 heterogeneous client accounts** over a **2-year (504 trading-day) horizon** with **zero compliance breaches** and **zero unsuitable trades**.

## One-Command Execution

Run the full 50-client × 504-day end-to-end simulation (completes in ~22 seconds):

```bash
make run
```

Or directly via Python / Docker:

```bash
# Local Python (pinned dependencies in requirements.txt)
python -m src.main --clients 50 --days 504 --seed 42 --out-dir outputs

# Adversarial stress mode (flash crashes, liquidity droughts, +28% single-name shock)
python -m src.main --clients 50 --days 504 --seed 42 --adversarial --out-dir outputs/adversarial

# Out-of-sample external market CSV
python -m src.main --clients 50 --days 504 --market-csv path/to/prices.csv --out-dir outputs/oos

# Docker (fully pinned reproducible build)
docker build -t yubi-pms:latest . && docker run --rm -v "$(pwd)/outputs:/app/outputs" yubi-pms:latest
```

## Automated Test Suite

```bash
make test
# or: python -m unittest discover -s tests -p "test_*.py" -v
```

Covers exact `Decimal` ledger conservation, overdraft/short-sale guards, 50-client × 504-day zero-breach invariants, deterministic reproducibility, malicious proposal vetoing, adversarial flash-crash/surge auto-remediation, and out-of-sample CSV generalization.

## Architecture Flow

```text
Market Feed / Simulator (Markov Regimes + Student-t Fat Tails + Adversarial Shocks)
   │
   ▼
[1. MarketIntelAgent] ──► EWMA + Equilibrium Shrinkage μ, Ledoit-Wolf Σ, Regime Multiplier
   │
   ▼
[2. SuitabilityAgent] ──► Eligibility Mask (ESG/Restricted) + CPPI Drawdown Risk Cushion
   │
   ▼
[3. QuantitativeAlphaAgent] ──► Warm-Started PGD + Alternating Polytope Projection + TLH
   │
   ▼
[4. ComplianceGatekeeperAgent] ──► ZERO-TRUST HARD-VETO KERNEL (Rules R1–R7 + Passive Remediation)
   │
   ▼
[5. ExecutionAgent] ──► SELL-First Atomic Cash Settlement, √ADV Impact, Decimal Ledger
   │
   ▼
[Reporting] ──► Rich Terminal Dashboard + outputs/summary_report.json + outputs/dashboard.html
```

## Repository Layout

```text
yubi-challenge-/
├── Dockerfile              # Pinned Python 3.12-slim production container
├── Makefile                # One-command run, test, benchmark, and docker routines
├── pyproject.toml          # Project metadata and pinned dependencies
├── requirements.txt        # Exact == dependency lockfile
├── README.md               # Architecture and execution guide
├── SUBMISSION.md           # Technical engineering report (<= 800 words)
├── src/
│   ├── domain/             # Pydantic models & Decimal-backed ClientLedger
│   ├── market/             # 20-asset universe, stochastic simulator, 50-client generator
│   ├── agents/             # Market, Suitability, Alpha, Compliance Gatekeeper, Execution
│   ├── engine/             # PortfolioOrchestrator & quantitative metrics
│   ├── reporting/          # Rich CLI dashboard, CSV/JSON & HTML report generator
│   └── main.py             # CLI entrypoint
└── tests/                  # Unit, invariant, and adversarial test suites
```
