# Autonomous Multi-Agent Portfolio Management System

Continuous, suitability-enforced asset management across **50 heterogeneous client accounts** over a **2-year (504-day) horizon** with **zero compliance breaches** and **zero unsuitable trades**.

---

## Architectural Execution Flow

![Multi-Agent Architecture](docs/architecture_diagram.png)

Each trading day executes a closed-loop 5-agent pipeline (`src/engine/orchestrator.py`):
1. **`MarketIntelAgent`** — Streams market prices/spreads, computes shrunk EWMA returns & Ledoit-Wolf covariance, and classifies regimes (`BULL`, `NEUTRAL`, `STRESS`, `CRISIS`).
2. **`SuitabilityAgent`** — Applies client ESG/restricted masks and CPPI-style drawdown risk cushioning.
3. **`QuantitativeAlphaAgent`** — Optimizes drift-gated target weights via warm-started Projected Gradient Descent with polytope projection and 30-day wash-sale Tax-Loss Harvesting.
4. **`ComplianceGatekeeperAgent`** — Zero-trust hard-veto kernel enforcing Rules `R1`–`R7` (concentration, sector, cash floor, volatility ceiling, wash-sale, no shorts/overdrafts) and passive shock auto-remediation.
5. **`ExecutionAgent`** — Settles `SELL`-first fills with 10% ADV caps and square-root market impact into a `Decimal`-exact `ClientLedger`, then exports `dashboard.html`, `summary_report.json`, and `client_metrics.csv`.

---

## Run Commands

```bash
# 1. One-command end-to-end simulation (50 clients x 504 days, ~23s)
make run

# 2. Automated unit, invariant & adversarial test suite
make test

# 3. Direct CLI options (standard, adversarial stress, out-of-sample CSV)
python -m src.main --clients 50 --days 504 --seed 42 --out-dir outputs
python -m src.main --clients 50 --days 504 --seed 42 --adversarial --out-dir outputs/adversarial
python -m src.main --clients 50 --days 504 --market-csv path/to/prices.csv --out-dir outputs/oos

# 4. Pinned Docker container
docker build -t yubi-pms:latest . && docker run --rm -v "$(pwd)/outputs:/app/outputs" yubi-pms:latest
```

---

## Empirical Benchmarks

![Empirical Benchmarks & Regime Mix](docs/system_overview.png)

| Metric (50 Clients × 504 Days, Seed 42) | Result |
| :--- | :--- |
| **EOD Compliance Breaches / Unsuitable Trades** | **0 / 25,250** account-days / **0** unsuitable trades |
| **Aggregate Return vs. 60/40 Benchmark** | **-3.27%** vs. **-15.77%** (**+12.50% outperformance**) |
| **Gatekeeper Interventions & Fills** | **244** pre-trade vetoes, **522** shock cures, **10,970** fills |
| **Total Runtime & Day Latency** | **22.87s** (`p50 = 18.12ms`, `p99 = 311.85ms` per day) |

---

## Repository Structure

```text
yubi-challenge-/
├── README.md          # Architectural execution flow & run commands
├── SUBMISSION.md      # Technical engineering write-up (<= 800 words)
├── Dockerfile         # Pinned Python 3.12-slim container
├── pyproject.toml     # Pinned project metadata & dependencies
├── requirements.txt   # Exact == dependency lockfile
├── Makefile           # make run, make test, make benchmark, make docker-run
├── docs/              # Architecture & benchmark figures
├── src/               # Multi-agent codebase (agents, domain, engine, market, reporting)
└── tests/             # Unit, invariant & adversarial test suites
```
