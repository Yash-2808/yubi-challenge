# Autonomous Multi-Agent Portfolio Management System

> **50 Heterogeneous Client Accounts • 2-Year (504-Day) Horizon • 0 / 25,250 Compliance Breaches • 0 Unsuitable Trades**

Enterprise-grade multi-agent asset management engine executing continuous, suitability-enforced portfolio optimization across seven client risk profiles (`CONSERVATIVE`, `BALANCED`, `GROWTH`, `AGGRESSIVE`, `ESG_ENDOWMENT`, `TAX_HNW`, `CORPORATE_TREASURY`) with exact `Decimal`-backed accounting and a zero-trust compliance veto kernel.

---

## Multi-Agent Architecture

![Multi-Agent Architecture](docs/architecture_diagram.png)

1. **`MarketIntelAgent`** (`src/agents/market_agent.py`): Computes shrunk EWMA expected returns (80% equilibrium prior + 20% sample), Ledoit-Wolf shrinkage covariance matrices, and online regime classification (`BULL`, `NEUTRAL`, `STRESS`, `CRISIS`).
2. **`SuitabilityAgent`** (`src/agents/suitability_agent.py`): Enforces per-client ESG exclusions and restricted-ticker masks, plus CPPI-style dynamic drawdown cushioning.
3. **`QuantitativeAlphaAgent`** (`src/agents/alpha_agent.py`): Solves transaction-cost-penalized Mean-Variance optimization via warm-started Projected Gradient Descent (PGD) with alternating polytope projection, drift-band gating, and 30-day wash-sale-aware Tax-Loss Harvesting.
4. **`ComplianceGatekeeperAgent`** (`src/agents/compliance_agent.py`): Zero-trust hard-veto kernel enforcing Rules `R1`–`R7` (ESG/restricted exclusions, single-name & sector caps, cash floor, ex-ante volatility ceiling, wash-sale/turnover limits, zero shorts/overdrafts) plus passive shock auto-remediation.
5. **`ExecutionAgent`** (`src/agents/execution_agent.py`): Executes `SELL`-first batches with 10% ADV participation caps, square-root market impact, half-spread, and atomic cash settlement into `ClientLedger`.

### Daily Execution Flow
1. **Market Ingestion:** Stream daily prices, returns, ADV, and spreads (`MarketSimulator` or external `--market-csv`).
2. **Regime & Covariance Update:** `MarketIntelAgent` updates rolling EWMA/prior $\mu_t$, Ledoit-Wolf $\Sigma_t$, and regime risk multiplier.
3. **Suitability & Cushion Check:** `SuitabilityAgent` computes each client's eligible universe and CPPI drawdown risk budget.
4. **Passive Breach Remediation:** `ComplianceGatekeeperAgent` audits opening holdings; any market-shock breach triggers immediate `PASSIVE_REMEDIATION` sells.
5. **Rebalance & Hard-Veto Gate:** On rebalance days, `QuantitativeAlphaAgent` proposes drift-gated orders; `ComplianceGatekeeperAgent` vetoes/clips any rule `R1`–`R7` violation.
6. **Atomic Settlement & EOD Audit:** `ExecutionAgent` settles `SELL`-first fills into the `Decimal` `ClientLedger`, followed by strict EOD invariant verification.

---

## One-Command Execution

Run the full 50-client × 504-day end-to-end simulation (completes in **~23 seconds**, well within the 3-minute budget):

```bash
make run
```

Additional execution modes:

```bash
# Direct Python CLI (pinned dependencies in requirements.txt)
python -m src.main --clients 50 --days 504 --seed 42 --out-dir outputs

# Adversarial stress workload (flash crashes, 60% ADV liquidity droughts, +28% single-name shock)
python -m src.main --clients 50 --days 504 --seed 42 --adversarial --out-dir outputs/adversarial

# Out-of-sample external market CSV evaluation
python -m src.main --clients 50 --days 504 --market-csv path/to/prices.csv --out-dir outputs/oos

# Reproducible Docker container
docker build -t yubi-pms:latest . && docker run --rm -v "$(pwd)/outputs:/app/outputs" yubi-pms:latest
```

---

## Empirical Benchmarks & Reporting UI

![Empirical Benchmarks & Regime Mix](docs/system_overview.png)

| Metric (50 Clients × 504 Days, Seed 42) | Observed Result |
| :--- | :--- |
| **EOD Compliance Breaches** | **0 / 25,250** account-days |
| **Unsuitable Trades Executed** | **0** (`244` pre-trade vetoes, `522` passive shock remediations) |
| **Aggregate Portfolio Return** | **-3.27%** vs. **-15.77%** 60/40 Benchmark (**+12.50% alpha**) |
| **Execution Runtime & Latency** | **22.87s** total (`p50 = 18.12ms`, `p99 = 311.85ms` per day) |
| **Generated Artifacts** | `outputs/dashboard.html`, `outputs/summary_report.json`, `outputs/client_metrics.csv` |

---

## Automated Invariant & Adversarial Tests

```bash
make test
# or: python -m unittest discover -s tests -p "test_*.py" -v
```

| Test Suite | Coverage |
| :--- | :--- |
| `tests/test_invariants.py` | `Decimal` NAV conservation, overdraft & short-sale `InvariantViolationError` guards, 50×504 zero-breach invariant, deterministic seed parity |
| `tests/test_adversarial_edge_cases.py` | Malicious order-batch vetoing (ESG, restricted, wash-sale, concentration, short-sale), adversarial flash-crash/surge auto-remediation, external CSV out-of-sample generalization |

---

## Repository Structure

```text
yubi-challenge-/
├── README.md                    # Architecture flow, visuals, and one-command execution
├── SUBMISSION.md                # 8-section technical engineering write-up (710 words)
├── Dockerfile                   # Pinned Python 3.12-slim production container
├── pyproject.toml               # Project metadata and pinned dependencies
├── requirements.txt             # Exact == dependency lockfile
├── Makefile                     # One-command run, test, benchmark, and docker routines
├── docs/                        # Architecture & empirical benchmark figures
├── src/                         # Modular multi-agent codebase (agents, domain, engine, market, reporting)
└── tests/                       # Automated unit, invariant, and adversarial test suites
```
