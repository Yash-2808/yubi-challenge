**Submission Header:** Problem 5 — Autonomous Portfolio Management System  
**Candidate Name:** [Full Name]  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** https://github.com/Yash-2808/Autonomous-Portfolio-Management-System.git  
**Target Commit Hash:** [Exact 7-to-40 character SHA]

---

## 1. Problem Definition
Institutional wealth managers must continuously rebalance heterogeneous client accounts across shifting market regimes while strictly respecting client suitability, ESG exclusions, concentration caps, liquidity floors, and tax rules. Our goal is an autonomous multi-agent system managing **50 distinct accounts** over a **2-year (504 trading-day) horizon** with **zero compliance breaches** and **zero unsuitable trades**.

## 2. Solution Approach & Use Case
Clients span seven profiles (`CONSERVATIVE`, `BALANCED`, `GROWTH`, `AGGRESSIVE`, `ESG_ENDOWMENT`, `TAX_HNW`, `CORPORATE_TREASURY`) with AUM from \$250K to \$25M.
- **User Flow:**
  1. Execute `make run` (or `python -m src.main`) to initialize 50 mandates and stream 504 daily market states (or external CSV prices).
  2. Five specialized agents run daily to classify regimes, adjust risk budgets, propose optimal rebalances, enforce compliance vetoes, and settle fills.
  3. Outputs include a Rich CLI audit table, `dashboard.html`, `summary_report.json`, and `client_metrics.csv`.
- **Key Decision Trade-Off:** We decouple alpha optimization from a zero-trust, deterministic `ComplianceGatekeeperAgent` holding absolute veto power. Soft penalties alone can drift past limits during market shocks; a hard-veto polytope gate guarantees zero breaches.

## 3. User Interface Design
Alongside the CLI audit table, `outputs/dashboard.html` provides a light-mode SPA dashboard with a left navigation rail (`Accounts`, `Dashboard`, `Mandates`, `Audit`, `Settings`), KPI strip, coral-pink AUM spline vs. 60/40 benchmark with hover crosshair, `AUM Share` and `Market Regime` doughnut charts, Cohort Volatility vs. Max Drawdown bars, and a searchable 50-client explorer with click-to-inspect NAV curves.

## 4. System Architecture & Technical Approach
```mermaid
flowchart LR
  M["MarketIntelAgent\n(EWMA + Ledoit-Wolf + Regime)"] --> S["SuitabilityAgent\n(ESG Mask + CPPI Cushion)"]
  S --> A["QuantitativeAlphaAgent\n(Warm PGD + TLH)"]
  A --> C["ComplianceGatekeeperAgent\n(Zero-Trust Hard-Veto R1–R7)"]
  C --> E["ExecutionAgent\n(SELL-First + √ADV + Decimal Ledger)"]
```

- **MarketIntelAgent:** Blends 80% equilibrium prior with 20% EWMA returns ($\mu_t$), computes Ledoit-Wolf shrinkage covariance ($\Sigma_t$, eigenvalue floor $10^{-5}$), and classifies regimes (`BULL`, `NEUTRAL`, `STRESS`, `CRISIS`).
- **SuitabilityAgent:** Enforces ESG/restricted masks and CPPI-style drawdown cushioning when $>55\%$ of drawdown budget is used.
- **QuantitativeAlphaAgent:** Maximizes $w^\top \mu_t - \frac{\lambda_i}{2} w^\top \Sigma_t w - 0.045\|w - w_{\text{curr}}\|_1$ via warm-started Projected Gradient Descent (PGD) with alternating projection onto single-name, sector, cash-floor, and ex-ante volatility ($\sqrt{w^\top \Sigma_t w} \le \sigma_{\max}$) bounds, plus drift-band gating and 30-day wash-sale Tax-Loss Harvesting.
- **ComplianceGatekeeperAgent & ExecutionAgent:** Enforce Rules `R1`–`R7` (vetoing/clipping violations and emitting `PASSIVE_REMEDIATION` sells) and settle `SELL`-first fills with 10% ADV caps and `Decimal` precision.

## 5. Invariants, Concurrency & Edge Conditions
- **Non-Negotiable Invariants:** `cash >= 0`, `shares >= 0`, exact NAV conservation ($\text{NAV} = \text{cash} + \sum q_j p_j$ to \$0.01), zero restricted/ESG exposure, zero 30-day wash-sale buys, and zero post-trade rule violations.
- **Adversarial & Edge Suite (`tests/`):** Verifies ledger overdraft/short-sale guards, malicious order-batch vetoing, out-of-sample CSV generalization, and an adversarial mode injecting $-7.5\%$ flash crashes, 60% ADV liquidity droughts, and a $+28\%$ single-name surge.

## 6. Empirical Benchmarks & Performance Metrics
![Empirical Benchmarks & Regime Mix](docs/system_overview.png)

Evaluated on Python 3.14 (`seed=42`, 50 accounts × 504 days = 25,250 account-days, \$708.79M starting AUM, 4% risk-free rate):
- **Compliance:** `0 / 25,250` EOD breaches, `0` unsuitable trades, `244` pre-trade vetoes/projections, `522` passive shock auto-remediations, `10,970` fills.
- **Returns:** Aggregate return `-3.27%` vs. `-15.77%` 60/40 benchmark (**+12.50% outperformance**); Conservative (`+0.25%` CAGR) and Corporate Treasury (`+0.86%` CAGR) remained positive.
- **Latency:** `22.87s` total; `p50 = 18.12ms`, `p99 = 311.85ms` per 50-account market day.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Warm-started NumPy PGD + alternating projection replaced SciPy SLSQP, cutting runtime from ~60s to ~23s while guaranteeing feasibility. `Decimal` accounting trades minor overhead for zero floating-point drift.
- **10× Scale Bottleneck:** At 500+ clients, sequential client loops in `PortfolioOrchestrator` become CPU-bound; remediated by sharding clients across worker processes sharing read-only `MarketSnapshot` matrices.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity (Gemini 4 Hydrogen) for scaffolding, optimization, UI, and test generation.
- **Flawed Logic & Fix:** The initial prototype rebalanced every 5 days with a 1.5% L1 penalty and called `np.linalg.eigvalsh(cov)` per client, causing 233%–587% turnover and 59.88s runtime. Diagnosed noise-chasing and redundant eigendecompositions; fixed via 80% equilibrium shrinkage, 4.5% L1 penalty, 10-day cadence, and trace-bounded step sizes—cutting runtime to 22.87s and turnover by >55%.
