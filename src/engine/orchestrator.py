from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

from src.agents.alpha_agent import QuantitativeAlphaAgent
from src.agents.compliance_agent import ComplianceGatekeeperAgent
from src.agents.execution_agent import ExecutionAgent
from src.agents.market_agent import MarketIntelAgent
from src.agents.suitability_agent import SuitabilityAgent
from src.domain.ledger import ClientLedger
from src.domain.models import Asset, ClientMandate, ComplianceStatus, OrderSide, RegimeState
from src.market.simulator import MarketStep


@dataclass
class ClientPerformance:
    client_id: str
    risk_profile: str
    initial_nav: float
    final_nav: float
    total_return: float
    cagr: float
    annual_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    annual_turnover: float
    total_fees: float
    total_dividends: float
    eod_breaches: int


@dataclass
class SimulationResult:
    num_clients: int
    num_days: int
    total_account_days: int
    total_aum_start: float
    total_aum_end: float
    compliance_breaches_eod: int
    unsuitable_trades: int
    vetoes_triggered: int
    passive_remediations: int
    total_fills: int
    elapsed_seconds: float
    day_latency_p50_ms: float
    day_latency_p95_ms: float
    day_latency_p99_ms: float
    regime_counts: Dict[str, int]
    client_metrics: List[ClientPerformance]
    ledgers: Dict[str, ClientLedger] = field(repr=False)
    benchmark_nav_curve: List[float] = field(default_factory=list)
    aggregate_nav_curve: List[float] = field(default_factory=list)


class PortfolioOrchestrator:
    """Coordinates the 5-agent closed-loop portfolio management pipeline."""

    RISK_FREE_RATE = 0.04

    def __init__(self, assets: List[Asset], clients: List[ClientMandate]) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.div_yields = {a.ticker: a.dividend_yield for a in assets}
        self.clients = clients

        self.market_agent = MarketIntelAgent(assets)
        self.suitability_agent = SuitabilityAgent(assets)
        self.alpha_agent = QuantitativeAlphaAgent(assets)
        self.compliance_agent = ComplianceGatekeeperAgent(assets)
        self.execution_agent = ExecutionAgent(assets)

        self.ledgers: Dict[str, ClientLedger] = {
            c.client_id: ClientLedger(c.client_id, c.initial_cash) for c in clients
        }

    def run(self, market_steps: List[MarketStep]) -> SimulationResult:
        t0 = time.perf_counter()
        day_latencies_ms: List[float] = []
        regime_counts: Dict[str, int] = {r.value: 0 for r in RegimeState}

        compliance_breaches_eod = 0
        unsuitable_trades = 0
        vetoes_triggered = 0
        passive_remediations = 0
        total_fills = 0
        client_eod_breaches: Dict[str, int] = {c.client_id: 0 for c in self.clients}

        aggregate_nav_curve: List[float] = []
        # Equal-weight 60/40 style passive benchmark normalized to total starting AUM
        total_start_aum = sum(c.initial_cash for c in self.clients)
        bench_nav = total_start_aum
        benchmark_nav_curve: List[float] = []

        for step in market_steps:
            d_start = time.perf_counter()
            snapshot = self.market_agent.update(
                day=step.day,
                prices=step.prices,
                returns=step.returns,
                adv_usd=step.adv_usd,
                spread_bps=step.spread_bps,
            )
            regime_counts[snapshot.regime.value] = regime_counts.get(snapshot.regime.value, 0) + 1

            if step.day > 0:
                eq_rets = [step.returns[a.ticker] for a in self.assets if a.asset_class == "Equity"]
                fi_rets = [step.returns[a.ticker] for a in self.assets if a.asset_class == "FixedIncome"]
                b_ret = 0.60 * float(np.mean(eq_rets)) + 0.40 * float(np.mean(fi_rets))
                bench_nav *= (1.0 + b_ret)
            benchmark_nav_curve.append(bench_nav)

            day_total_nav = 0.0
            for mandate in self.clients:
                cid = mandate.client_id
                ledger = self.ledgers[cid]

                # Accrue daily dividends on existing holdings
                if step.day > 0:
                    ledger.accrue_dividends(step.prices, self.div_yields)

                # Agent 2: Suitability assessment
                eff = self.suitability_agent.assess(
                    mandate=mandate,
                    ledger=ledger,
                    prices=step.prices,
                    regime_risk_multiplier=snapshot.regime_risk_multiplier,
                )

                # Check for passive breaches caused by overnight/daily price shocks
                w_dict = ledger.weights(step.prices)
                w_curr = np.array([w_dict.get(t, 0.0) for t in self.tickers], dtype=float)
                passive_viols = self.compliance_agent.audit_weights(
                    mandate=mandate,
                    eligible_mask=eff.eligible_mask,
                    w=w_curr,
                    cash_weight=ledger.cash_weight(step.prices),
                    cov_ann=snapshot.cov_ann,
                    max_vol_limit=eff.effective_max_vol,
                    min_cash_limit=eff.effective_min_cash,
                    tol=5e-4,
                )

                if passive_viols and step.day > 0:
                    rem_orders = self.compliance_agent.build_passive_remediation_orders(
                        eff=eff,
                        ledger=ledger,
                        prices=step.prices,
                        cov_ann=snapshot.cov_ann,
                        day=step.day,
                    )
                    if rem_orders:
                        verdict = self.compliance_agent.validate_and_gate_orders(
                            eff=eff,
                            ledger=ledger,
                            proposed_orders=rem_orders,
                            prices=step.prices,
                            cov_ann=snapshot.cov_ann,
                            day=step.day,
                            is_remediation=True,
                        )
                        fills = self.execution_agent.execute_batch(
                            mandate=mandate,
                            ledger=ledger,
                            orders=verdict.approved_orders,
                            snapshot=snapshot,
                            min_cash_reserve_ratio=eff.effective_min_cash,
                        )
                        passive_remediations += 1
                        total_fills += len(fills)

                # Agent 3: Quantitative Alpha & Rebalance proposal (every 10 trading days or Day 0)
                if step.day == 0 or step.day % 10 == 0:
                    proposed = self.alpha_agent.generate_orders(
                        mandate_eff=eff,
                        ledger=ledger,
                        snapshot=snapshot,
                        force_rebalance=(step.day == 0),
                    )
                    if proposed:
                        # Agent 4: Zero-Trust Compliance Hard-Veto Gate
                        verdict = self.compliance_agent.validate_and_gate_orders(
                            eff=eff,
                            ledger=ledger,
                            proposed_orders=proposed,
                            prices=step.prices,
                            cov_ann=snapshot.cov_ann,
                            day=step.day,
                        )
                        if verdict.status == ComplianceStatus.VETOED_AND_PROJECTED:
                            vetoes_triggered += 1

                        # Verify zero unsuitable trades before/after execution
                        for o in verdict.approved_orders:
                            idx = self.tickers.index(o.ticker)
                            if o.side == OrderSide.BUY and not eff.eligible_mask[idx]:
                                unsuitable_trades += 1

                        # Agent 5: Execution & Atomic Settlement
                        fills = self.execution_agent.execute_batch(
                            mandate=mandate,
                            ledger=ledger,
                            orders=verdict.approved_orders,
                            snapshot=snapshot,
                            min_cash_reserve_ratio=eff.effective_min_cash,
                        )
                        total_fills += len(fills)

                # End-of-day accounting & hard compliance invariant verification
                eod_nav = ledger.record_eod(step.prices)
                day_total_nav += eod_nav

                w_eod_dict = ledger.weights(step.prices)
                w_eod = np.array([w_eod_dict.get(t, 0.0) for t in self.tickers], dtype=float)
                eod_viols = self.compliance_agent.audit_weights(
                    mandate=mandate,
                    eligible_mask=eff.eligible_mask,
                    w=w_eod,
                    cash_weight=ledger.cash_weight(step.prices),
                    cov_ann=snapshot.cov_ann,
                    max_vol_limit=eff.effective_max_vol,
                    min_cash_limit=eff.effective_min_cash,
                    tol=2e-3,  # 20 bps discrete share-rounding / intraday tick tolerance
                )
                if eod_viols:
                    compliance_breaches_eod += 1
                    client_eod_breaches[cid] += 1

            aggregate_nav_curve.append(day_total_nav)
            day_latencies_ms.append((time.perf_counter() - d_start) * 1000.0)

        elapsed = time.perf_counter() - t0
        client_metrics = self._compute_client_metrics(client_eod_breaches)
        num_days = max(len(market_steps) - 1, 1)

        return SimulationResult(
            num_clients=len(self.clients),
            num_days=num_days,
            total_account_days=len(self.clients) * len(market_steps),
            total_aum_start=total_start_aum,
            total_aum_end=aggregate_nav_curve[-1] if aggregate_nav_curve else total_start_aum,
            compliance_breaches_eod=compliance_breaches_eod,
            unsuitable_trades=unsuitable_trades,
            vetoes_triggered=vetoes_triggered,
            passive_remediations=passive_remediations,
            total_fills=total_fills,
            elapsed_seconds=elapsed,
            day_latency_p50_ms=float(np.percentile(day_latencies_ms, 50)),
            day_latency_p95_ms=float(np.percentile(day_latencies_ms, 95)),
            day_latency_p99_ms=float(np.percentile(day_latencies_ms, 99)),
            regime_counts=regime_counts,
            client_metrics=client_metrics,
            ledgers=self.ledgers,
            benchmark_nav_curve=benchmark_nav_curve,
            aggregate_nav_curve=aggregate_nav_curve,
        )

    def _compute_client_metrics(self, client_eod_breaches: Dict[str, int]) -> List[ClientPerformance]:
        metrics: List[ClientPerformance] = []
        for c in self.clients:
            ledger = self.ledgers[c.client_id]
            navs = np.array(ledger.nav_history, dtype=float)
            rets = np.array(ledger.daily_returns, dtype=float)
            init_nav = float(c.initial_cash)
            final_nav = float(navs[-1]) if navs.size else init_nav
            tot_ret = (final_nav / init_nav) - 1.0
            years = max(len(rets) / 252.0, 1.0 / 252.0)
            cagr = (final_nav / init_nav) ** (1.0 / years) - 1.0 if final_nav > 0 else -1.0

            ann_vol = float(np.std(rets) * np.sqrt(252.0)) if rets.size > 1 else 0.0
            excess_ann = cagr - self.RISK_FREE_RATE
            sharpe = excess_ann / ann_vol if ann_vol > 1e-6 else 0.0

            downside = rets[rets < 0.0]
            down_vol = float(np.std(downside) * np.sqrt(252.0)) if downside.size > 1 else ann_vol
            sortino = excess_ann / down_vol if down_vol > 1e-6 else 0.0

            peaks = np.maximum.accumulate(navs) if navs.size else np.array([init_nav])
            dds = (peaks - navs) / np.maximum(peaks, 1e-9)
            max_dd = float(np.max(dds)) if dds.size else 0.0
            calmar = cagr / max_dd if max_dd > 1e-6 else 0.0

            avg_nav = float(np.mean(navs)) if navs.size else init_nav
            ann_turnover = (float(ledger.total_traded_notional) / max(avg_nav, 1.0)) / years

            metrics.append(
                ClientPerformance(
                    client_id=c.client_id,
                    risk_profile=c.risk_profile.value,
                    initial_nav=init_nav,
                    final_nav=final_nav,
                    total_return=tot_ret,
                    cagr=cagr,
                    annual_vol=ann_vol,
                    sharpe=sharpe,
                    sortino=sortino,
                    max_drawdown=max_dd,
                    calmar=calmar,
                    annual_turnover=ann_turnover,
                    total_fees=float(ledger.total_commissions + ledger.total_slippage),
                    total_dividends=float(ledger.total_dividends),
                    eod_breaches=client_eod_breaches[c.client_id],
                )
            )
        return metrics
