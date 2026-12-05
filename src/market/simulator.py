from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.domain.models import Asset, RegimeState
from src.market.universe import build_base_correlation


@dataclass
class MarketStep:
    day: int
    prices: Dict[str, float]
    returns: Dict[str, float]
    adv_usd: Dict[str, float]
    spread_bps: Dict[str, float]
    true_regime: RegimeState


class MarketSimulator:
    """
    Dynamic Multi-Regime Stochastic Market Simulator.

    Features:
    - Markov-switching regimes (BULL, NEUTRAL, STRESS, CRISIS)
    - Fat-tailed Student-t innovations with dynamic correlation spikes in STRESS/CRISIS
    - Adversarial shock mode: flash crashes, liquidity droughts, and sector-wide dislocations
    - Optional external CSV price series ingestion for out-of-sample evaluation
    """

    TRANSITION_MATRIX = {
        RegimeState.BULL: [0.965, 0.025, 0.008, 0.002],
        RegimeState.NEUTRAL: [0.025, 0.945, 0.025, 0.005],
        RegimeState.STRESS: [0.010, 0.045, 0.915, 0.030],
        RegimeState.CRISIS: [0.005, 0.020, 0.075, 0.900],
    }
    REGIMES = [RegimeState.BULL, RegimeState.NEUTRAL, RegimeState.STRESS, RegimeState.CRISIS]

    def __init__(
        self,
        assets: List[Asset],
        days: int = 504,
        seed: int = 42,
        adversarial: bool = False,
        external_prices_df: Optional[pd.DataFrame] = None,
    ) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.days = days
        self.rng = np.random.default_rng(seed)
        self.adversarial = adversarial
        self.external_prices_df = external_prices_df

        self._base_corr = np.array(build_base_correlation(assets), dtype=float)
        # Ensure base correlation is strictly PD
        eigvals, eigvecs = np.linalg.eigh(self._base_corr)
        eigvals = np.maximum(eigvals, 1e-4)
        self._base_corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(self._base_corr))
        self._base_corr = self._base_corr / np.outer(d, d)

    def generate(self) -> List[MarketStep]:
        if self.external_prices_df is not None:
            return self._from_dataframe(self.external_prices_df)

        n = len(self.assets)
        base_mu = np.array([a.annual_return / 252.0 for a in self.assets], dtype=float)
        base_sig = np.array([a.annual_vol / np.sqrt(252.0) for a in self.assets], dtype=float)
        is_equity = np.array([a.asset_class in ("Equity", "RealEstate") for a in self.assets], dtype=bool)
        base_adv = np.array([a.avg_daily_volume_usd for a in self.assets], dtype=float)

        prices = np.array([a.initial_price for a in self.assets], dtype=float)
        regime = RegimeState.NEUTRAL
        steps: List[MarketStep] = []

        # Day 0 initial state
        steps.append(
            MarketStep(
                day=0,
                prices={t: float(p) for t, p in zip(self.tickers, prices)},
                returns={t: 0.0 for t in self.tickers},
                adv_usd={t: float(v) for t, v in zip(self.tickers, base_adv)},
                spread_bps={t: 3.0 if a.asset_class == "FixedIncome" else 5.0 for t, a in zip(self.tickers, self.assets)},
                true_regime=regime,
            )
        )

        # Adversarial shock windows if enabled
        flash_crash_days = {140, 320} if self.adversarial else set()
        liquidity_drought_range = range(210, 235) if self.adversarial else range(0)

        for day in range(1, self.days + 1):
            probs = self.TRANSITION_MATRIX[regime]
            regime = self.REGIMES[int(self.rng.choice(4, p=probs))]

            if self.adversarial and day in range(138, 152):
                regime = RegimeState.CRISIS
            elif self.adversarial and day in range(318, 330):
                regime = RegimeState.STRESS

            if regime == RegimeState.BULL:
                mu_mult, vol_mult, df_t, corr_spike, liq_mult, spread_mult = 1.35, 0.80, 7.0, 0.0, 1.15, 0.85
            elif regime == RegimeState.NEUTRAL:
                mu_mult, vol_mult, df_t, corr_spike, liq_mult, spread_mult = 1.00, 1.00, 6.0, 0.0, 1.00, 1.00
            elif regime == RegimeState.STRESS:
                mu_mult, vol_mult, df_t, corr_spike, liq_mult, spread_mult = -0.60, 1.65, 4.5, 0.30, 0.70, 2.00
            else:  # CRISIS
                mu_mult, vol_mult, df_t, corr_spike, liq_mult, spread_mult = -2.20, 2.50, 3.5, 0.55, 0.45, 3.50

            # Dynamic correlation spike among risky assets during stress/crisis
            corr = self._base_corr.copy()
            if corr_spike > 0.0:
                ones = np.ones((n, n))
                corr = (1.0 - corr_spike) * corr + corr_spike * ones
                np.fill_diagonal(corr, 1.0)
                eigvals, eigvecs = np.linalg.eigh(corr)
                eigvals = np.maximum(eigvals, 1e-4)
                corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
                d = np.sqrt(np.diag(corr))
                corr = corr / np.outer(d, d)

            chol = np.linalg.cholesky(corr)
            z = self.rng.standard_normal(n)
            chi2 = self.rng.chisquare(df_t)
            # Scale Student-t so variance matches 1.0
            t_scale = np.sqrt((df_t - 2.0) / df_t) * np.sqrt(df_t / chi2)
            eps = (chol @ z) * t_scale

            daily_mu = np.where(is_equity, base_mu * mu_mult, base_mu * (1.0 if mu_mult > 0 else 0.6))
            daily_sig = base_sig * vol_mult
            rets = daily_mu + daily_sig * eps

            # Adversarial flash crash & sector dislocation
            if day in flash_crash_days:
                rets = np.where(is_equity, rets - 0.075, rets + 0.012)
            if self.adversarial and day == 280:
                # Single-name + Tech surge shock (tests passive concentration breach remediation)
                for idx, a in enumerate(self.assets):
                    if a.ticker == "NVDA":
                        rets[idx] += 0.28
                    elif a.sector == "Technology":
                        rets[idx] += 0.09

            rets = np.clip(rets, -0.45, 0.45)
            prices = np.maximum(prices * (1.0 + rets), 0.50)

            adv_factor = liq_mult * (0.40 if day in liquidity_drought_range else 1.0)
            sp_factor = spread_mult * (2.50 if day in liquidity_drought_range else 1.0)

            adv_today = base_adv * adv_factor * self.rng.uniform(0.85, 1.15, size=n)
            spread_today = {
                t: float((3.0 if a.asset_class == "FixedIncome" else 5.0) * sp_factor)
                for t, a in zip(self.tickers, self.assets)
            }

            steps.append(
                MarketStep(
                    day=day,
                    prices={t: float(round(p, 4)) for t, p in zip(self.tickers, prices)},
                    returns={t: float(r) for t, r in zip(self.tickers, rets)},
                    adv_usd={t: float(v) for t, v in zip(self.tickers, adv_today)},
                    spread_bps=spread_today,
                    true_regime=regime,
                )
            )
        return steps

    def _from_dataframe(self, df: pd.DataFrame) -> List[MarketStep]:
        missing = [t for t in self.tickers if t not in df.columns]
        if missing:
            raise ValueError(f"External market CSV missing tickers: {missing}")
        steps: List[MarketStep] = []
        prev_px: Optional[Dict[str, float]] = None
        for idx, (_, row) in enumerate(df.iterrows()):
            if idx > self.days:
                break
            px = {t: float(row[t]) for t in self.tickers}
            if prev_px is None:
                rets = {t: 0.0 for t in self.tickers}
            else:
                rets = {t: (px[t] / prev_px[t] - 1.0) for t in self.tickers}
            steps.append(
                MarketStep(
                    day=idx,
                    prices=px,
                    returns=rets,
                    adv_usd={a.ticker: a.avg_daily_volume_usd for a in self.assets},
                    spread_bps={a.ticker: 5.0 for a in self.assets},
                    true_regime=RegimeState.NEUTRAL,
                )
            )
            prev_px = px
        return steps
