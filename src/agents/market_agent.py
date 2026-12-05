from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List
import numpy as np

from src.domain.models import Asset, RegimeState


@dataclass
class MarketSnapshot:
    day: int
    prices: Dict[str, float]
    mu_ann: np.ndarray
    cov_ann: np.ndarray
    regime: RegimeState
    regime_risk_multiplier: float
    adv_usd: Dict[str, float]
    spread_bps: Dict[str, float]


class MarketIntelAgent:
    """
    Agent 1: Market & Regime Intelligence.

    Computes rolling EWMA expected returns shrunk toward equilibrium priors,
    Ledoit-Wolf shrinkage covariance matrices, and online market regime classification.
    """

    def __init__(self, assets: List[Asset], window: int = 126) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.n = len(assets)
        self.window = window
        self.returns_buf: Deque[np.ndarray] = deque(maxlen=window)
        self.prior_mu = np.array([a.annual_return for a in assets], dtype=float)
        self.prior_vol = np.array([a.annual_vol for a in assets], dtype=float)
        self.prior_cov = np.diag(self.prior_vol ** 2)
        self.equity_idx = np.array([a.asset_class in ("Equity", "RealEstate") for a in assets], dtype=bool)

    def update(
        self,
        day: int,
        prices: Dict[str, float],
        returns: Dict[str, float],
        adv_usd: Dict[str, float],
        spread_bps: Dict[str, float],
    ) -> MarketSnapshot:
        if day > 0:
            r_vec = np.array([returns[t] for t in self.tickers], dtype=float)
            self.returns_buf.append(r_vec)

        if len(self.returns_buf) < 21:
            return MarketSnapshot(
                day=day,
                prices=prices,
                mu_ann=self.prior_mu.copy(),
                cov_ann=self.prior_cov.copy(),
                regime=RegimeState.NEUTRAL,
                regime_risk_multiplier=1.0,
                adv_usd=adv_usd,
                spread_bps=spread_bps,
            )

        mat = np.vstack(self.returns_buf)  # (T, N)
        t_len = mat.shape[0]

        # EWMA expected return shrunk 80% toward equilibrium prior to prevent noise chasing
        weights = np.exp(np.linspace(-1.5, 0.0, t_len))
        weights /= weights.sum()
        ewma_daily = (weights[:, None] * mat).sum(axis=0)
        mu_sample = ewma_daily * 252.0
        mu_ann = 0.80 * self.prior_mu + 0.20 * np.clip(mu_sample, -0.35, 0.45)

        # Ledoit-Wolf style shrinkage toward constant-correlation / diagonal target
        sample_cov = np.cov(mat, rowvar=False, ddof=1) * 252.0
        diag_target = np.diag(np.diag(sample_cov))
        shrinkage = min(0.45, max(0.15, 15.0 / max(t_len, 1)))
        cov_ann = (1.0 - shrinkage) * sample_cov + shrinkage * diag_target

        # Strict PSD enforcement
        cov_ann = 0.5 * (cov_ann + cov_ann.T)
        eigvals, eigvecs = np.linalg.eigh(cov_ann)
        eigvals = np.maximum(eigvals, 1e-5)
        cov_ann = eigvecs @ np.diag(eigvals) @ eigvecs.T

        # Online Regime Detection using 21-day realized equity vol vs baseline & recent drawdown
        recent_21 = mat[-21:, self.equity_idx]
        eq_vol_21 = float(np.std(recent_21.mean(axis=1)) * np.sqrt(252.0)) if recent_21.size else 0.15
        eq_cum_21 = float(np.prod(1.0 + recent_21.mean(axis=1)) - 1.0) if recent_21.size else 0.0

        if eq_vol_21 > 0.34 or eq_cum_21 < -0.10:
            regime = RegimeState.CRISIS
            risk_mult = 2.40
        elif eq_vol_21 > 0.23 or eq_cum_21 < -0.05:
            regime = RegimeState.STRESS
            risk_mult = 1.55
        elif eq_vol_21 < 0.14 and eq_cum_21 > 0.02:
            regime = RegimeState.BULL
            risk_mult = 0.90
        else:
            regime = RegimeState.NEUTRAL
            risk_mult = 1.00

        return MarketSnapshot(
            day=day,
            prices=prices,
            mu_ann=mu_ann,
            cov_ann=cov_ann,
            regime=regime,
            regime_risk_multiplier=risk_mult,
            adv_usd=adv_usd,
            spread_bps=spread_bps,
        )
