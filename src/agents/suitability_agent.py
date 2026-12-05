from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from src.domain.ledger import ClientLedger
from src.domain.models import Asset, ClientMandate


@dataclass
class EffectiveMandate:
    mandate: ClientMandate
    eligible_mask: np.ndarray
    effective_max_vol: float
    effective_min_cash: float
    effective_risk_aversion: float
    drawdown_cushion_ratio: float


class SuitabilityAgent:
    """
    Agent 2: Client Suitability & Mandate Translation.

    Translates static client mandates + live drawdown state into dynamic,
    suitability-enforced optimization bounds (CPPI-style drawdown protection).
    """

    def __init__(self, assets: List[Asset]) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.n = len(assets)

    def build_eligibility_mask(self, mandate: ClientMandate) -> np.ndarray:
        restricted = set(mandate.restricted_tickers)
        excluded_esg = set(mandate.excluded_esg_tags)
        mask = np.ones(self.n, dtype=bool)
        for i, asset in enumerate(self.assets):
            if asset.ticker in restricted:
                mask[i] = False
            elif excluded_esg and any(tag in excluded_esg for tag in asset.esg_tags):
                mask[i] = False
        return mask

    def assess(
        self,
        mandate: ClientMandate,
        ledger: ClientLedger,
        prices: Dict[str, float],
        regime_risk_multiplier: float,
    ) -> EffectiveMandate:
        mask = self.build_eligibility_mask(mandate)
        dd = ledger.current_drawdown(prices)
        dd_limit = mandate.max_drawdown_limit
        # Cushion ratio: 1.0 when at peak, approaches 0.0 as drawdown nears limit
        cushion = max(0.0, 1.0 - (dd / max(dd_limit, 1e-4)))

        # Base risk aversion inversely proportional to risk_score (1..10)
        base_lambda = 14.0 - 1.15 * mandate.risk_score  # range ~2.5 (score 10) to ~12.85 (score 1)
        eff_lambda = base_lambda * regime_risk_multiplier

        eff_max_vol = mandate.max_annual_vol
        eff_min_cash = mandate.min_cash_weight

        # CPPI-style dynamic de-risking if >55% of drawdown budget is consumed
        if cushion < 0.45:
            scale = max(0.45, cushion / 0.45)
            eff_max_vol = min(eff_max_vol, mandate.max_annual_vol * scale)
            eff_min_cash = min(0.50, max(eff_min_cash, mandate.min_cash_weight + (1.0 - scale) * 0.25))
            eff_lambda *= (1.0 / scale)

        return EffectiveMandate(
            mandate=mandate,
            eligible_mask=mask,
            effective_max_vol=eff_max_vol,
            effective_min_cash=eff_min_cash,
            effective_risk_aversion=eff_lambda,
            drawdown_cushion_ratio=cushion,
        )
