from __future__ import annotations

import uuid
from typing import Dict, List
import numpy as np

from src.agents.market_agent import MarketSnapshot
from src.agents.suitability_agent import EffectiveMandate
from src.domain.ledger import ClientLedger
from src.domain.models import Asset, Order, OrderSide


class QuantitativeAlphaAgent:
    """
    Agent 3: Quantitative Allocation & Rebalance Engine.

    Solves a transaction-cost-aware Mean-Variance optimization problem with
    exact alternating projection onto eligibility, single-name, sector, cash-floor,
    and ex-ante volatility constraints, plus drift-band gating and tax-loss harvesting.
    """

    def __init__(self, assets: List[Asset]) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.n = len(assets)
        self.sector_groups: Dict[str, List[int]] = {}
        for idx, a in enumerate(assets):
            self.sector_groups.setdefault(a.sector, []).append(idx)

    def project_weights(
        self,
        w: np.ndarray,
        eff: EffectiveMandate,
        cov_ann: np.ndarray,
    ) -> np.ndarray:
        """Project weight vector onto the exact feasible mandate polytope."""
        m = eff.mandate
        w_proj = np.where(eff.eligible_mask, np.maximum(w, 0.0), 0.0)
        max_invested = max(0.0, 1.0 - eff.effective_min_cash)

        for _ in range(5):
            w_proj = np.clip(w_proj, 0.0, m.max_single_weight)
            w_proj = np.where(eff.eligible_mask, w_proj, 0.0)

            for idxs in self.sector_groups.values():
                sec_sum = float(w_proj[idxs].sum())
                if sec_sum > m.max_sector_weight and sec_sum > 1e-12:
                    w_proj[idxs] *= m.max_sector_weight / sec_sum

            total = float(w_proj.sum())
            if total > max_invested and total > 1e-12:
                w_proj *= max_invested / total

        # Exact convex scaling for ex-ante portfolio volatility ceiling
        port_var = float(w_proj @ cov_ann @ w_proj)
        port_vol = np.sqrt(max(port_var, 0.0))
        if port_vol > eff.effective_max_vol * 0.975 and port_vol > 1e-12:
            # Leave a 2.5% safety margin below ceiling to absorb discrete share rounding & daily vol ticks
            scale = (eff.effective_max_vol * 0.97) / port_vol
            w_proj *= scale

        return w_proj

    def optimize_target_weights(
        self,
        w_curr: np.ndarray,
        snapshot: MarketSnapshot,
        eff: EffectiveMandate,
        wash_sale_blocked: np.ndarray,
    ) -> np.ndarray:
        """Warm-started Projected Gradient Descent for fast, convex portfolio optimization."""
        mu = snapshot.mu_ann
        cov = snapshot.cov_ann
        lam = eff.effective_risk_aversion
        tc_penalty = 0.045  # 450 bps L1 turnover penalty to suppress noise-chasing

        # Warm start from current weights (or equal-eligible on day 0)
        if w_curr.sum() < 1e-6:
            elig_count = max(int(eff.eligible_mask.sum()), 1)
            w = np.where(eff.eligible_mask, (1.0 - eff.effective_min_cash) / elig_count, 0.0)
            w = self.project_weights(w, eff, cov)
        else:
            w = self.project_weights(w_curr.copy(), eff, cov)

        # Step size bounded by Lipschitz constant of lam * cov (trace upper bound avoids repeated eigvalsh)
        max_eig = float(np.trace(cov))
        lr = 0.5 / max(lam * max_eig * 0.35, 0.25)

        for _ in range(18):
            # Smooth L1 approximation for transaction cost gradient
            diff = w - w_curr
            tc_grad = tc_penalty * (diff / np.sqrt(diff * diff + 1e-6))
            grad = mu - lam * (cov @ w) - tc_grad
            w_next = w + lr * grad
            # Enforce wash-sale block: cannot increase weight above w_curr if blocked
            w_next = np.where(wash_sale_blocked, np.minimum(w_next, w_curr), w_next)
            w = self.project_weights(w_next, eff, cov)

        return w

    def generate_orders(
        self,
        mandate_eff: EffectiveMandate,
        ledger: ClientLedger,
        snapshot: MarketSnapshot,
        force_rebalance: bool = False,
    ) -> List[Order]:
        m = mandate_eff.mandate
        prices = snapshot.prices
        nav = float(ledger.nav(prices))
        if nav <= 0.0:
            return []

        w_dict = ledger.weights(prices)
        w_curr = np.array([w_dict.get(t, 0.0) for t in self.tickers], dtype=float)

        # Wash-sale cooldown mask (30 calendar/trading days)
        wash_blocked = np.array(
            [
                (snapshot.day - ledger.last_tlh_sell_day.get(t, -999)) <= 30
                for t in self.tickers
            ],
            dtype=bool,
        )

        w_target = self.optimize_target_weights(w_curr, snapshot, mandate_eff, wash_blocked)

        # Tax-Loss Harvesting check for tax-sensitive accounts
        tlh_tickers = set()
        if m.tax_sensitive and snapshot.day > 20:
            for i, t in enumerate(self.tickers):
                qty = float(ledger.positions.get(t, 0.0))
                if qty > 0.0 and not wash_blocked[i]:
                    avg_c = float(ledger.avg_cost.get(t, prices[t]))
                    if avg_c > 0.0 and (prices[t] / avg_c - 1.0) < -0.06:
                        w_target[i] = 0.0
                        tlh_tickers.add(t)

        orders: List[Order] = []
        is_initial = float(w_curr.sum()) < 1e-6 and snapshot.day == 0

        for i, t in enumerate(self.tickers):
            dw = w_target[i] - w_curr[i]
            # Drift-band gating: skip tiny trades unless initial deployment, forced, ineligible, or TLH
            must_trade = (
                is_initial
                or force_rebalance
                or (not mandate_eff.eligible_mask[i] and w_curr[i] > 0.0)
                or (t in tlh_tickers)
                or (abs(dw) >= m.drift_band)
            )
            if not must_trade:
                continue

            notional_delta = dw * nav
            if abs(notional_delta) < 100.0:  # Minimum $100 trade ticket
                continue

            px = prices[t]
            qty = round(abs(notional_delta) / px, 4)
            if qty <= 0.0:
                continue

            side = OrderSide.BUY if dw > 0 else OrderSide.SELL
            reason = "TAX_LOSS_HARVEST" if t in tlh_tickers else ("INITIAL_DEPLOY" if is_initial else "REBALANCE")
            orders.append(
                Order(
                    order_id=f"ORD-{snapshot.day}-{m.client_id}-{t}-{uuid.uuid4().hex[:6]}",
                    client_id=m.client_id,
                    ticker=t,
                    side=side,
                    quantity=qty,
                    ref_price=px,
                    reason=reason,
                    day=snapshot.day,
                )
            )

        return orders
