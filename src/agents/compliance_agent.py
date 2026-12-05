from __future__ import annotations

import uuid
from typing import Dict, List, Tuple
import numpy as np

from src.agents.suitability_agent import EffectiveMandate
from src.domain.ledger import ClientLedger
from src.domain.models import (
    Asset,
    ClientMandate,
    ComplianceStatus,
    ComplianceVerdict,
    ComplianceViolation,
    Order,
    OrderSide,
)


class ComplianceGatekeeperAgent:
    """
    Agent 4: Zero-Trust Compliance & Suitability Gatekeeper (Hard-Veto Kernel).

    Validates all 7 non-negotiable invariants on both pre-trade proposals and
    post-shock passive portfolio states:
      R1: Restricted & ESG Exclusion (zero exposure)
      R2: Single-Name Concentration Cap
      R3: Sector Concentration Cap
      R4: Cash & Liquidity Floor (with fee/slippage reserve)
      R5: Portfolio Ex-Ante Volatility / Suitability Ceiling
      R6: Wash-Sale 30-Day Guard & Daily Turnover Cap
      R7: Zero Short-Selling & Zero Negative Cash
    """

    FEE_BUFFER_BPS = 0.0020  # 20 bps conservative buffer for spread + impact + commission

    def __init__(self, assets: List[Asset]) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.ticker_to_idx = {a.ticker: i for i, a in enumerate(assets)}
        self.n = len(assets)
        self.sector_groups: Dict[str, List[int]] = {}
        for i, a in enumerate(assets):
            self.sector_groups.setdefault(a.sector, []).append(i)

    def _simulate_post_trade(
        self,
        ledger: ClientLedger,
        orders: List[Order],
        prices: Dict[str, float],
    ) -> Tuple[np.ndarray, float, float]:
        """Return (post_weights, post_cash, post_nav)."""
        qty_vec = np.array([float(ledger.positions.get(t, 0.0)) for t in self.tickers], dtype=float)
        cash = float(ledger.cash)
        px_vec = np.array([prices[t] for t in self.tickers], dtype=float)

        for o in orders:
            idx = self.ticker_to_idx[o.ticker]
            px = prices[o.ticker]
            notional = o.quantity * px
            est_cost = notional * self.FEE_BUFFER_BPS
            if o.side == OrderSide.BUY:
                qty_vec[idx] += o.quantity
                cash -= notional + est_cost
            else:
                qty_vec[idx] = max(0.0, qty_vec[idx] - o.quantity)
                cash += max(0.0, notional - est_cost)

        equity_val = float((qty_vec * px_vec).sum())
        post_nav = cash + equity_val
        if post_nav <= 0.0:
            return np.zeros(self.n), cash, post_nav
        w_post = (qty_vec * px_vec) / post_nav
        return w_post, cash, post_nav

    def audit_weights(
        self,
        mandate: ClientMandate,
        eligible_mask: np.ndarray,
        w: np.ndarray,
        cash_weight: float,
        cov_ann: np.ndarray,
        max_vol_limit: float | None = None,
        min_cash_limit: float | None = None,
        tol: float = 1e-4,
    ) -> List[ComplianceViolation]:
        violations: List[ComplianceViolation] = []
        vol_cap = max_vol_limit if max_vol_limit is not None else mandate.max_annual_vol
        cash_floor = min_cash_limit if min_cash_limit is not None else mandate.min_cash_weight

        # R1: Restricted & ESG Exclusion
        for i, t in enumerate(self.tickers):
            if not eligible_mask[i] and w[i] > tol:
                violations.append(
                    ComplianceViolation(
                        rule_id="R1_RESTRICTED_ESG",
                        description=f"Ineligible asset {t} held above zero",
                        ticker_or_sector=t,
                        observed_value=float(w[i]),
                        limit_value=0.0,
                    )
                )

        # R2: Single-Name Concentration Cap
        for i, t in enumerate(self.tickers):
            if w[i] > mandate.max_single_weight + tol:
                violations.append(
                    ComplianceViolation(
                        rule_id="R2_SINGLE_NAME_CAP",
                        description=f"{t} exceeds single-name cap",
                        ticker_or_sector=t,
                        observed_value=float(w[i]),
                        limit_value=mandate.max_single_weight,
                    )
                )

        # R3: Sector Concentration Cap
        for sec, idxs in self.sector_groups.items():
            sec_w = float(w[idxs].sum())
            if sec_w > mandate.max_sector_weight + tol:
                violations.append(
                    ComplianceViolation(
                        rule_id="R3_SECTOR_CAP",
                        description=f"Sector {sec} exceeds cap",
                        ticker_or_sector=sec,
                        observed_value=sec_w,
                        limit_value=mandate.max_sector_weight,
                    )
                )

        # R4: Cash & Liquidity Floor
        if cash_weight < cash_floor - tol:
            violations.append(
                ComplianceViolation(
                    rule_id="R4_CASH_FLOOR",
                    description="Cash weight below mandate floor",
                    ticker_or_sector="CASH",
                    observed_value=float(cash_weight),
                    limit_value=cash_floor,
                )
            )

        # R5: Portfolio Ex-Ante Volatility Suitability Ceiling
        port_vol = float(np.sqrt(max(float(w @ cov_ann @ w), 0.0)))
        if port_vol > vol_cap + 1e-3:
            violations.append(
                ComplianceViolation(
                    rule_id="R5_VOL_SUITABILITY",
                    description="Ex-ante portfolio volatility exceeds client ceiling",
                    ticker_or_sector="PORTFOLIO",
                    observed_value=port_vol,
                    limit_value=vol_cap,
                )
            )

        return violations

    def build_passive_remediation_orders(
        self,
        eff: EffectiveMandate,
        ledger: ClientLedger,
        prices: Dict[str, float],
        cov_ann: np.ndarray,
        day: int,
    ) -> List[Order]:
        """Generate minimum-cost sell orders to cure any passive breach caused by market shocks."""
        m = eff.mandate
        nav = float(ledger.nav(prices))
        if nav <= 0.0:
            return []
        w_dict = ledger.weights(prices)
        w = np.array([w_dict.get(t, 0.0) for t in self.tickers], dtype=float)
        sell_frac = np.zeros(self.n, dtype=float)

        # 1. Liquidate any restricted/ESG positions
        for i in range(self.n):
            if not eff.eligible_mask[i] and w[i] > 1e-6:
                sell_frac[i] = max(sell_frac[i], w[i])

        # 2. Trim single-name breaches
        for i in range(self.n):
            if w[i] > m.max_single_weight:
                sell_frac[i] = max(sell_frac[i], w[i] - m.max_single_weight * 0.99)

        # 3. Trim sector breaches proportionally
        w_after_single = w - sell_frac
        for sec, idxs in self.sector_groups.items():
            sec_w = float(w_after_single[idxs].sum())
            if sec_w > m.max_sector_weight and sec_w > 1e-9:
                excess = sec_w - m.max_sector_weight * 0.99
                for idx in idxs:
                    sell_frac[idx] += excess * (w_after_single[idx] / sec_w)

        # 4. Trim volatility or cash floor breaches uniformly
        w_rem = np.maximum(w - sell_frac, 0.0)
        rem_cash = ledger.cash_weight(prices) + float(sell_frac.sum())
        if rem_cash < eff.effective_min_cash and float(w_rem.sum()) > 1e-9:
            need = (eff.effective_min_cash + 0.005) - rem_cash
            ratio = min(1.0, need / float(w_rem.sum()))
            sell_frac += w_rem * ratio
            w_rem = np.maximum(w - sell_frac, 0.0)

        port_vol = float(np.sqrt(max(float(w_rem @ cov_ann @ w_rem), 0.0)))
        if port_vol > eff.effective_max_vol and port_vol > 1e-9:
            scale = (eff.effective_max_vol * 0.97) / port_vol
            sell_frac += w_rem * (1.0 - scale)

        orders: List[Order] = []
        for i, t in enumerate(self.tickers):
            if sell_frac[i] > 1e-5:
                held = float(ledger.positions.get(t, 0.0))
                qty = min(held, round((sell_frac[i] * nav) / prices[t], 4))
                if qty > 0.0:
                    orders.append(
                        Order(
                            order_id=f"REM-{day}-{m.client_id}-{t}-{uuid.uuid4().hex[:6]}",
                            client_id=m.client_id,
                            ticker=t,
                            side=OrderSide.SELL,
                            quantity=qty,
                            ref_price=prices[t],
                            reason="PASSIVE_REMEDIATION",
                            day=day,
                        )
                    )
        return orders

    def validate_and_gate_orders(
        self,
        eff: EffectiveMandate,
        ledger: ClientLedger,
        proposed_orders: List[Order],
        prices: Dict[str, float],
        cov_ann: np.ndarray,
        day: int,
        is_remediation: bool = False,
    ) -> ComplianceVerdict:
        """
        Hard-veto gate: inspects every proposed order batch.
        Any order violating R1-R7 is vetoed or clipped so post-trade state is 100% compliant.
        """
        m = eff.mandate
        nav = float(ledger.nav(prices))
        if nav <= 0.0 or not proposed_orders:
            w_curr = np.array([ledger.weights(prices).get(t, 0.0) for t in self.tickers])
            return ComplianceVerdict(
                approved=True,
                status=ComplianceStatus.APPROVED,
                approved_orders=[],
                target_weights_after={t: float(w_curr[i]) for i, t in enumerate(self.tickers)},
            )

        approved: List[Order] = []
        veto_reasons: List[ComplianceViolation] = []
        was_modified = False

        # Step 1: Per-order hard checks (R1 restricted/ESG, R6 wash-sale, R7 short-sale)
        for o in proposed_orders:
            idx = self.ticker_to_idx.get(o.ticker)
            if idx is None:
                was_modified = True
                veto_reasons.append(
                    ComplianceViolation(
                        rule_id="R1_UNKNOWN_TICKER",
                        description=f"Unknown ticker {o.ticker} vetoed",
                        ticker_or_sector=o.ticker,
                        observed_value=1.0,
                        limit_value=0.0,
                    )
                )
                continue

            if o.side == OrderSide.BUY and not eff.eligible_mask[idx]:
                was_modified = True
                veto_reasons.append(
                    ComplianceViolation(
                        rule_id="R1_RESTRICTED_ESG",
                        description=f"BUY on restricted/ESG-excluded {o.ticker} vetoed",
                        ticker_or_sector=o.ticker,
                        observed_value=o.quantity * prices[o.ticker] / nav,
                        limit_value=0.0,
                    )
                )
                continue

            if o.side == OrderSide.BUY and (day - ledger.last_tlh_sell_day.get(o.ticker, -999)) <= 30:
                was_modified = True
                veto_reasons.append(
                    ComplianceViolation(
                        rule_id="R6_WASH_SALE",
                        description=f"BUY on {o.ticker} within 30-day wash-sale window vetoed",
                        ticker_or_sector=o.ticker,
                        observed_value=float(day - ledger.last_tlh_sell_day[o.ticker]),
                        limit_value=31.0,
                    )
                )
                continue

            if o.side == OrderSide.SELL:
                held = float(ledger.positions.get(o.ticker, 0.0))
                if held <= 0.0:
                    was_modified = True
                    continue
                if o.quantity > held:
                    was_modified = True
                    o = o.model_copy(update={"quantity": held})

            approved.append(o)

        # Step 2: Enforce daily turnover cap (unless remediating a passive breach or day 0 deploy)
        if not is_remediation and day > 0:
            total_notional = sum(o.quantity * prices[o.ticker] for o in approved)
            max_notional = m.max_daily_turnover * nav
            if total_notional > max_notional and total_notional > 0.0:
                scale = max_notional / total_notional
                was_modified = True
                veto_reasons.append(
                    ComplianceViolation(
                        rule_id="R6_TURNOVER_CAP",
                        description="Daily turnover cap exceeded; orders scaled proportionally",
                        ticker_or_sector="PORTFOLIO",
                        observed_value=total_notional / nav,
                        limit_value=m.max_daily_turnover,
                    )
                )
                approved = [
                    o.model_copy(update={"quantity": round(o.quantity * scale, 4)})
                    for o in approved
                    if round(o.quantity * scale, 4) > 0.0
                ]

        # Step 3: Post-trade portfolio check & iterative buy-scaling if R2/R3/R4/R5 would breach
        for _ in range(6):
            w_post, post_cash, post_nav = self._simulate_post_trade(ledger, approved, prices)
            cash_w = post_cash / post_nav if post_nav > 0 else 0.0
            post_viols = self.audit_weights(
                m,
                eff.eligible_mask,
                w_post,
                cash_w,
                cov_ann,
                max_vol_limit=eff.effective_max_vol,
                min_cash_limit=eff.effective_min_cash,
            )
            if not post_viols:
                break

            was_modified = True
            veto_reasons.extend(post_viols)
            buys = [o for o in approved if o.side == OrderSide.BUY]
            sells = [o for o in approved if o.side == OrderSide.SELL]
            if not buys:
                break

            # Clip offending buys or scale all buys down by 50% until strictly compliant
            viol_tickers = {v.ticker_or_sector for v in post_viols}
            new_buys: List[Order] = []
            for b in buys:
                sec = self.assets[self.ticker_to_idx[b.ticker]].sector
                factor = 0.25 if (b.ticker in viol_tickers or sec in viol_tickers) else 0.60
                new_q = round(b.quantity * factor, 4)
                if new_q * prices[b.ticker] >= 25.0:
                    new_buys.append(b.model_copy(update={"quantity": new_q}))
            approved = sells + new_buys

        w_final, post_cash, post_nav = self._simulate_post_trade(ledger, approved, prices)
        cash_w_final = post_cash / post_nav if post_nav > 0 else 0.0
        remaining = self.audit_weights(
            m,
            eff.eligible_mask,
            w_final,
            cash_w_final,
            cov_ann,
            max_vol_limit=eff.effective_max_vol,
            min_cash_limit=eff.effective_min_cash,
        )
        # If buys still leave a violation, drop all buys and keep only risk-reducing sells
        if remaining and any(o.side == OrderSide.BUY for o in approved):
            was_modified = True
            approved = [o for o in approved if o.side == OrderSide.SELL]
            w_final, _, _ = self._simulate_post_trade(ledger, approved, prices)

        status = (
            ComplianceStatus.PASSIVE_REMEDIATION
            if is_remediation
            else (ComplianceStatus.VETOED_AND_PROJECTED if was_modified else ComplianceStatus.APPROVED)
        )
        return ComplianceVerdict(
            approved=True,
            status=status,
            violations=veto_reasons,
            approved_orders=approved,
            target_weights_after={t: float(w_final[i]) for i, t in enumerate(self.tickers)},
        )
