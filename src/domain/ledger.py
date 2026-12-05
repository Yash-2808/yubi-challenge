from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, List

from src.domain.models import Fill, OrderSide

CENT = Decimal("0.01")
SHARE_QUANT = Decimal("0.0001")


class InvariantViolationError(RuntimeError):
    """Raised immediately if a financial conservation or non-negativity invariant breaks."""


def q_cash(val: float | Decimal) -> Decimal:
    return Decimal(str(val)).quantize(CENT, rounding=ROUND_HALF_UP)


def q_share(val: float | Decimal) -> Decimal:
    return Decimal(str(val)).quantize(SHARE_QUANT, rounding=ROUND_HALF_UP)


class ClientLedger:
    """Exact Decimal-backed accounting ledger for a single client account."""

    def __init__(self, client_id: str, initial_cash: float) -> None:
        self.client_id = client_id
        self.initial_cash = q_cash(initial_cash)
        self.cash: Decimal = self.initial_cash
        self.positions: Dict[str, Decimal] = {}
        self.avg_cost: Dict[str, Decimal] = {}
        self.last_tlh_sell_day: Dict[str, int] = {}

        self.realized_pnl: Decimal = Decimal("0.00")
        self.total_commissions: Decimal = Decimal("0.00")
        self.total_slippage: Decimal = Decimal("0.00")
        self.total_dividends: Decimal = Decimal("0.00")
        self.total_traded_notional: Decimal = Decimal("0.00")

        self.peak_nav: Decimal = self.initial_cash
        self.nav_history: List[float] = []
        self.daily_returns: List[float] = []
        self.cash_weight_history: List[float] = []

    def nav(self, prices: Dict[str, float]) -> Decimal:
        equity = Decimal("0.00")
        for ticker, qty in self.positions.items():
            if qty > Decimal("0"):
                px = Decimal(str(prices[ticker]))
                equity += qty * px
        return (self.cash + equity).quantize(CENT, rounding=ROUND_HALF_UP)

    def weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        total_nav = float(self.nav(prices))
        if total_nav <= 0.0:
            return {}
        w: Dict[str, float] = {}
        for ticker, qty in self.positions.items():
            if qty > Decimal("0"):
                w[ticker] = (float(qty) * prices[ticker]) / total_nav
        return w

    def cash_weight(self, prices: Dict[str, float]) -> float:
        total_nav = float(self.nav(prices))
        if total_nav <= 0.0:
            return 1.0
        return float(self.cash) / total_nav

    def apply_fill(self, fill: Fill, is_tlh: bool = False) -> None:
        if fill.filled_qty <= 0.0:
            return

        qty = q_share(fill.filled_qty)
        px = Decimal(str(fill.exec_price))
        comm = q_cash(fill.commission)
        slip = q_cash(fill.slippage_cost)
        notional = (qty * px).quantize(CENT, rounding=ROUND_HALF_UP)

        if fill.side == OrderSide.BUY:
            total_debit = notional + comm
            if self.cash < total_debit:
                raise InvariantViolationError(
                    f"[{self.client_id}] Cash overdraft prevented: cash={self.cash} < debit={total_debit}"
                )
            prev_qty = self.positions.get(fill.ticker, Decimal("0.0000"))
            prev_cost = self.avg_cost.get(fill.ticker, Decimal("0.00"))
            new_qty = prev_qty + qty
            if new_qty > Decimal("0"):
                self.avg_cost[fill.ticker] = (
                    (prev_qty * prev_cost + notional) / new_qty
                ).quantize(CENT, rounding=ROUND_HALF_UP)
            self.positions[fill.ticker] = new_qty
            self.cash -= total_debit

        elif fill.side == OrderSide.SELL:
            prev_qty = self.positions.get(fill.ticker, Decimal("0.0000"))
            if qty > prev_qty:
                # Clamp tiny rounding dust at most 1e-4, otherwise raise invariant violation
                if qty - prev_qty <= SHARE_QUANT:
                    qty = prev_qty
                    notional = (qty * px).quantize(CENT, rounding=ROUND_HALF_UP)
                else:
                    raise InvariantViolationError(
                        f"[{self.client_id}] Short-sale prevented for {fill.ticker}: sell={qty} > held={prev_qty}"
                    )
            proceeds = notional - comm
            if proceeds < Decimal("0.00"):
                proceeds = Decimal("0.00")
            avg_c = self.avg_cost.get(fill.ticker, px)
            self.realized_pnl += ((px - avg_c) * qty - comm).quantize(
                CENT, rounding=ROUND_HALF_UP
            )
            new_qty = prev_qty - qty
            if new_qty <= Decimal("0.0000"):
                self.positions.pop(fill.ticker, None)
                self.avg_cost.pop(fill.ticker, None)
            else:
                self.positions[fill.ticker] = new_qty
            self.cash += proceeds
            if is_tlh:
                self.last_tlh_sell_day[fill.ticker] = fill.day

        self.total_commissions += comm
        self.total_slippage += slip
        self.total_traded_notional += notional

        if self.cash < Decimal("0.00"):
            raise InvariantViolationError(
                f"[{self.client_id}] Negative cash invariant violated: {self.cash}"
            )

    def accrue_dividends(self, prices: Dict[str, float], div_yields: Dict[str, float]) -> None:
        daily_div = Decimal("0.00")
        for ticker, qty in self.positions.items():
            if qty > Decimal("0"):
                y = div_yields.get(ticker, 0.0)
                if y > 0.0:
                    amt = float(qty) * prices[ticker] * (y / 252.0)
                    daily_div += q_cash(amt)
        if daily_div > Decimal("0.00"):
            self.cash += daily_div
            self.total_dividends += daily_div

    def record_eod(self, prices: Dict[str, float]) -> float:
        current_nav = self.nav(prices)
        nav_f = float(current_nav)
        if self.nav_history:
            prev_nav = self.nav_history[-1]
            ret = (nav_f / prev_nav - 1.0) if prev_nav > 0 else 0.0
            self.daily_returns.append(ret)
        self.nav_history.append(nav_f)
        self.cash_weight_history.append(self.cash_weight(prices))
        if current_nav > self.peak_nav:
            self.peak_nav = current_nav
        return nav_f

    def current_drawdown(self, prices: Dict[str, float]) -> float:
        if self.peak_nav <= Decimal("0"):
            return 0.0
        cur = self.nav(prices)
        if cur >= self.peak_nav:
            return 0.0
        return float((self.peak_nav - cur) / self.peak_nav)
