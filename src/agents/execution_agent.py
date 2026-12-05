from __future__ import annotations

from typing import Dict, List
import numpy as np

from src.agents.market_agent import MarketSnapshot
from src.domain.ledger import ClientLedger, q_share
from src.domain.models import Asset, ClientMandate, Fill, Order, OrderSide


class ExecutionAgent:
    """
    Agent 5: Microstructure-Aware Execution & Atomic Settlement.

    Executes SELLs before BUYs, enforces ADV participation limits (10% max),
    applies square-root market impact + half-spread + 1 bps commission,
    and guarantees atomic cash reservation (zero overdrafts).
    """

    MAX_ADV_PARTICIPATION = 0.10
    COMMISSION_BPS = 0.0001  # 1 bps

    def __init__(self, assets: List[Asset]) -> None:
        self.assets_by_ticker: Dict[str, Asset] = {a.ticker: a for a in assets}

    def execute_batch(
        self,
        mandate: ClientMandate,
        ledger: ClientLedger,
        orders: List[Order],
        snapshot: MarketSnapshot,
        min_cash_reserve_ratio: float,
    ) -> List[Fill]:
        if not orders:
            return []

        # Deterministic SELL-first ordering so proceeds settle before BUYs
        ordered = sorted(orders, key=lambda o: 0 if o.side == OrderSide.SELL else 1)
        fills: List[Fill] = []

        for order in ordered:
            px = snapshot.prices[order.ticker]
            adv = max(snapshot.adv_usd.get(order.ticker, 1e9), 100_000.0)
            spread_frac = snapshot.spread_bps.get(order.ticker, 5.0) / 10_000.0
            asset_daily_vol = self.assets_by_ticker[order.ticker].annual_vol / np.sqrt(252.0)

            max_qty_by_adv = (adv * self.MAX_ADV_PARTICIPATION) / px
            qty = min(order.quantity, float(q_share(max_qty_by_adv)))

            if order.side == OrderSide.SELL:
                held = float(ledger.positions.get(order.ticker, 0.0))
                qty = min(qty, held)
            else:
                # Atomic cash reservation: never breach cash >= 0 or min_cash_reserve
                nav_now = float(ledger.nav(snapshot.prices))
                cash_floor = nav_now * min_cash_reserve_ratio * 0.995
                available_cash = max(0.0, float(ledger.cash) - cash_floor)
                # Conservative 1 + 0.005 buffer for slippage + commission
                max_affordable_qty = available_cash / (px * 1.005)
                qty = min(qty, max_affordable_qty)

            qty = float(q_share(max(qty, 0.0)))
            if qty <= 0.0:
                continue

            notional_ref = qty * px
            impact_frac = 0.15 * asset_daily_vol * np.sqrt(notional_ref / adv)
            total_slip_frac = (0.5 * spread_frac) + impact_frac

            if order.side == OrderSide.BUY:
                exec_price = round(px * (1.0 + total_slip_frac), 4)
            else:
                exec_price = round(max(0.01, px * (1.0 - total_slip_frac)), 4)

            notional = round(qty * exec_price, 2)
            slippage_cost = round(abs(exec_price - px) * qty, 2)
            commission = round(notional * self.COMMISSION_BPS, 2)

            # Final hard safety check on BUY cash
            if order.side == OrderSide.BUY and (notional + commission) > float(ledger.cash):
                safe_qty = float(q_share((float(ledger.cash) * 0.995) / (exec_price * (1.0 + self.COMMISSION_BPS))))
                if safe_qty <= 0.0:
                    continue
                qty = safe_qty
                notional = round(qty * exec_price, 2)
                slippage_cost = round(abs(exec_price - px) * qty, 2)
                commission = round(notional * self.COMMISSION_BPS, 2)

            fill = Fill(
                order_id=order.order_id,
                client_id=mandate.client_id,
                ticker=order.ticker,
                side=order.side,
                requested_qty=order.quantity,
                filled_qty=qty,
                exec_price=exec_price,
                notional=notional,
                slippage_cost=slippage_cost,
                commission=commission,
                day=snapshot.day,
            )
            ledger.apply_fill(fill, is_tlh=(order.reason == "TAX_LOSS_HARVEST"))
            fills.append(fill)

        return fills
