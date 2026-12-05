from __future__ import annotations

from decimal import Decimal
import unittest

from src.domain.ledger import ClientLedger, InvariantViolationError
from src.domain.models import Fill, OrderSide
from src.engine.orchestrator import PortfolioOrchestrator
from src.market.client_generator import generate_clients
from src.market.simulator import MarketSimulator
from src.market.universe import default_universe


class TestSystemInvariants(unittest.TestCase):
    def test_ledger_conservation_and_overdraft_guard(self) -> None:
        ledger = ClientLedger("CLI-TEST", 100_000.0)
        buy_fill = Fill(
            order_id="O1",
            client_id="CLI-TEST",
            ticker="AAPL",
            side=OrderSide.BUY,
            requested_qty=100.0,
            filled_qty=100.0,
            exec_price=200.0,
            notional=20_000.0,
            slippage_cost=10.0,
            commission=2.0,
            day=0,
        )
        ledger.apply_fill(buy_fill)
        self.assertEqual(ledger.cash, Decimal("79998.00"))
        self.assertEqual(ledger.positions["AAPL"], Decimal("100.0000"))

        # Overdraft attempt must raise InvariantViolationError
        bad_buy = buy_fill.model_copy(
            update={"order_id": "O2", "filled_qty": 500.0, "notional": 100_000.0}
        )
        with self.assertRaises(InvariantViolationError):
            ledger.apply_fill(bad_buy)

        # Short-sale attempt must raise InvariantViolationError
        bad_sell = Fill(
            order_id="O3",
            client_id="CLI-TEST",
            ticker="AAPL",
            side=OrderSide.SELL,
            requested_qty=200.0,
            filled_qty=200.0,
            exec_price=200.0,
            notional=40_000.0,
            slippage_cost=0.0,
            commission=4.0,
            day=1,
        )
        with self.assertRaises(InvariantViolationError):
            ledger.apply_fill(bad_sell)

    def test_zero_compliance_breaches_50_clients_504_days(self) -> None:
        assets = default_universe()
        clients = generate_clients(num_clients=50, assets=assets, seed=42)
        steps = MarketSimulator(assets=assets, days=504, seed=42).generate()
        res = PortfolioOrchestrator(assets=assets, clients=clients).run(steps)

        self.assertEqual(res.num_clients, 50)
        self.assertEqual(res.num_days, 504)
        self.assertEqual(res.compliance_breaches_eod, 0)
        self.assertEqual(res.unsuitable_trades, 0)

        final_prices = steps[-1].prices
        for c in clients:
            ledger = res.ledgers[c.client_id]
            self.assertGreaterEqual(ledger.cash, Decimal("0.00"))
            for qty in ledger.positions.values():
                self.assertGreaterEqual(qty, Decimal("0.0000"))
            # Exact NAV conservation check
            expected_nav = ledger.cash + sum(
                qty * Decimal(str(final_prices[t])) for t, qty in ledger.positions.items()
            )
            self.assertAlmostEqual(float(ledger.nav(final_prices)), float(expected_nav), places=2)

    def test_deterministic_reproducibility(self) -> None:
        assets = default_universe()
        c1 = generate_clients(num_clients=15, assets=assets, seed=99)
        c2 = generate_clients(num_clients=15, assets=assets, seed=99)
        s1 = MarketSimulator(assets=assets, days=120, seed=99).generate()
        s2 = MarketSimulator(assets=assets, days=120, seed=99).generate()

        r1 = PortfolioOrchestrator(assets=assets, clients=c1).run(s1)
        r2 = PortfolioOrchestrator(assets=assets, clients=c2).run(s2)

        self.assertEqual(r1.total_aum_end, r2.total_aum_end)
        self.assertEqual(r1.total_fills, r2.total_fills)


if __name__ == "__main__":
    unittest.main()
