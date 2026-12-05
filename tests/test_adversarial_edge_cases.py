from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.agents.compliance_agent import ComplianceGatekeeperAgent
from src.agents.suitability_agent import SuitabilityAgent
from src.domain.ledger import ClientLedger
from src.domain.models import ClientMandate, ComplianceStatus, Order, OrderSide, RiskProfile
from src.engine.orchestrator import PortfolioOrchestrator
from src.market.client_generator import generate_clients
from src.market.simulator import MarketSimulator
from src.market.universe import default_universe


class TestAdversarialAndEdgeCases(unittest.TestCase):
    def test_malicious_alpha_proposal_vetoed(self) -> None:
        assets = default_universe()
        suitability = SuitabilityAgent(assets)
        gatekeeper = ComplianceGatekeeperAgent(assets)

        mandate = ClientMandate(
            client_id="CLI-ESG",
            name="Strict ESG Endowment",
            risk_profile=RiskProfile.ESG_ENDOWMENT,
            risk_score=5,
            initial_cash=1_000_000.0,
            max_single_weight=0.15,
            max_sector_weight=0.35,
            min_cash_weight=0.05,
            max_annual_vol=0.14,
            max_drawdown_limit=0.18,
            max_daily_turnover=0.30,
            restricted_tickers=["MSFT"],
            excluded_esg_tags=["fossil_fuels", "weapons", "tobacco"],
        )
        ledger = ClientLedger(mandate.client_id, mandate.initial_cash)
        ledger.last_tlh_sell_day["NVDA"] = 10  # Active 30-day wash-sale window
        prices = {a.ticker: a.initial_price for a in assets}
        cov_ann = np.diag([a.annual_vol ** 2 for a in assets])
        eff = suitability.assess(mandate, ledger, prices, regime_risk_multiplier=1.0)

        malicious_orders = [
            # 1. ESG violation (fossil_fuels)
            Order(order_id="BAD1", client_id="CLI-ESG", ticker="XOM", side=OrderSide.BUY, quantity=500.0, ref_price=prices["XOM"], day=15),
            # 2. Restricted ticker violation
            Order(order_id="BAD2", client_id="CLI-ESG", ticker="MSFT", side=OrderSide.BUY, quantity=500.0, ref_price=prices["MSFT"], day=15),
            # 3. Wash-sale violation
            Order(order_id="BAD3", client_id="CLI-ESG", ticker="NVDA", side=OrderSide.BUY, quantity=500.0, ref_price=prices["NVDA"], day=15),
            # 4. Single-name concentration + cash floor violation (80% in AAPL)
            Order(order_id="BAD4", client_id="CLI-ESG", ticker="AAPL", side=OrderSide.BUY, quantity=4300.0, ref_price=prices["AAPL"], day=15),
            # 5. Short-sale attempt on unheld ticker
            Order(order_id="BAD5", client_id="CLI-ESG", ticker="JPM", side=OrderSide.SELL, quantity=100.0, ref_price=prices["JPM"], day=15),
        ]

        verdict = gatekeeper.validate_and_gate_orders(
            eff=eff,
            ledger=ledger,
            proposed_orders=malicious_orders,
            prices=prices,
            cov_ann=cov_ann,
            day=15,
        )
        self.assertEqual(verdict.status, ComplianceStatus.VETOED_AND_PROJECTED)

        approved_tickers = {o.ticker for o in verdict.approved_orders}
        self.assertNotIn("XOM", approved_tickers)
        self.assertNotIn("MSFT", approved_tickers)
        self.assertNotIn("NVDA", approved_tickers)
        self.assertNotIn("JPM", approved_tickers)

        # Post-trade weights must pass full audit with zero violations
        w_post = np.array([verdict.target_weights_after.get(a.ticker, 0.0) for a in assets])
        cash_w = 1.0 - float(w_post.sum())
        viols = gatekeeper.audit_weights(
            mandate, eff.eligible_mask, w_post, cash_w, cov_ann,
            max_vol_limit=eff.effective_max_vol, min_cash_limit=eff.effective_min_cash
        )
        self.assertEqual(len(viols), 0)

    def test_adversarial_market_flash_crash_and_surge_remediation(self) -> None:
        assets = default_universe()
        clients = generate_clients(num_clients=50, assets=assets, seed=7)
        steps = MarketSimulator(assets=assets, days=504, seed=7, adversarial=True).generate()

        res = PortfolioOrchestrator(assets=assets, clients=clients).run(steps)
        self.assertEqual(res.compliance_breaches_eod, 0)
        self.assertEqual(res.unsuitable_trades, 0)
        self.assertGreater(res.passive_remediations, 0)

    def test_out_of_sample_external_csv_generalization(self) -> None:
        assets = default_universe()
        rng = np.random.default_rng(1234)
        rows = {}
        for a in assets:
            rets = rng.normal(0.0002, 0.015, size=100)
            rows[a.ticker] = a.initial_price * np.cumprod(1.0 + rets)
        df = pd.DataFrame(rows)

        clients = generate_clients(num_clients=20, assets=assets, seed=1234)
        steps = MarketSimulator(assets=assets, days=99, external_prices_df=df).generate()
        res = PortfolioOrchestrator(assets=assets, clients=clients).run(steps)

        self.assertEqual(res.compliance_breaches_eod, 0)
        self.assertEqual(res.unsuitable_trades, 0)


if __name__ == "__main__":
    unittest.main()
