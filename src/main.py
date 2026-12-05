from __future__ import annotations

import argparse
import pandas as pd

from src.engine.orchestrator import PortfolioOrchestrator
from src.market.client_generator import generate_clients
from src.market.simulator import MarketSimulator
from src.market.universe import default_universe
from src.reporting.dashboard import export_artifacts, render_terminal_dashboard


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Multi-Agent Portfolio Management System"
    )
    parser.add_argument("--clients", type=int, default=50, help="Number of client accounts (default: 50)")
    parser.add_argument("--days", type=int, default=504, help="Trading days horizon (default: 504 = 2 years)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--adversarial",
        action="store_true",
        help="Enable adversarial flash crashes, liquidity droughts, and sector shocks",
    )
    parser.add_argument(
        "--market-csv",
        type=str,
        default=None,
        help="Optional path to external out-of-sample price CSV (columns = tickers)",
    )
    parser.add_argument("--out-dir", type=str, default="outputs", help="Output directory for reports")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal dashboard")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    assets = default_universe()
    clients = generate_clients(num_clients=args.clients, assets=assets, seed=args.seed)

    ext_df = pd.read_csv(args.market_csv) if args.market_csv else None
    sim = MarketSimulator(
        assets=assets,
        days=args.days,
        seed=args.seed,
        adversarial=args.adversarial,
        external_prices_df=ext_df,
    )
    market_steps = sim.generate()

    orchestrator = PortfolioOrchestrator(assets=assets, clients=clients)
    result = orchestrator.run(market_steps)

    if not args.quiet:
        render_terminal_dashboard(result)

    out_path = export_artifacts(result, args.out_dir)
    if not args.quiet:
        print(f"\nArtifacts written to: {out_path.resolve()}")

    if result.compliance_breaches_eod > 0 or result.unsuitable_trades > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
