from __future__ import annotations

import argparse
import functools
import http.server
import os
import threading
from pathlib import Path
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
    parser.add_argument("--serve", action="store_true", help="Serve outputs/dashboard.html on 0.0.0.0:$PORT")
    return parser.parse_args()


def _start_web_server(out_dir: Path, port: int) -> http.server.ThreadingHTTPServer:
    resolved_dir = out_dir.resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)

    class DashboardHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in ("/", ""):
                dash = resolved_dir / "dashboard.html"
                if dash.is_file():
                    self.path = "/dashboard.html"
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.end_headers()
                    self.wfile.write(
                        b"<html><head><meta http-equiv='refresh' content='3'></head>"
                        b"<body style='font-family:sans-serif;padding:40px;'>"
                        b"<h3>Running 50-client portfolio simulation...</h3></body></html>"
                    )
                    return
            super().do_GET()

        def log_message(self, format: str, *args: object) -> None:
            return

    handler = functools.partial(DashboardHandler, directory=str(resolved_dir))
    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"Serving dashboard on http://0.0.0.0:{port}/")
    return server


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    server = None
    if args.serve or os.environ.get("RENDER", "").lower() == "true":
        port = int(os.environ.get("PORT", "8080"))
        server = _start_web_server(out_dir, port)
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

    if server is not None:
        threading.Event().wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
