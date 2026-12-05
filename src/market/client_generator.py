from __future__ import annotations

from typing import List
import numpy as np

from src.domain.models import Asset, ClientMandate, RiskProfile


PROFILE_TEMPLATES = {
    RiskProfile.CONSERVATIVE: dict(
        risk_score=(1, 3),
        max_single=(0.10, 0.14),
        max_sector=(0.30, 0.45),
        min_cash=(0.05, 0.10),
        max_vol=(0.075, 0.10),
        max_dd=(0.08, 0.12),
        max_turnover=(0.15, 0.25),
        esg=[],
        tax=False,
    ),
    RiskProfile.BALANCED: dict(
        risk_score=(4, 6),
        max_single=(0.12, 0.18),
        max_sector=(0.35, 0.45),
        min_cash=(0.03, 0.06),
        max_vol=(0.11, 0.14),
        max_dd=(0.14, 0.18),
        max_turnover=(0.20, 0.30),
        esg=[],
        tax=False,
    ),
    RiskProfile.GROWTH: dict(
        risk_score=(6, 8),
        max_single=(0.15, 0.22),
        max_sector=(0.40, 0.50),
        min_cash=(0.02, 0.05),
        max_vol=(0.15, 0.19),
        max_dd=(0.20, 0.26),
        max_turnover=(0.25, 0.35),
        esg=[],
        tax=False,
    ),
    RiskProfile.AGGRESSIVE: dict(
        risk_score=(8, 10),
        max_single=(0.18, 0.25),
        max_sector=(0.45, 0.55),
        min_cash=(0.02, 0.04),
        max_vol=(0.20, 0.26),
        max_dd=(0.26, 0.35),
        max_turnover=(0.30, 0.45),
        esg=[],
        tax=False,
    ),
    RiskProfile.ESG_ENDOWMENT: dict(
        risk_score=(5, 7),
        max_single=(0.12, 0.16),
        max_sector=(0.35, 0.45),
        min_cash=(0.03, 0.06),
        max_vol=(0.12, 0.16),
        max_dd=(0.15, 0.20),
        max_turnover=(0.20, 0.30),
        esg=["fossil_fuels", "weapons", "tobacco"],
        tax=False,
    ),
    RiskProfile.TAX_HNW: dict(
        risk_score=(5, 8),
        max_single=(0.14, 0.20),
        max_sector=(0.35, 0.48),
        min_cash=(0.03, 0.05),
        max_vol=(0.13, 0.18),
        max_dd=(0.16, 0.22),
        max_turnover=(0.18, 0.28),
        esg=[],
        tax=True,
    ),
    RiskProfile.CORPORATE_TREASURY: dict(
        risk_score=(1, 2),
        max_single=(0.15, 0.20),
        max_sector=(0.45, 0.65),
        min_cash=(0.10, 0.20),
        max_vol=(0.055, 0.08),
        max_dd=(0.05, 0.08),
        max_turnover=(0.15, 0.25),
        esg=["tobacco", "weapons"],
        tax=False,
    ),
}


def generate_clients(
    num_clients: int = 50,
    assets: List[Asset] | None = None,
    seed: int = 42,
) -> List[ClientMandate]:
    """Generate `num_clients` distinct heterogeneous client mandates."""
    rng = np.random.default_rng(seed)
    profiles = list(RiskProfile)
    equity_tickers = [a.ticker for a in (assets or []) if a.asset_class == "Equity"]

    clients: List[ClientMandate] = []
    for i in range(num_clients):
        profile = profiles[i % len(profiles)]
        tpl = PROFILE_TEMPLATES[profile]

        # Varied initial AUM from $250k to $25M
        initial_cash = float(np.round(rng.uniform(250_000.0, 25_000_000.0), -3))
        risk_score = int(rng.integers(tpl["risk_score"][0], tpl["risk_score"][1] + 1))

        # Assign 0 to 2 client-specific restricted tickers (e.g., employer stock or conflict of interest)
        restricted: List[str] = []
        if equity_tickers and rng.random() < 0.55:
            k = int(rng.integers(1, 3))
            restricted = list(rng.choice(equity_tickers, size=min(k, len(equity_tickers)), replace=False))

        clients.append(
            ClientMandate(
                client_id=f"CLI-{i + 1:03d}",
                name=f"Client {i + 1:03d} ({profile.value})",
                risk_profile=profile,
                risk_score=risk_score,
                initial_cash=initial_cash,
                max_single_weight=float(round(rng.uniform(*tpl["max_single"]), 3)),
                max_sector_weight=float(round(rng.uniform(*tpl["max_sector"]), 3)),
                min_cash_weight=float(round(rng.uniform(*tpl["min_cash"]), 3)),
                max_annual_vol=float(round(rng.uniform(*tpl["max_vol"]), 3)),
                max_drawdown_limit=float(round(rng.uniform(*tpl["max_dd"]), 3)),
                max_daily_turnover=float(round(rng.uniform(*tpl["max_turnover"]), 3)),
                restricted_tickers=restricted,
                excluded_esg_tags=list(tpl["esg"]),
                tax_sensitive=bool(tpl["tax"]),
                drift_band=float(round(rng.uniform(0.012, 0.025), 3)),
            )
        )
    return clients
