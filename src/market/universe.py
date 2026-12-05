from __future__ import annotations

from typing import Dict, List
from src.domain.models import Asset


def default_universe() -> List[Asset]:
    """20-asset multi-asset investable universe with realistic sector, ESG, and liquidity metadata."""
    return [
        # Technology
        Asset(ticker="AAPL", name="Apple Inc.", sector="Technology", asset_class="Equity",
              annual_return=0.14, annual_vol=0.24, avg_daily_volume_usd=9_500_000_000, dividend_yield=0.005, initial_price=185.0),
        Asset(ticker="MSFT", name="Microsoft Corp.", sector="Technology", asset_class="Equity",
              annual_return=0.15, annual_vol=0.23, avg_daily_volume_usd=8_200_000_000, dividend_yield=0.007, initial_price=410.0),
        Asset(ticker="NVDA", name="NVIDIA Corp.", sector="Technology", asset_class="Equity",
              annual_return=0.22, annual_vol=0.42, avg_daily_volume_usd=18_000_000_000, dividend_yield=0.001, initial_price=125.0),
        # Financials
        Asset(ticker="JPM", name="JPMorgan Chase", sector="Financials", asset_class="Equity",
              annual_return=0.11, annual_vol=0.22, avg_daily_volume_usd=2_400_000_000, dividend_yield=0.023, initial_price=195.0),
        Asset(ticker="BLK", name="BlackRock Inc.", sector="Financials", asset_class="Equity",
              annual_return=0.12, annual_vol=0.25, avg_daily_volume_usd=750_000_000, dividend_yield=0.024, initial_price=820.0),
        # Healthcare
        Asset(ticker="JNJ", name="Johnson & Johnson", sector="Healthcare", asset_class="Equity",
              annual_return=0.08, annual_vol=0.16, avg_daily_volume_usd=1_200_000_000, dividend_yield=0.031, initial_price=155.0),
        Asset(ticker="UNH", name="UnitedHealth Group", sector="Healthcare", asset_class="Equity",
              annual_return=0.11, annual_vol=0.21, avg_daily_volume_usd=1_800_000_000, dividend_yield=0.015, initial_price=510.0),
        # Consumer & Tobacco
        Asset(ticker="PG", name="Procter & Gamble", sector="Consumer", asset_class="Equity",
              annual_return=0.085, annual_vol=0.15, avg_daily_volume_usd=1_100_000_000, dividend_yield=0.024, initial_price=165.0),
        Asset(ticker="PM", name="Philip Morris Intl", sector="Consumer", asset_class="Equity",
              esg_tags=["tobacco"], annual_return=0.09, annual_vol=0.19, avg_daily_volume_usd=650_000_000, dividend_yield=0.052, initial_price=105.0),
        # Energy (Fossil Fuels)
        Asset(ticker="XOM", name="Exxon Mobil", sector="Energy", asset_class="Equity",
              esg_tags=["fossil_fuels"], annual_return=0.095, annual_vol=0.26, avg_daily_volume_usd=2_100_000_000, dividend_yield=0.034, initial_price=112.0),
        Asset(ticker="CVX", name="Chevron Corp.", sector="Energy", asset_class="Equity",
              esg_tags=["fossil_fuels"], annual_return=0.09, annual_vol=0.25, avg_daily_volume_usd=1_500_000_000, dividend_yield=0.040, initial_price=152.0),
        # Industrials / Defense
        Asset(ticker="LMT", name="Lockheed Martin", sector="Industrials", asset_class="Equity",
              esg_tags=["weapons"], annual_return=0.10, annual_vol=0.20, avg_daily_volume_usd=680_000_000, dividend_yield=0.027, initial_price=465.0),
        Asset(ticker="CAT", name="Caterpillar Inc.", sector="Industrials", asset_class="Equity",
              annual_return=0.11, annual_vol=0.26, avg_daily_volume_usd=920_000_000, dividend_yield=0.016, initial_price=340.0),
        # Clean Energy / Utilities
        Asset(ticker="NEE", name="NextEra Energy", sector="Utilities", asset_class="Equity",
              annual_return=0.09, annual_vol=0.21, avg_daily_volume_usd=780_000_000, dividend_yield=0.028, initial_price=72.0),
        # Broad Fixed Income & Treasuries
        Asset(ticker="SHY", name="iShares 1-3Y Treasury", sector="FixedIncome", asset_class="FixedIncome",
              annual_return=0.042, annual_vol=0.025, avg_daily_volume_usd=2_500_000_000, dividend_yield=0.043, initial_price=82.0),
        Asset(ticker="IEF", name="iShares 7-10Y Treasury", sector="FixedIncome", asset_class="FixedIncome",
              annual_return=0.048, annual_vol=0.075, avg_daily_volume_usd=3_100_000_000, dividend_yield=0.038, initial_price=95.0),
        Asset(ticker="TLT", name="iShares 20+Y Treasury", sector="FixedIncome", asset_class="FixedIncome",
              annual_return=0.052, annual_vol=0.145, avg_daily_volume_usd=3_800_000_000, dividend_yield=0.039, initial_price=92.0),
        Asset(ticker="LQD", name="iShares IG Corporate Bond", sector="FixedIncome", asset_class="FixedIncome",
              annual_return=0.056, annual_vol=0.085, avg_daily_volume_usd=2_200_000_000, dividend_yield=0.046, initial_price=108.0),
        # Commodity & Real Estate Diversifiers
        Asset(ticker="GLD", name="SPDR Gold Shares", sector="Commodities", asset_class="Commodity",
              annual_return=0.065, annual_vol=0.15, avg_daily_volume_usd=1_700_000_000, dividend_yield=0.0, initial_price=215.0),
        Asset(ticker="VNQ", name="Vanguard Real Estate ETF", sector="RealEstate", asset_class="RealEstate",
              annual_return=0.08, annual_vol=0.19, avg_daily_volume_usd=620_000_000, dividend_yield=0.039, initial_price=86.0),
    ]


def build_base_correlation(assets: List[Asset]) -> List[List[float]]:
    """Construct a realistic positive-definite correlation matrix based on asset classes & sectors."""
    n = len(assets)
    corr = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                corr[i][j] = 1.0
            elif assets[i].sector == assets[j].sector:
                corr[i][j] = 0.68
            elif assets[i].asset_class == "Equity" and assets[j].asset_class == "Equity":
                corr[i][j] = 0.45
            elif assets[i].asset_class == "FixedIncome" and assets[j].asset_class == "FixedIncome":
                corr[i][j] = 0.72
            elif (assets[i].asset_class == "Equity" and assets[j].asset_class == "FixedIncome") or (
                assets[i].asset_class == "FixedIncome" and assets[j].asset_class == "Equity"
            ):
                corr[i][j] = -0.22
            elif assets[i].asset_class == "Commodity" or assets[j].asset_class == "Commodity":
                corr[i][j] = 0.08
            else:
                corr[i][j] = 0.35
    return corr
