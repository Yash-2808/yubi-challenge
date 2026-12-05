from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class RegimeState(str, Enum):
    BULL = "BULL"
    NEUTRAL = "NEUTRAL"
    STRESS = "STRESS"
    CRISIS = "CRISIS"


class RiskProfile(str, Enum):
    CONSERVATIVE = "CONSERVATIVE"
    BALANCED = "BALANCED"
    GROWTH = "GROWTH"
    AGGRESSIVE = "AGGRESSIVE"
    ESG_ENDOWMENT = "ESG_ENDOWMENT"
    TAX_HNW = "TAX_HNW"
    CORPORATE_TREASURY = "CORPORATE_TREASURY"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class ComplianceStatus(str, Enum):
    APPROVED = "APPROVED"
    VETOED_AND_PROJECTED = "VETOED_AND_PROJECTED"
    PASSIVE_REMEDIATION = "PASSIVE_REMEDIATION"
    REJECTED = "REJECTED"


class Asset(BaseModel):
    ticker: str
    name: str
    sector: str
    asset_class: str  # Equity, FixedIncome, Commodity, RealEstate
    esg_tags: List[str] = Field(default_factory=list)
    annual_return: float
    annual_vol: float
    avg_daily_volume_usd: float
    dividend_yield: float = 0.0
    initial_price: float = 100.0


class ClientMandate(BaseModel):
    client_id: str
    name: str
    risk_profile: RiskProfile
    risk_score: int = Field(ge=1, le=10)
    initial_cash: float = Field(gt=0.0)
    max_single_weight: float = Field(gt=0.0, le=1.0)
    max_sector_weight: float = Field(gt=0.0, le=1.0)
    min_cash_weight: float = Field(ge=0.0, lt=1.0)
    max_annual_vol: float = Field(gt=0.0, le=1.0)
    max_drawdown_limit: float = Field(gt=0.0, le=1.0)
    max_daily_turnover: float = Field(gt=0.0, le=1.0)
    restricted_tickers: List[str] = Field(default_factory=list)
    excluded_esg_tags: List[str] = Field(default_factory=list)
    tax_sensitive: bool = False
    drift_band: float = Field(default=0.015, ge=0.0, le=0.25)

    @model_validator(mode="after")
    def validate_bounds(self) -> "ClientMandate":
        if self.min_cash_weight >= 0.95:
            raise ValueError("min_cash_weight must be < 0.95")
        if self.max_single_weight > self.max_sector_weight:
            raise ValueError("max_single_weight cannot exceed max_sector_weight")
        return self


class Order(BaseModel):
    order_id: str
    client_id: str
    ticker: str
    side: OrderSide
    quantity: float = Field(gt=0.0)
    ref_price: float = Field(gt=0.0)
    reason: str = "REBALANCE"
    day: int = Field(ge=0)


class Fill(BaseModel):
    order_id: str
    client_id: str
    ticker: str
    side: OrderSide
    requested_qty: float
    filled_qty: float
    exec_price: float
    notional: float
    slippage_cost: float
    commission: float
    day: int


class ComplianceViolation(BaseModel):
    rule_id: str
    description: str
    ticker_or_sector: str
    observed_value: float
    limit_value: float


class ComplianceVerdict(BaseModel):
    approved: bool
    status: ComplianceStatus
    violations: List[ComplianceViolation] = Field(default_factory=list)
    approved_orders: List[Order] = Field(default_factory=list)
    target_weights_after: Dict[str, float] = Field(default_factory=dict)
