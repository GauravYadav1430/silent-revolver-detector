"""Simple Pydantic schemas for Project 2: Credit Default Early Warning API."""

from typing import List, Literal
from pydantic import BaseModel, Field


class DefaultPredictRequest(BaseModel):
    limit_bal: float = Field(..., gt=0, description="Assigned credit limit", examples=[100000.0])
    bill_amt1: float = Field(..., description="Most recent monthly bill amount", examples=[23000.0])
    bill_amt6: float = Field(0.0, description="Bill amount 6 months ago (for trend)", examples=[10000.0])
    latest_delay: int = Field(0, ge=-2, le=8, description="Latest payment status PAY_0 (-2 to 8)", examples=[2])
    delayed_months_6m: int = Field(0, ge=0, le=6, description="How many of the last 6 months were delayed", examples=[4])
    max_delay_6m: int = Field(0, ge=0, le=8, description="Worst delay streak in last 6 months", examples=[2])
    avg_monthly_payment: float = Field(0.0, ge=0, description="Average monthly repayment over last 6 months", examples=[500.0])


class FeatureImpact(BaseModel):
    feature: str
    label: str
    raw_value: float
    log_odds_impact: float


class DefaultPredictResponse(BaseModel):
    utilization_pct: float
    prob_gradient_boosting: float
    prob_logistic_regression: float
    expected_loss: float
    risk_tier: Literal["CRITICAL", "HIGH", "MODERATE", "LOW"]
    persona_tag: str
    recommended_action: str
    feature_impacts: List[FeatureImpact]