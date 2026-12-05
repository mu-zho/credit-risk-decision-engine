"""Pydantic v2 request and response schemas for the Credit Risk Decision Engine API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ReasonCode(BaseModel):
    """Single SHAP-derived risk driver for an individual credit decision."""

    feature: str
    label: str
    feature_value: float | int | str | None
    shap_impact: float
    direction: Literal["increases_risk", "decreases_risk"]
    reason_text: str


class DecisionThresholds(BaseModel):
    """3-zone calibrated PD cutoffs."""

    approve_max_pd: float
    reject_min_pd: float


class PredictRequest(BaseModel):
    """Single applicant scoring request."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "applicant_id": 100002,
                "include_shap": True,
                "top_k": 5,
                "features": {
                    "CODE_GENDER": "M",
                    "FLAG_OWN_CAR": "N",
                    "AMT_INCOME_TOTAL": 202500.0,
                    "AMT_CREDIT": 406597.5,
                    "AMT_ANNUITY": 24700.5,
                    "AMT_GOODS_PRICE": 351000.0,
                    "DAYS_BIRTH": -9461,
                    "DAYS_EMPLOYED": -637,
                    "EXT_SOURCE_1": 0.083037,
                    "EXT_SOURCE_2": 0.262949,
                    "EXT_SOURCE_3": 0.139376,
                    "inst_late_rate": 0.0,
                    "bureau_active_count": 2,
                },
            }
        }
    )

    applicant_id: int | str | None = None
    features: dict[str, float | int | str | None]
    include_shap: bool = True
    top_k: int | None = Field(default=None, ge=1, le=20)


class BatchPredictRequest(BaseModel):
    """Batch applicant scoring request."""

    applications: list[PredictRequest] = Field(..., min_length=1)
    include_shap: bool = True


class PredictResponse(BaseModel):
    """Audit-ready credit scoring response with calibrated PD and SHAP reason codes."""

    applicant_id: int | str | None
    model_name: str
    raw_pd: float
    calibrated_pd: float
    decision: Literal["AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_REJECT"]
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    expected_profit: float
    thresholds: DecisionThresholds
    reason_codes: list[ReasonCode]


class HealthResponse(BaseModel):
    """Service health and loaded-model status."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    n_features: int = 0
    thresholds: DecisionThresholds | None = None


class ModelInfoResponse(BaseModel):
    """Active champion model metadata, cost matrix, and CV evaluation summary."""

    champion_model: str
    n_features: int
    thresholds: DecisionThresholds
    cost_matrix: dict[str, float]
    training_metrics: dict[str, Any] | None = None
