"""FastAPI serving layer for real-time and batch credit risk scoring."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import (
    BatchPredictRequest,
    DecisionThresholds,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from src.config import AppConfig, load_config
from src.models.decision_engine import CreditDecisionEngine

logger = logging.getLogger(__name__)


def _as_float(val: Any) -> float | None:
    """Safely convert numeric values to finite float, returning None otherwise."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(num) or math.isinf(num)) else num


def enrich_request_features(
    raw_features: dict[str, Any],
    anomaly_days_employed: int = 365243,
) -> dict[str, Any]:
    """Derive missing application-level ratios cleanly for online inference."""
    feat = dict(raw_features)

    days_employed = _as_float(feat.get("DAYS_EMPLOYED"))
    if days_employed is not None and days_employed == float(anomaly_days_employed):
        feat.setdefault("DAYS_EMPLOYED_ANOM", 1)
        feat["DAYS_EMPLOYED"] = None
        days_employed = None
    elif days_employed is not None:
        feat.setdefault("DAYS_EMPLOYED_ANOM", 0)

    days_birth = _as_float(feat.get("DAYS_BIRTH"))
    if days_birth is not None and "AGE_YEARS" not in feat:
        feat["AGE_YEARS"] = -days_birth / 365.25
    if days_employed is not None and "EMPLOYED_YEARS" not in feat:
        feat["EMPLOYED_YEARS"] = -days_employed / 365.25
    if days_employed is not None and days_birth not in (None, 0.0) and "EMPLOYED_TO_AGE_RATIO" not in feat:
        feat["EMPLOYED_TO_AGE_RATIO"] = days_employed / days_birth

    income = _as_float(feat.get("AMT_INCOME_TOTAL"))
    credit = _as_float(feat.get("AMT_CREDIT"))
    annuity = _as_float(feat.get("AMT_ANNUITY"))
    goods = _as_float(feat.get("AMT_GOODS_PRICE"))
    fam_members = _as_float(feat.get("CNT_FAM_MEMBERS"))
    children = _as_float(feat.get("CNT_CHILDREN"))

    if credit is not None and income not in (None, 0.0) and "CREDIT_TO_INCOME_RATIO" not in feat:
        feat["CREDIT_TO_INCOME_RATIO"] = credit / income
    if annuity is not None and income not in (None, 0.0) and "ANNUITY_TO_INCOME_RATIO" not in feat:
        feat["ANNUITY_TO_INCOME_RATIO"] = annuity / income
    if annuity is not None and credit not in (None, 0.0) and "CREDIT_TERM" not in feat:
        feat["CREDIT_TERM"] = annuity / credit
    if goods is not None and credit not in (None, 0.0) and "GOODS_TO_CREDIT_RATIO" not in feat:
        feat["GOODS_TO_CREDIT_RATIO"] = goods / credit
    if income is not None and fam_members not in (None, 0.0) and "INCOME_PER_FAMILY_MEMBER" not in feat:
        feat["INCOME_PER_FAMILY_MEMBER"] = income / fam_members
    if children is not None and fam_members not in (None, 0.0) and "CHILDREN_RATIO" not in feat:
        feat["CHILDREN_RATIO"] = children / fam_members

    ext_vals = [
        v
        for v in (
            _as_float(feat.get("EXT_SOURCE_1")),
            _as_float(feat.get("EXT_SOURCE_2")),
            _as_float(feat.get("EXT_SOURCE_3")),
        )
        if v is not None
    ]
    if ext_vals:
        mean_val = sum(ext_vals) / len(ext_vals)
        feat.setdefault("EXT_SOURCE_MEAN", mean_val)
        feat.setdefault("EXT_SOURCE_MIN", min(ext_vals))
        feat.setdefault("EXT_SOURCE_MAX", max(ext_vals))
        feat.setdefault("EXT_SOURCE_NON_NULL_COUNT", len(ext_vals))
        if len(ext_vals) >= 2 and "EXT_SOURCE_STD" not in feat:
            var = sum((x - mean_val) ** 2 for x in ext_vals) / (len(ext_vals) - 1)
            feat["EXT_SOURCE_STD"] = math.sqrt(var)

    ext1 = _as_float(feat.get("EXT_SOURCE_1"))
    ext2 = _as_float(feat.get("EXT_SOURCE_2"))
    ext3 = _as_float(feat.get("EXT_SOURCE_3"))
    if ext1 is not None and ext2 is not None and "EXT_SOURCE_1_X_2" not in feat:
        feat["EXT_SOURCE_1_X_2"] = ext1 * ext2
    if ext2 is not None and ext3 is not None and "EXT_SOURCE_2_X_3" not in feat:
        feat["EXT_SOURCE_2_X_3"] = ext2 * ext3
    if ext1 is not None and ext3 is not None and "EXT_SOURCE_1_X_3" not in feat:
        feat["EXT_SOURCE_1_X_3"] = ext1 * ext3

    return feat


def _require_engine(request: Request) -> CreditDecisionEngine:
    """Fetch loaded CreditDecisionEngine from app state or raise HTTP 503."""
    engine: CreditDecisionEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Credit decision engine model artifacts are not loaded.",
        )
    return engine


def create_app(
    engine: CreditDecisionEngine | None = None,
    config_path: str | Path = "configs/config.yaml",
    load_from_disk: bool = True,
) -> FastAPI:
    """Create FastAPI application with lifespan model loading."""
    cfg: AppConfig = load_config(config_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.config = cfg
        application.state.training_metrics = None

        if engine is not None:
            application.state.engine = engine
        elif load_from_disk:
            try:
                application.state.engine = CreditDecisionEngine.load_from_dir(cfg.paths.model_dir)
                logger.info("Loaded CreditDecisionEngine from %s", cfg.paths.model_dir)
            except FileNotFoundError:
                application.state.engine = None
                logger.warning("Model artifacts not found in %s; starting degraded.", cfg.paths.model_dir)
        else:
            application.state.engine = None

        metrics_path = Path(cfg.paths.model_dir) / "training_metrics.json"
        if metrics_path.is_file():
            with metrics_path.open("r", encoding="utf-8") as fh:
                application.state.training_metrics = json.load(fh)

        yield

    application = FastAPI(
        title="Credit Risk Decision Engine API",
        description=(
            "Audit-ready Credit Risk Scoring, Cost-Sensitive Policy Routing, "
            "and SHAP Reason Code API."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request) -> HealthResponse:
        loaded_engine: CreditDecisionEngine | None = getattr(request.app.state, "engine", None)
        if loaded_engine is None:
            return HealthResponse(status="degraded", model_loaded=False)
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=loaded_engine.model_name,
            n_features=len(loaded_engine.feature_names),
            thresholds=DecisionThresholds(
                approve_max_pd=loaded_engine.approve_max_pd,
                reject_min_pd=loaded_engine.reject_min_pd,
            ),
        )

    @application.get("/model-info", response_model=ModelInfoResponse, tags=["System"])
    def model_info(request: Request) -> ModelInfoResponse:
        loaded_engine = _require_engine(request)
        return ModelInfoResponse(
            champion_model=loaded_engine.model_name,
            n_features=len(loaded_engine.feature_names),
            thresholds=DecisionThresholds(
                approve_max_pd=loaded_engine.approve_max_pd,
                reject_min_pd=loaded_engine.reject_min_pd,
            ),
            cost_matrix=loaded_engine.cost_matrix.model_dump(),
            training_metrics=getattr(request.app.state, "training_metrics", None),
        )

    @application.post("/predict", response_model=PredictResponse, tags=["Scoring"])
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        loaded_engine = _require_engine(request)
        enriched = enrich_request_features(
            payload.features,
            anomaly_days_employed=cfg.data.anomaly_days_employed,
        )
        df = pd.DataFrame([enriched])
        scored = loaded_engine.score_applications(
            df,
            include_shap=payload.include_shap,
            top_k=payload.top_k,
        )[0]
        return PredictResponse(
            applicant_id=payload.applicant_id,
            model_name=loaded_engine.model_name,
            **scored,
        )

    @application.post("/predict/batch", response_model=list[PredictResponse], tags=["Scoring"])
    def predict_batch(payload: BatchPredictRequest, request: Request) -> list[PredictResponse]:
        loaded_engine = _require_engine(request)
        rows = [
            enrich_request_features(
                app_req.features,
                anomaly_days_employed=cfg.data.anomaly_days_employed,
            )
            for app_req in payload.applications
        ]
        df = pd.DataFrame(rows)
        scored_list = loaded_engine.score_applications(df, include_shap=payload.include_shap)
        return [
            PredictResponse(
                applicant_id=app_req.applicant_id,
                model_name=loaded_engine.model_name,
                **scored,
            )
            for app_req, scored in zip(payload.applications, scored_list, strict=True)
        ]

    return application


app = create_app()
