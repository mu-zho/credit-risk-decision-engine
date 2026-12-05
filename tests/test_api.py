"""Unit tests for FastAPI serving endpoints and portable model persistence."""

from __future__ import annotations

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import load_config
from src.models.decision_engine import CreditDecisionEngine, ProbabilityCalibrator


@pytest.fixture()
def sample_engine() -> CreditDecisionEngine:
    """Build a tiny in-memory CreditDecisionEngine with zero disk dependency."""
    cfg = load_config("configs/config.yaml")
    rng = np.random.default_rng(11)
    n = 50
    X = pd.DataFrame(
        {
            "EXT_SOURCE_MEAN": rng.uniform(0.1, 0.9, size=n).astype(np.float32),
            "CREDIT_TO_INCOME_RATIO": rng.uniform(0.5, 5.0, size=n).astype(np.float32),
            "AGE_YEARS": rng.uniform(22.0, 65.0, size=n).astype(np.float32),
            "DAYS_EMPLOYED_ANOM": rng.integers(0, 2, size=n).astype(np.float32),
            "CODE_GENDER": pd.Categorical(
                rng.choice(["F", "M"], size=n),
                categories=["F", "M"],
            ),
        }
    )
    y = ((X["EXT_SOURCE_MEAN"] < 0.45) & (X["CREDIT_TO_INCOME_RATIO"] > 2.0)).astype(np.int64)

    model = lgb.LGBMClassifier(n_estimators=12, min_child_samples=5, random_state=42, verbose=-1)
    model.fit(X, y)
    cal = ProbabilityCalibrator("isotonic").fit(model.predict_proba(X)[:, 1], y)

    return CreditDecisionEngine(
        model=model,
        calibrator=cal,
        feature_names=list(X.columns),
        categorical_categories={"CODE_GENDER": ["F", "M"]},
        approve_max_pd=0.08,
        reject_min_pd=0.25,
        top_k_reason_codes=3,
        cost_matrix=cfg.business_cost_matrix,
        model_name="lightgbm",
    )


def test_health_and_model_info(sample_engine: CreditDecisionEngine) -> None:
    """Verify /health and /model-info report active model metadata."""
    app = create_app(engine=sample_engine, load_from_disk=False)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["model_name"] == "lightgbm"
        assert health_data["n_features"] == 5

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 200
        info_data = info_resp.json()
        assert info_data["champion_model"] == "lightgbm"
        assert info_data["thresholds"] == {"approve_max_pd": 0.08, "reject_min_pd": 0.25}


def test_predict_single_with_shap_and_auto_enrichment(sample_engine: CreditDecisionEngine) -> None:
    """Verify /predict enriches raw fields and returns SHAP reason codes."""
    app = create_app(engine=sample_engine, load_from_disk=False)
    payload = {
        "applicant_id": 100002,
        "include_shap": True,
        "top_k": 3,
        "features": {
            "AMT_INCOME_TOTAL": 100000.0,
            "AMT_CREDIT": 300000.0,
            "DAYS_BIRTH": -14610,
            "DAYS_EMPLOYED": 365243,
            "EXT_SOURCE_1": 0.2,
            "EXT_SOURCE_2": 0.4,
            "CODE_GENDER": "M",
        },
    }
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["applicant_id"] == 100002
        assert body["decision"] in {"AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_REJECT"}
        assert 0.0 <= body["calibrated_pd"] <= 1.0
        assert len(body["reason_codes"]) == 3


def test_predict_batch(sample_engine: CreditDecisionEngine) -> None:
    """Verify /predict/batch scores multiple applicants in order."""
    app = create_app(engine=sample_engine, load_from_disk=False)
    payload = {
        "include_shap": False,
        "applications": [
            {"applicant_id": "A1", "features": {"EXT_SOURCE_MEAN": 0.85, "CODE_GENDER": "F"}},
            {"applicant_id": "A2", "features": {"EXT_SOURCE_MEAN": 0.15, "CODE_GENDER": "M"}},
        ],
    }
    with TestClient(app) as client:
        resp = client.post("/predict/batch", json=payload)
        assert resp.status_code == 200
        items = resp.json()
        assert len(items) == 2
        assert [i["applicant_id"] for i in items] == ["A1", "A2"]
        assert items[0]["reason_codes"] == []


def test_predict_returns_503_when_model_not_loaded() -> None:
    """Verify service starts degraded and returns HTTP 503 on /predict when unloaded."""
    app = create_app(engine=None, load_from_disk=False)
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        resp = client.post("/predict", json={"features": {"EXT_SOURCE_MEAN": 0.5}})
        assert resp.status_code == 503


def test_portable_xgboost_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Verify XGBoost JSON + metadata roundtrip produces identical predictions and SHAP codes."""
    cfg = load_config("configs/config.yaml")
    rng = np.random.default_rng(5)
    n = 40
    X = pd.DataFrame(
        {
            "EXT_SOURCE_MEAN": rng.uniform(0.1, 0.9, size=n).astype(np.float32),
            "CREDIT_TO_INCOME_RATIO": rng.uniform(1.0, 5.0, size=n).astype(np.float32),
            "CODE_GENDER": pd.Categorical(rng.choice(["F", "M"], size=n), categories=["F", "M"]),
        }
    )
    y = (X["EXT_SOURCE_MEAN"] < 0.5).astype(np.int64).to_numpy()

    model = xgb.XGBClassifier(
        n_estimators=10,
        max_depth=3,
        enable_categorical=True,
        tree_method="hist",
        eval_metric="auc",
        random_state=42,
    )
    model.fit(X, y)
    cal = ProbabilityCalibrator("isotonic").fit(model.predict_proba(X)[:, 1], y)

    engine = CreditDecisionEngine(
        model=model,
        calibrator=cal,
        feature_names=list(X.columns),
        categorical_categories={"CODE_GENDER": ["F", "M"]},
        approve_max_pd=0.08,
        reject_min_pd=0.25,
        top_k_reason_codes=3,
        cost_matrix=cfg.business_cost_matrix,
        model_name="xgboost",
    )

    model_dir = tmp_path / "models"
    engine.save_portable(model_dir)
    assert (model_dir / "xgboost_model.json").is_file()
    assert (model_dir / "engine_metadata.joblib").is_file()

    reloaded = CreditDecisionEngine.load_from_dir(model_dir)
    orig_res = engine.score_applications(X.head(3), include_shap=True)
    new_res = reloaded.score_applications(X.head(3), include_shap=True)
    assert [r["calibrated_pd"] for r in orig_res] == pytest.approx(
        [r["calibrated_pd"] for r in new_res]
    )
    assert len(new_res[0]["reason_codes"]) == 3


def test_decision_engine_caches_shap_explainer_and_pickles(
    sample_engine: CreditDecisionEngine,
    tmp_path: Path,
) -> None:
    """Verify lazy SHAP explainer reuse and clean pickle serialization without _explainer."""
    row = pd.DataFrame([{"EXT_SOURCE_MEAN": 0.6, "CODE_GENDER": "F"}])
    sample_engine.score_applications(row, include_shap=True)
    first_explainer = sample_engine._explainer
    assert first_explainer is not None

    sample_engine.score_applications(row, include_shap=True)
    assert sample_engine._explainer is first_explainer

    pkl_path = tmp_path / "cached_engine.joblib"
    joblib.dump(sample_engine, pkl_path)
    unpickled: CreditDecisionEngine = joblib.load(pkl_path)
    assert unpickled._explainer is None
    res = unpickled.score_applications(row, include_shap=True)
    assert len(res[0]["reason_codes"]) == 3
