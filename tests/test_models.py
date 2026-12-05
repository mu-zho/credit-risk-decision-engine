"""Unit tests for probability calibration, cost-matrix decision engine, and CV training."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.config import load_config
from src.models.decision_engine import (
    CreditDecisionEngine,
    ProbabilityCalibrator,
    optimize_decision_thresholds,
    simulate_portfolio_pnl,
)
from src.models.train import run_training_pipeline


def test_probability_calibrator_bounds_and_modes() -> None:
    """Both isotonic and sigmoid calibrators must return finite probabilities in [0, 1]."""
    rng = np.random.default_rng(42)
    raw = np.linspace(0.05, 0.95, 100)
    y = (rng.random(100) < raw).astype(np.int64)

    for method in ("isotonic", "sigmoid"):
        cal = ProbabilityCalibrator(method=method).fit(raw, y)
        preds = cal.predict(np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
        assert preds.shape == (5,)
        assert np.all(np.isfinite(preds))
        assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_simulate_portfolio_pnl_exact_math() -> None:
    """Verify exact 3-zone P&L, default loss, review cost, and opportunity cost math."""
    cfg = load_config("configs/config.yaml")
    y_true = np.array([0, 1, 0, 0], dtype=np.int64)
    pd_scores = np.array([0.05, 0.08, 0.20, 0.40], dtype=np.float64)

    res = simulate_portfolio_pnl(
        y_true=y_true,
        pd_scores=pd_scores,
        cost_matrix=cfg.business_cost_matrix,
        approve_max_pd=0.10,
        reject_min_pd=0.30,
        manual_review_default_catch_rate=0.70,
        manual_review_good_approve_rate=0.85,
    )

    assert res["n_approve"] == 2
    assert res["n_manual_review"] == 1
    assert res["n_reject"] == 1
    assert res["approved_default_rate"] == pytest.approx(0.5)
    assert res["total_default_loss"] == pytest.approx(8500.0)
    assert res["total_review_cost"] == pytest.approx(25.0)
    assert res["opportunity_cost"] == pytest.approx(1500.0)
    assert res["net_profit"] == pytest.approx(-5750.0)


def test_optimize_decision_thresholds_constraints_and_lift() -> None:
    """Optimized 3-zone thresholds must obey manual review cap and beat or match naive 0.50."""
    cfg = load_config("configs/config.yaml")
    rng = np.random.default_rng(7)
    pds = rng.beta(1.2, 8.0, size=500)
    y = (rng.random(500) < pds).astype(np.int64)

    opt = optimize_decision_thresholds(
        y_true=y,
        pd_scores=pds,
        cost_matrix=cfg.business_cost_matrix,
        max_manual_review_rate=0.25,
    )

    assert opt["best_approve_max_pd"] <= opt["best_reject_min_pd"]
    assert opt["best_metrics"]["manual_review_rate"] <= 0.25
    assert float(opt["best_metrics"]["net_profit"]) >= float(
        opt["baselines"]["naive_050"]["net_profit"]
    )
    assert float(opt["best_metrics"]["net_profit"]) >= float(
        opt["baselines"]["approve_all"]["net_profit"]
    )


def test_credit_decision_engine_scoring_and_shap_reason_codes() -> None:
    """CreditDecisionEngine must align unseen categories and return JSON-safe SHAP codes."""
    cfg = load_config("configs/config.yaml")
    rng = np.random.default_rng(123)
    n = 60
    X = pd.DataFrame(
        {
            "EXT_SOURCE_MEAN": rng.uniform(0.1, 0.9, size=n).astype(np.float32),
            "CREDIT_TO_INCOME_RATIO": rng.uniform(0.5, 6.0, size=n).astype(np.float32),
            "NAME_INCOME_TYPE": pd.Categorical(
                rng.choice(["Working", "Pensioner"], size=n),
                categories=["Pensioner", "Working"],
            ),
        }
    )
    y = ((X["EXT_SOURCE_MEAN"] < 0.45) & (X["CREDIT_TO_INCOME_RATIO"] > 2.5)).astype(np.int64).to_numpy()

    model = lgb.LGBMClassifier(n_estimators=15, min_child_samples=5, random_state=42, verbose=-1)
    model.fit(X, y)

    raw = model.predict_proba(X)[:, 1]
    cal = ProbabilityCalibrator("isotonic").fit(raw, y)

    engine = CreditDecisionEngine(
        model=model,
        calibrator=cal,
        feature_names=["EXT_SOURCE_MEAN", "CREDIT_TO_INCOME_RATIO", "NAME_INCOME_TYPE"],
        categorical_categories={"NAME_INCOME_TYPE": ["Pensioner", "Working"]},
        approve_max_pd=0.08,
        reject_min_pd=0.25,
        top_k_reason_codes=3,
        cost_matrix=cfg.business_cost_matrix,
        model_name="lightgbm",
    )

    # Deliberately pass shuffled column order and an unseen category "UNKNOWN_CAT".
    infer_df = pd.DataFrame(
        {
            "NAME_INCOME_TYPE": ["Working", "UNKNOWN_CAT", None],
            "CREDIT_TO_INCOME_RATIO": [1.2, 5.1, 3.0],
            "EXT_SOURCE_MEAN": [0.85, 0.15, np.nan],
        }
    )

    results = engine.score_applications(infer_df, include_shap=True)
    assert len(results) == 3
    serialized = json.dumps(results)
    assert isinstance(serialized, str)

    for item in results:
        assert item["decision"] in {"AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_REJECT"}
        assert item["risk_band"] in {"LOW", "MEDIUM", "HIGH"}
        assert 0.0 <= item["calibrated_pd"] <= 1.0
        assert len(item["reason_codes"]) == 3
        for rc in item["reason_codes"]:
            assert rc["direction"] in {"increases_risk", "decreases_risk"}
            assert isinstance(rc["reason_text"], str) and rc["reason_text"]


def test_run_training_pipeline_end_to_end(tmp_path: Path) -> None:
    """Train LightGBM & XGBoost on synthetic features, persist artifacts, and reload engine."""
    cfg = load_config("configs/config.yaml")
    cfg.paths.model_dir = tmp_path / "models"
    cfg.training.n_splits = 3

    rng = np.random.default_rng(99)
    n = 120
    ext = rng.uniform(0.05, 0.95, size=n)
    dti = rng.uniform(0.5, 5.0, size=n)
    bureau_dpd = rng.integers(0, 5, size=n)
    logits = -2.2 + 2.8 * (0.5 - ext) + 0.35 * (dti - 2.5) + 0.25 * bureau_dpd
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(np.int64)
    # Guarantee enough positive cases for 3-fold stratified CV.
    if np.sum(y) < 12:
        y[:12] = 1

    feat_df = pl.DataFrame(
        {
            "SK_ID_CURR": list(range(1000, 1000 + n)),
            "TARGET": y.tolist(),
            "EXT_SOURCE_MEAN": ext.tolist(),
            "CREDIT_TO_INCOME_RATIO": dti.tolist(),
            "bureau_bb_dpd_last_12m_sum": bureau_dpd.tolist(),
            "CODE_GENDER": rng.choice(["F", "M"], size=n).tolist(),
        }
    )
    feat_path = tmp_path / "train_features.parquet"
    feat_df.write_parquet(feat_path)

    mlflow_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve().as_posix()}"
    summary = run_training_pipeline(
        config=cfg,
        features_path=feat_path,
        models_to_train=("lightgbm", "xgboost"),
        n_trials=0,
        tracking_uri=mlflow_uri,
    )

    assert summary["champion_model"] in {"lightgbm", "xgboost"}
    for key in ("engine_path", "metrics_path", "importance_path", "reference_path"):
        assert Path(summary[key]).is_file()

    reloaded: CreditDecisionEngine = joblib.load(summary["engine_path"])
    sample = feat_df.drop(["SK_ID_CURR", "TARGET"]).head(3).to_pandas()
    scored = reloaded.score_applications(sample, include_shap=True)
    assert len(scored) == 3
    assert len(scored[0]["reason_codes"]) == min(cfg.decision_policy.top_k_reason_codes, 4)
