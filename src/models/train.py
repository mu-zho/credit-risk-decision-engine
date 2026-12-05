"""Stratified K-Fold training, calibration, Optuna tuning, and MLflow logging."""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import argparse
import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import AppConfig, load_config
from src.models.decision_engine import (
    CreditDecisionEngine,
    ProbabilityCalibrator,
    optimize_decision_thresholds,
)

logger = logging.getLogger(__name__)


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    n_total = len(y_true)
    if n_total == 0:
        return 0.0

    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(y_prob[mask]))
        avg_acc = float(np.mean(y_true[mask]))
        ece += (count / n_total) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute discrimination and probability calibration metrics for binary default risk."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    fpr, tpr, _ = roc_curve(y, p)
    ks_stat = float(np.max(np.abs(tpr - fpr)))

    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "brier_score": round(float(brier_score_loss(y, p)), 6),
        "log_loss": round(float(log_loss(y, p)), 6),
        "ks_statistic": round(ks_stat, 6),
        "ece": round(_expected_calibration_error(y, p, n_bins=10), 6),
    }


def prepare_feature_matrix(
    df: pl.DataFrame,
    id_col: str,
    target_col: str,
) -> tuple[pd.DataFrame, np.ndarray, list[str], dict[str, list[str]]]:
    """Convert engineered Polars DataFrame into typed pandas matrix and target array."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in feature matrix.")

    y = df[target_col].to_numpy().astype(np.int64)
    drop_cols = [c for c in (id_col, target_col) if c in df.columns]
    X_pl = df.drop(drop_cols)

    cat_types = {pl.String, pl.Utf8, pl.Categorical, pl.Enum}
    polars_cat_cols = [c for c, dt in X_pl.schema.items() if dt in cat_types]

    X = X_pl.to_pandas()
    categorical_categories: dict[str, list[str]] = {}
    feature_names = list(X.columns)

    for col in feature_names:
        is_cat = (
            col in polars_cat_cols
            or isinstance(X[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(X[col])
            or pd.api.types.is_string_dtype(X[col])
        )
        if is_cat:
            series = X[col].astype("object")
            series = series.where(series.isna(), series.astype(str))
            cats = sorted(series.dropna().unique().tolist())
            categorical_categories[col] = cats
            X[col] = pd.Categorical(series, categories=cats)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(np.float32)

    return X, y, feature_names, categorical_categories


def _has_nvidia_gpu() -> bool:
    """Return True if an NVIDIA GPU is available for XGBoost CUDA acceleration."""
    if not shutil.which("nvidia-smi"):
        return False
    res = subprocess.run(
        ["nvidia-smi", "-L"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def _default_model_params(
    model_type: str,
    y: np.ndarray,
    random_state: int,
) -> dict[str, Any]:
    """Return sensible class-imbalance-aware baseline hyperparameters."""
    pos_count = max(int(np.sum(y == 1)), 1)
    neg_count = max(int(np.sum(y == 0)), 1)
    scale_pos = round(neg_count / pos_count, 3)

    if model_type == "lightgbm":
        return {
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 1.0,
            "scale_pos_weight": scale_pos,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
    if model_type == "xgboost":
        return {
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "max_depth": 5,
            "min_child_weight": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 2.0,
            "scale_pos_weight": scale_pos,
            "tree_method": "hist",
            "device": "cuda" if _has_nvidia_gpu() else "cpu",
            "max_bin": 256,
            "enable_categorical": True,
            "eval_metric": "auc",
            "random_state": random_state,
            "n_jobs": -1,
        }
    raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'lightgbm' or 'xgboost'.")


def _extract_feature_importance(model: Any, model_type: str, feature_names: list[str]) -> list[dict[str, Any]]:
    """Extract Top-30 gain-based feature importances from a fitted LightGBM or XGBoost model."""
    if model_type == "lightgbm":
        gains = model.booster_.feature_importance(importance_type="gain")
        pairs = [
            {"feature": fname, "gain": round(float(g), 4)}
            for fname, g in zip(feature_names, gains, strict=True)
        ]
    elif model_type == "xgboost":
        score_map = model.get_booster().get_score(importance_type="gain")
        pairs = [
            {"feature": fname, "gain": round(float(score_map.get(fname, 0.0)), 4)}
            for fname in feature_names
        ]
    else:
        return []

    pairs.sort(key=lambda item: item["gain"], reverse=True)
    return pairs[:30]


def train_cv_model(
    X: pd.DataFrame,
    y: np.ndarray,
    model_type: str,
    params: dict[str, Any] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    calibration_method: Literal["isotonic", "sigmoid"] = "isotonic",
) -> dict[str, Any]:
    """Train LightGBM or XGBoost with Stratified K-Fold, OOF calibration, and full refit."""
    base_params = _default_model_params(model_type, y, random_state)
    if params:
        base_params.update(params)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_raw = np.zeros(len(y), dtype=np.float64)
    fold_indices: list[tuple[np.ndarray, np.ndarray]] = []
    best_iterations: list[int] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        fold_t0 = time.perf_counter()
        fold_indices.append((train_idx, val_idx))
        X_tr, y_tr = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]

        if model_type == "lightgbm":
            fold_model = lgb.LGBMClassifier(**base_params)
            fold_model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
            best_iter = int(getattr(fold_model, "best_iteration_", 0) or base_params["n_estimators"])
        else:
            xgb_params = dict(base_params)
            xgb_params["early_stopping_rounds"] = 35
            fold_model = xgb.XGBClassifier(**xgb_params)
            fold_model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            best_iter = int(getattr(fold_model, "best_iteration", 0) or 0) + 1
            if best_iter <= 1:
                best_iter = int(base_params["n_estimators"])

        best_iterations.append(max(best_iter, 10))
        fold_preds = fold_model.predict_proba(X_val)[:, 1]
        oof_raw[val_idx] = fold_preds
        fold_auc = float(roc_auc_score(y_val, fold_preds))
        logger.info(
            "%s fold %d/%d done in %.1fs (best_iter=%d, val_auc=%.4f)",
            model_type,
            fold_idx,
            n_splits,
            time.perf_counter() - fold_t0,
            best_iter,
            fold_auc,
        )

    # Leak-free OOF calibration: fit calibrator on other folds' OOF predictions.
    oof_cal = np.zeros(len(y), dtype=np.float64)
    for train_idx, val_idx in fold_indices:
        fold_cal = ProbabilityCalibrator(method=calibration_method)
        fold_cal.fit(oof_raw[train_idx], y[train_idx])
        oof_cal[val_idx] = fold_cal.predict(oof_raw[val_idx])

    final_calibrator = ProbabilityCalibrator(method=calibration_method)
    final_calibrator.fit(oof_raw, y)

    refit_trees = max(10, round(float(np.mean(best_iterations)) * 1.1))
    refit_params = dict(base_params)
    refit_params["n_estimators"] = refit_trees
    refit_params.pop("early_stopping_rounds", None)

    logger.info("Refitting full %s model (%d trees)...", model_type, refit_trees)
    refit_t0 = time.perf_counter()
    if model_type == "lightgbm":
        final_model = lgb.LGBMClassifier(**refit_params)
        final_model.fit(X, y)
    else:
        final_model = xgb.XGBClassifier(**refit_params)
        final_model.fit(X, y, verbose=False)
    logger.info("Full %s refit done in %.1fs.", model_type, time.perf_counter() - refit_t0)

    raw_metrics = compute_classification_metrics(y, oof_raw)
    cal_metrics = compute_classification_metrics(y, oof_cal)
    importances = _extract_feature_importance(final_model, model_type, list(X.columns))

    return {
        "model_type": model_type,
        "model": final_model,
        "calibrator": final_calibrator,
        "oof_raw_proba": oof_raw,
        "oof_cal_proba": oof_cal,
        "raw_metrics": raw_metrics,
        "calibrated_metrics": cal_metrics,
        "best_params": refit_params,
        "mean_best_iteration": round(float(np.mean(best_iterations)), 1),
        "feature_importance": importances,
    }


def tune_lightgbm_optuna(
    X: pd.DataFrame,
    y: np.ndarray,
    n_trials: int = 15,
    n_splits: int = 3,
    random_state: int = 42,
    tuning_max_rows: int = 80_000,
) -> dict[str, Any]:
    """Tune LightGBM hyperparameters with Optuna using Stratified K-Fold ROC-AUC."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if len(y) > tuning_max_rows:
        _, X_tune, _, y_tune = train_test_split(
            X,
            y,
            test_size=tuning_max_rows,
            stratify=y,
            random_state=random_state,
        )
        X_tune = X_tune.reset_index(drop=True)
        logger.info(
            "Optuna LightGBM tuning using stratified sample of %d/%d rows (%d trials)...",
            len(y_tune),
            len(y),
            n_trials,
        )
    else:
        X_tune, y_tune = X, y

    cv_splits = min(n_splits, 3)
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    base = _default_model_params("lightgbm", y_tune, random_state)

    def objective(trial: optuna.Trial) -> float:
        t0 = time.perf_counter()
        trial_params = {
            **base,
            "n_estimators": 400,
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.10, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 64),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 150),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }

        oof = np.zeros(len(y_tune), dtype=np.float64)
        for tr_idx, val_idx in skf.split(X_tune, y_tune):
            model = lgb.LGBMClassifier(**trial_params)
            model.fit(
                X_tune.iloc[tr_idx],
                y_tune[tr_idx],
                eval_set=[(X_tune.iloc[val_idx], y_tune[val_idx])],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            oof[val_idx] = model.predict_proba(X_tune.iloc[val_idx])[:, 1]
        auc = float(roc_auc_score(y_tune, oof))
        logger.info(
            "Optuna trial %d/%d: ROC-AUC=%.4f (%.1fs)",
            trial.number + 1,
            n_trials,
            auc,
            time.perf_counter() - t0,
        )
        return auc

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    logger.info(
        "Optuna LightGBM tuning complete (%d trials): best ROC-AUC=%.6f",
        n_trials,
        study.best_value,
    )
    return dict(study.best_params)


def _save_reference_sample(
    df_features: pd.DataFrame,
    y: np.ndarray,
    oof_cal_proba: np.ndarray,
    target_col: str,
    out_path: Path,
    random_state: int,
    max_rows: int = 5000,
) -> None:
    """Save a stratified reference sample with calibrated PDs for drift monitoring & UI."""
    sample_df = df_features.copy()
    sample_df[target_col] = y
    sample_df["calibrated_pd"] = oof_cal_proba

    if len(sample_df) > max_rows:
        _, sample_df = train_test_split(
            sample_df,
            test_size=max_rows,
            stratify=sample_df[target_col],
            random_state=random_state,
        )

    for col in sample_df.select_dtypes(include=["category"]).columns:
        sample_df[col] = sample_df[col].astype("object").where(sample_df[col].notna(), None)

    sample_df.reset_index(drop=True).to_parquet(out_path, index=False, compression="zstd")


def run_training_pipeline(
    config: AppConfig,
    features_path: Path | None = None,
    models_to_train: tuple[str, ...] = ("lightgbm", "xgboost"),
    n_trials: int = 0,
    tracking_uri: str | None = None,
    max_manual_review_rate: float = 0.25,
) -> dict[str, Any]:
    """Train candidate models, calibrate PDs, optimize decision thresholds, and save artifacts."""
    feat_path = (
        Path(features_path)
        if features_path is not None
        else Path(config.paths.processed_data_dir) / "train_features.parquet"
    )
    if not feat_path.is_file():
        raise FileNotFoundError(f"Training features Parquet not found: {feat_path}")

    df_pl = pl.read_parquet(feat_path)
    X, y, feature_names, categorical_categories = prepare_feature_matrix(
        df_pl,
        id_col=config.data.id_col,
        target_col=config.data.target_col,
    )

    if tracking_uri is None:
        mlruns_dir = Path("mlruns").resolve()
        mlruns_dir.mkdir(parents=True, exist_ok=True)
        mlflow_uri = f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}"
    else:
        mlflow_uri = tracking_uri
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(config.training.mlflow_experiment)

    cal_method: Literal["isotonic", "sigmoid"] = (
        "sigmoid" if config.training.calibration_method == "sigmoid" else "isotonic"
    )

    candidates: dict[str, dict[str, Any]] = {}
    metrics_summary: dict[str, Any] = {}

    for model_type in models_to_train:
        tuned_params: dict[str, Any] | None = None
        if model_type == "lightgbm" and n_trials > 0:
            tuned_params = tune_lightgbm_optuna(
                X=X,
                y=y,
                n_trials=n_trials,
                n_splits=config.training.n_splits,
                random_state=config.project.random_state,
            )

        logger.info("Training %s (%d-fold Stratified CV)...", model_type, config.training.n_splits)
        cv_out = train_cv_model(
            X=X,
            y=y,
            model_type=model_type,
            params=tuned_params,
            n_splits=config.training.n_splits,
            random_state=config.project.random_state,
            calibration_method=cal_method,
        )
        threshold_opt = optimize_decision_thresholds(
            y_true=y,
            pd_scores=cv_out["oof_cal_proba"],
            cost_matrix=config.business_cost_matrix,
            max_manual_review_rate=max_manual_review_rate,
        )

        with mlflow.start_run(run_name=model_type):
            mlflow.log_params(
                {
                    "model_type": model_type,
                    "n_splits": config.training.n_splits,
                    "calibration_method": cal_method,
                    "n_features": len(feature_names),
                    "n_trials": n_trials if model_type == "lightgbm" else 0,
                }
            )
            for k, v in cv_out["raw_metrics"].items():
                mlflow.log_metric(f"raw_{k}", v)
            for k, v in cv_out["calibrated_metrics"].items():
                mlflow.log_metric(f"cal_{k}", v)
            mlflow.log_metric("best_approve_max_pd", threshold_opt["best_approve_max_pd"])
            mlflow.log_metric("best_reject_min_pd", threshold_opt["best_reject_min_pd"])
            mlflow.log_metric(
                "optimized_net_profit", float(threshold_opt["best_metrics"]["net_profit"])
            )
            mlflow.log_metric(
                "profit_lift_vs_naive_050", float(threshold_opt["profit_lift_vs_naive_050"])
            )

        candidates[model_type] = {
            **cv_out,
            "threshold_optimization": threshold_opt,
        }
        metrics_summary[model_type] = {
            "raw_metrics": cv_out["raw_metrics"],
            "calibrated_metrics": cv_out["calibrated_metrics"],
            "mean_best_iteration": cv_out["mean_best_iteration"],
            "threshold_optimization": threshold_opt,
        }

    champion_name = max(
        candidates,
        key=lambda m: float(candidates[m]["calibrated_metrics"]["roc_auc"]),
    )
    champion = candidates[champion_name]
    champ_thresh = champion["threshold_optimization"]

    engine = CreditDecisionEngine(
        model=champion["model"],
        calibrator=champion["calibrator"],
        feature_names=feature_names,
        categorical_categories=categorical_categories,
        approve_max_pd=champ_thresh["best_approve_max_pd"],
        reject_min_pd=champ_thresh["best_reject_min_pd"],
        top_k_reason_codes=config.decision_policy.top_k_reason_codes,
        cost_matrix=config.business_cost_matrix,
        model_name=champion_name,
    )

    model_dir = Path(config.paths.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    engine_path = model_dir / "decision_engine.joblib"
    joblib.dump(engine, engine_path, compress=3)

    metrics_payload = {
        "champion_model": champion_name,
        "n_rows": len(y),
        "n_features": len(feature_names),
        "default_rate": round(float(np.mean(y)), 6),
        "models": metrics_summary,
    }
    metrics_path = model_dir / "training_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    importance_path = model_dir / "feature_importance.json"
    with importance_path.open("w", encoding="utf-8") as fh:
        json.dump(champion["feature_importance"], fh, indent=2)

    reference_path = model_dir / "reference_sample.parquet"
    _save_reference_sample(
        df_features=X,
        y=y,
        oof_cal_proba=champion["oof_cal_proba"],
        target_col=config.data.target_col,
        out_path=reference_path,
        random_state=config.project.random_state,
    )

    logger.info(
        "Champion model '%s' saved to %s (cal ROC-AUC=%.4f, thresholds=[%.2f, %.2f])",
        champion_name,
        engine_path,
        champion["calibrated_metrics"]["roc_auc"],
        engine.approve_max_pd,
        engine.reject_min_pd,
    )

    return {
        "champion_model": champion_name,
        "engine_path": str(engine_path),
        "metrics_path": str(metrics_path),
        "importance_path": str(importance_path),
        "reference_path": str(reference_path),
        "metrics": metrics_payload,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for training, calibration, and threshold optimization."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Train calibrated credit risk models and optimize cost-sensitive thresholds."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--features-path",
        type=Path,
        default=None,
        help="Optional override path to train_features.parquet.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lightgbm", "xgboost"],
        choices=["lightgbm", "xgboost"],
        help="Candidate model families to train.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=15,
        help="Number of Optuna tuning trials for LightGBM (0 disables tuning).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run_training_pipeline(
        config=cfg,
        features_path=args.features_path,
        models_to_train=tuple(args.models),
        n_trials=args.n_trials,
    )


if __name__ == "__main__":
    main()
