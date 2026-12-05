"""Typed configuration loader backed by Pydantic and YAML."""

from pathlib import Path

import yaml
from pydantic import BaseModel


class ProjectConfig(BaseModel):
    """Project-level metadata and determinism settings."""

    name: str
    random_state: int


class PathsConfig(BaseModel):
    """Filesystem paths for raw data, processed artifacts, models, and reports."""

    raw_data_dir: Path
    processed_data_dir: Path
    parquet_data_dir: Path = Path("data/processed/parquet")
    model_dir: Path
    drift_report_dir: Path


class DataConfig(BaseModel):
    """Dataset identifier, target, anomaly constants, and Kaggle source."""

    id_col: str
    target_col: str
    anomaly_days_employed: int
    kaggle_competition: str = "home-credit-default-risk"


class TrainingConfig(BaseModel):
    """Cross-validation, calibration, and experiment tracking parameters."""

    n_splits: int
    test_size: float
    calibration_method: str
    mlflow_experiment: str


class BusinessCostMatrixConfig(BaseModel):
    """Financial assumptions for cost-sensitive credit decisioning."""

    avg_loan_amount: float
    interest_margin_rate: float
    loss_given_default_rate: float
    manual_review_cost: float


class DecisionPolicyConfig(BaseModel):
    """Initial probability-of-default thresholds and SHAP audit depth."""

    approve_max_pd: float
    reject_min_pd: float
    top_k_reason_codes: int


class AppConfig(BaseModel):
    """Root application configuration combining all config sections."""

    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    training: TrainingConfig
    business_cost_matrix: BusinessCostMatrixConfig
    decision_policy: DecisionPolicyConfig


def load_config(config_path: str | Path = "configs/config.yaml") -> AppConfig:
    """Load and validate YAML configuration into a typed ``AppConfig`` instance."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise TypeError(f"Expected YAML mapping at root of {path}, got {type(raw).__name__}")

    return AppConfig(**raw)
