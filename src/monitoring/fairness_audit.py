"""Fairness and regulatory compliance auditing (ECOA 80% disparate impact rule)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from src.config import load_config
from src.models.decision_engine import CreditDecisionEngine

logger = logging.getLogger(__name__)


def derive_age_band(df: pd.DataFrame) -> pd.Series:
    """Derive human-readable age bands from ``AGE_YEARS`` or ``DAYS_BIRTH``."""
    if "AGE_YEARS" in df.columns:
        ages = pd.to_numeric(df["AGE_YEARS"], errors="coerce")
    elif "DAYS_BIRTH" in df.columns:
        ages = -pd.to_numeric(df["DAYS_BIRTH"], errors="coerce") / 365.25
    else:
        raise ValueError("DataFrame must contain 'AGE_YEARS' or 'DAYS_BIRTH' to derive age bands.")

    bands = pd.cut(
        ages,
        bins=[0.0, 30.0, 45.0, 60.0, 150.0],
        labels=["<30", "30-45", "45-60", "60+"],
        right=False,
    )
    return bands.astype("object").fillna("Unknown").astype(str)


def audit_group_fairness(
    df: pd.DataFrame,
    group_col: str,
    pd_col: str = "calibrated_pd",
    target_col: str = "TARGET",
    approve_max_pd: float = 0.09,
    reject_min_pd: float = 0.27,
    min_group_size: int = 30,
) -> dict[str, Any]:
    """Audit approval parity, calibration gap, and ECOA 80% rule across subgroups."""
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in DataFrame.")
    if pd_col not in df.columns:
        raise ValueError(f"Predicted PD column '{pd_col}' not found in DataFrame.")

    work = df.copy()
    work[group_col] = work[group_col].astype("object").fillna("Missing").astype(str)

    group_rows: list[dict[str, Any]] = []
    excluded_small: list[dict[str, Any]] = []
    eligible_approve_rates: list[float] = []

    for group_val, sub in work.groupby(group_col, sort=True):
        n_app = len(sub)
        pds = pd.to_numeric(sub[pd_col], errors="coerce").to_numpy(dtype=np.float64)
        valid_mask = ~np.isnan(pds)
        if not np.any(valid_mask):
            continue

        pds = pds[valid_mask]
        approve_rate = float(np.mean(pds < approve_max_pd))
        reject_rate = float(np.mean(pds >= reject_min_pd))
        review_rate = float(np.mean((pds >= approve_max_pd) & (pds < reject_min_pd)))
        mean_pd = float(np.mean(pds))

        obs_default: float | None = None
        cal_gap: float | None = None
        auc: float | None = None
        if target_col in sub.columns:
            targets = pd.to_numeric(sub.loc[valid_mask, target_col], errors="coerce").dropna()
            if len(targets) == len(pds) and len(targets) > 0:
                y_arr = targets.to_numpy(dtype=np.int64)
                obs_default = round(float(np.mean(y_arr)), 4)
                cal_gap = round(mean_pd - float(np.mean(y_arr)), 4)
                if len(np.unique(y_arr)) >= 2:
                    auc = round(float(roc_auc_score(y_arr, pds)), 4)

        row_summary = {
            "group": str(group_val),
            "n_applicants": n_app,
            "approve_rate": round(approve_rate, 4),
            "manual_review_rate": round(review_rate, 4),
            "reject_rate": round(reject_rate, 4),
            "mean_predicted_pd": round(mean_pd, 4),
            "observed_default_rate": obs_default,
            "calibration_gap": cal_gap,
            "roc_auc": auc,
        }
        group_rows.append(row_summary)

        if n_app >= min_group_size:
            eligible_approve_rates.append(approve_rate)
        else:
            excluded_small.append({"group": str(group_val), "n_applicants": n_app})

    if eligible_approve_rates and max(eligible_approve_rates) > 0.0:
        di_ratio = min(eligible_approve_rates) / max(eligible_approve_rates)
        passes_rule = bool(di_ratio >= 0.80)
    else:
        di_ratio = 1.0 if eligible_approve_rates else 0.0
        passes_rule = bool(eligible_approve_rates)

    return {
        "attribute": group_col,
        "min_group_size": min_group_size,
        "disparate_impact_ratio": round(float(di_ratio), 4),
        "passes_80pct_rule": passes_rule,
        "groups": group_rows,
        "excluded_small_groups": excluded_small,
    }


def run_fairness_audit(
    df: pd.DataFrame,
    approve_max_pd: float,
    reject_min_pd: float,
    target_col: str = "TARGET",
    min_group_size: int = 30,
) -> dict[str, Any]:
    """Run fairness audit across gender and derived age bands."""
    work = df.copy()
    attributes: dict[str, Any] = {}

    if "CODE_GENDER" in work.columns:
        attributes["CODE_GENDER"] = audit_group_fairness(
            df=work,
            group_col="CODE_GENDER",
            target_col=target_col,
            approve_max_pd=approve_max_pd,
            reject_min_pd=reject_min_pd,
            min_group_size=min_group_size,
        )

    if "AGE_YEARS" in work.columns or "DAYS_BIRTH" in work.columns:
        work["AGE_BAND"] = derive_age_band(work)
        attributes["AGE_BAND"] = audit_group_fairness(
            df=work,
            group_col="AGE_BAND",
            target_col=target_col,
            approve_max_pd=approve_max_pd,
            reject_min_pd=reject_min_pd,
            min_group_size=min_group_size,
        )

    return {
        "n_applications": len(work),
        "approve_max_pd": float(approve_max_pd),
        "reject_min_pd": float(reject_min_pd),
        "attributes": attributes,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for running subgroup fairness audit on reference_sample.parquet."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Audit subgroup approval parity (ECOA 80% rule) and calibration gaps."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=30,
        help="Minimum subgroup size included in disparate impact ratio calculation.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    model_dir = Path(cfg.paths.model_dir)
    ref_path = model_dir / "reference_sample.parquet"
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference sample Parquet not found: {ref_path}")

    try:
        engine = CreditDecisionEngine.load_from_dir(model_dir)
        approve_th = engine.approve_max_pd
        reject_th = engine.reject_min_pd
    except FileNotFoundError:
        approve_th = cfg.decision_policy.approve_max_pd
        reject_th = cfg.decision_policy.reject_min_pd

    ref_df = pl.read_parquet(ref_path).to_pandas()
    summary = run_fairness_audit(
        df=ref_df,
        approve_max_pd=approve_th,
        reject_min_pd=reject_th,
        target_col=cfg.data.target_col,
        min_group_size=args.min_group_size,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
