"""Data drift monitoring and HTML/JSON report generation using Evidently AI."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import load_config

logger = logging.getLogger(__name__)


def select_monitoring_columns(
    df: pd.DataFrame,
    max_features: int = 20,
    importance_path: Path | None = None,
) -> list[str]:
    """Select Top-N important features (plus ``calibrated_pd`` if present) for drift monitoring."""
    selected: list[str] = []
    if importance_path is not None and importance_path.is_file():
        with importance_path.open("r", encoding="utf-8") as fh:
            items = json.load(fh)
        for item in items:
            col = item.get("feature")
            if col and col in df.columns and col not in selected:
                selected.append(col)
            if len(selected) >= max_features:
                break

    if not selected:
        excluded = {"SK_ID_CURR", "TARGET", "calibrated_pd"}
        numeric_cols = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if col not in excluded
        ]
        selected = numeric_cols[:max_features]

    if "calibrated_pd" in df.columns and "calibrated_pd" not in selected:
        selected.append("calibrated_pd")

    return selected


def simulate_drifted_batch(
    reference_df: pd.DataFrame,
    random_state: int = 42,
    shift_strength: float = 0.35,
) -> pd.DataFrame:
    """Create a realistic stressed production batch for drift-alert verification."""
    n_sample = min(2000, len(reference_df))
    drifted = reference_df.sample(n=n_sample, random_state=random_state).copy().reset_index(
        drop=True
    )

    for col in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN"):
        if col in drifted.columns:
            drifted[col] = np.clip(drifted[col].astype(float) * (1.0 - shift_strength), 0.0, 1.0)

    for col in ("CREDIT_TO_INCOME_RATIO", "TOTAL_DEBT_TO_INCOME", "inst_late_rate"):
        if col in drifted.columns:
            drifted[col] = drifted[col].astype(float) * (1.0 + shift_strength)

    if "calibrated_pd" in drifted.columns:
        drifted["calibrated_pd"] = np.clip(
            drifted["calibrated_pd"].astype(float) * (1.0 + shift_strength) + 0.03,
            0.0,
            1.0,
        )

    return drifted


def _extract_drift_summary(report_dict: dict[str, Any], n_monitored: int) -> dict[str, Any]:
    """Parse drifted column count, share, and drifted feature list from Evidently 0.7 dict."""
    drifted_count = 0
    drift_share = 0.0
    dataset_drift_threshold = 0.5
    drifted_columns: list[str] = []

    for metric in report_dict.get("metrics", []):
        mtype = metric.get("config", {}).get("type", "")
        mname = metric.get("metric_name", "")
        value = metric.get("value")

        if "DriftedColumnsCount" in mtype or mname.startswith("DriftedColumnsCount"):
            if isinstance(value, dict):
                drifted_count = round(float(value.get("count", 0)))
                drift_share = float(value.get("share", 0.0))
            dataset_drift_threshold = float(metric.get("config", {}).get("drift_share", 0.5))
        elif "ValueDrift" in mtype or mname.startswith("ValueDrift"):
            col_name = metric.get("config", {}).get("column")
            threshold = metric.get("config", {}).get("threshold")
            if col_name and isinstance(value, (int, float)) and isinstance(threshold, (int, float)):
                # Statistical p-value tests drift when value < threshold; distance metrics when > threshold.
                method = str(metric.get("config", {}).get("method", "")).lower()
                is_pvalue = "p_value" in method or "test" in method or "chi" in method
                is_drifted = value < threshold if is_pvalue else value > threshold
                if is_drifted:
                    drifted_columns.append(str(col_name))

    if drifted_count == 0 and drifted_columns:
        drifted_count = len(drifted_columns)
        drift_share = drifted_count / max(n_monitored, 1)

    return {
        "drifted_columns_count": drifted_count,
        "drift_share": round(drift_share, 4),
        "dataset_drift_detected": bool(drift_share >= dataset_drift_threshold),
        "drifted_columns": drifted_columns,
    }


def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_html: Path,
    output_json: Path | None = None,
    monitored_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Run Evidently DataDriftPreset and export interactive HTML + JSON summary."""
    cols = monitored_columns or [
        col
        for col in reference_df.columns
        if col in current_df.columns and col not in {"SK_ID_CURR", "TARGET"}
    ]
    cols = [col for col in cols if col in reference_df.columns and col in current_df.columns]
    if not cols:
        raise ValueError("No common monitored columns found between reference and current data.")

    ref_aligned = reference_df[cols].copy()
    cur_aligned = current_df[cols].copy()

    report = Report([DataDriftPreset()])
    snapshot = report.run(cur_aligned, ref_aligned)

    output_html = Path(output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_html))

    parsed = _extract_drift_summary(snapshot.dict(), n_monitored=len(cols))
    summary: dict[str, Any] = {
        "n_reference_rows": len(ref_aligned),
        "n_current_rows": len(cur_aligned),
        "n_monitored_columns": len(cols),
        "monitored_columns": cols,
        **parsed,
        "html_report_path": str(output_html),
    }

    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    logger.info(
        "Evidently drift report saved to %s (%d/%d columns drifted, share=%.2f%%)",
        output_html,
        summary["drifted_columns_count"],
        summary["n_monitored_columns"],
        summary["drift_share"] * 100.0,
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for generating an Evidently AI drift report."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Generate Evidently AI data drift report against reference_sample.parquet."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--current-path",
        type=Path,
        default=None,
        help="Optional Parquet file representing current production batch.",
    )
    parser.add_argument(
        "--simulate-stress",
        action="store_true",
        help="Inject synthetic macro credit stress to verify drift detection.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=20,
        help="Maximum number of top features to monitor.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ref_path = Path(cfg.paths.model_dir) / "reference_sample.parquet"
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference sample Parquet not found: {ref_path}")

    ref_df = pl.read_parquet(ref_path).to_pandas()
    if args.current_path is not None:
        cur_df = pl.read_parquet(args.current_path).to_pandas()
    elif args.simulate_stress:
        cur_df = simulate_drifted_batch(ref_df, random_state=cfg.project.random_state)
    else:
        midpoint = len(ref_df) // 2
        cur_df = ref_df.iloc[midpoint:].reset_index(drop=True)
        ref_df = ref_df.iloc[:midpoint].reset_index(drop=True)

    imp_path = Path(cfg.paths.model_dir) / "feature_importance.json"
    monitored = select_monitoring_columns(
        ref_df,
        max_features=args.max_features,
        importance_path=imp_path,
    )

    out_dir = Path(cfg.paths.drift_report_dir)
    generate_drift_report(
        reference_df=ref_df,
        current_df=cur_df,
        output_html=out_dir / "data_drift_report.html",
        output_json=out_dir / "drift_summary.json",
        monitored_columns=monitored,
    )


if __name__ == "__main__":
    main()
