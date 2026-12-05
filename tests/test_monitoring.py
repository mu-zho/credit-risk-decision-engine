"""Unit tests for Evidently AI data drift monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.monitoring.drift_report import generate_drift_report, simulate_drifted_batch


def test_generate_drift_report_creates_html_and_summary(tmp_path: Path) -> None:
    """Verify Evidently drift report detects injected stress drift and writes HTML + JSON."""
    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame(
        {
            "EXT_SOURCE_MEAN": rng.uniform(0.45, 0.85, size=200),
            "CREDIT_TO_INCOME_RATIO": rng.uniform(1.0, 3.0, size=200),
            "inst_late_rate": rng.uniform(0.0, 0.15, size=200),
            "calibrated_pd": rng.uniform(0.02, 0.12, size=200),
        }
    )
    cur_df = simulate_drifted_batch(ref_df, random_state=42, shift_strength=0.45)

    html_out = tmp_path / "drift" / "report.html"
    json_out = tmp_path / "drift" / "summary.json"
    summary = generate_drift_report(
        reference_df=ref_df,
        current_df=cur_df,
        output_html=html_out,
        output_json=json_out,
    )

    assert html_out.is_file()
    assert json_out.is_file()
    assert summary["n_reference_rows"] == 200
    assert summary["n_current_rows"] == 200
    assert summary["n_monitored_columns"] == 4
    assert summary["drifted_columns_count"] >= 1
    assert summary["dataset_drift_detected"] is True

    loaded = json.loads(json_out.read_text(encoding="utf-8"))
    assert loaded["drifted_columns_count"] == summary["drifted_columns_count"]
