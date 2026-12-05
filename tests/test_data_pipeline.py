"""Unit tests for config loading, DuckDB Parquet ingestion, and Pandera validation."""

from __future__ import annotations

from pathlib import Path

import pandera.errors as pa_errors
import polars as pl
import pytest

from src.config import load_config
from src.data.ingest import (
    convert_all_tables,
    convert_csv_to_parquet,
    ensure_kaggle_credentials,
)
from src.data.validate import (
    audit_application_anomalies,
    check_referential_integrity,
    clean_application_anomalies,
    validate_all_parquets,
    validate_table,
)


def test_load_config() -> None:
    """Verify configs/config.yaml parses into typed AppConfig with expected defaults."""
    cfg = load_config("configs/config.yaml")
    assert cfg.project.name == "credit-risk-decision-engine"
    assert cfg.project.random_state == 42
    assert cfg.data.anomaly_days_employed == 365243
    assert cfg.data.kaggle_competition == "home-credit-default-risk"
    assert cfg.paths.parquet_data_dir == Path("data/processed/parquet")


def test_convert_csv_to_parquet_and_all_tables(tmp_path: Path) -> None:
    """Verify CSV-to-Parquet conversion preserves rows, lowercase stems, and 'XNA' values."""
    raw_dir = tmp_path / "raw"
    pq_dir = tmp_path / "parquet"
    raw_dir.mkdir()

    # Include mixed-case filename (POS_CASH_balance.csv) and "XNA" literal.
    app_csv = raw_dir / "application_train.csv"
    app_csv.write_text(
        "SK_ID_CURR,TARGET,AMT_INCOME_TOTAL,AMT_CREDIT,DAYS_BIRTH,DAYS_EMPLOYED,CODE_GENDER\n"
        "100001,0,150000.0,300000.0,-12000,-500,F\n"
        "100002,1,200000.0,450000.0,-18000,365243,XNA\n",
        encoding="utf-8",
    )
    pos_csv = raw_dir / "POS_CASH_balance.csv"
    pos_csv.write_text(
        "SK_ID_CURR,SK_ID_PREV,MONTHS_BALANCE\n"
        "100001,5001,-1\n"
        "100002,5002,-3\n",
        encoding="utf-8",
    )

    single_pq = pq_dir / "single.parquet"
    single_stats = convert_csv_to_parquet(app_csv, single_pq)
    assert single_pq.is_file()
    assert single_stats["rows"] == 2
    assert single_stats["cols"] == 7

    single_pq.unlink()
    stats = convert_all_tables(raw_dir=raw_dir, parquet_dir=pq_dir)
    by_table = {item["table"]: item for item in stats}
    assert set(by_table) == {"application_train", "pos_cash_balance"}

    app_df = pl.read_parquet(pq_dir / "application_train.parquet")
    assert app_df.shape == (2, 7)
    assert app_df["CODE_GENDER"].to_list() == ["F", "XNA"]
    assert (pq_dir / "pos_cash_balance.parquet").is_file()


def test_validate_table_valid() -> None:
    """Verify valid synthetic frames pass Pandera schemas for all 8 tables."""
    valid_frames = {
        "application_train": pl.DataFrame(
            {
                "SK_ID_CURR": [1, 2],
                "TARGET": [0, 1],
                "AMT_INCOME_TOTAL": [100000.0, 250000.5],
                "AMT_CREDIT": [200000.0, 500000.0],
                "DAYS_BIRTH": [-10000, -15000],
                "DAYS_EMPLOYED": [-1200, 365243],
                "EXTRA_COL": ["a", "b"],
            }
        ),
        "application_test": pl.DataFrame(
            {
                "SK_ID_CURR": [3, 4],
                "AMT_INCOME_TOTAL": [120000.0, 180000.0],
                "AMT_CREDIT": [250000.0, 320000.0],
                "DAYS_BIRTH": [-11000, -14000],
                "DAYS_EMPLOYED": [-800, -400],
            }
        ),
        "bureau": pl.DataFrame(
            {
                "SK_ID_CURR": [1, 1],
                "SK_ID_BUREAU": [10, 11],
                "DAYS_CREDIT": [-300, 0],
            }
        ),
        "bureau_balance": pl.DataFrame(
            {
                "SK_ID_BUREAU": [10, 10],
                "MONTHS_BALANCE": [-1, 0],
            }
        ),
        "previous_application": pl.DataFrame(
            {
                "SK_ID_CURR": [1, 2],
                "SK_ID_PREV": [100, 101],
            }
        ),
        "pos_cash_balance": pl.DataFrame(
            {
                "SK_ID_CURR": [1, 1],
                "SK_ID_PREV": [100, 100],
            }
        ),
        "credit_card_balance": pl.DataFrame(
            {
                "SK_ID_CURR": [1, 2],
                "SK_ID_PREV": [200, 201],
            }
        ),
        "installments_payments": pl.DataFrame(
            {
                "SK_ID_CURR": [1, 2],
                "SK_ID_PREV": [300, 301],
            }
        ),
    }

    for table_name, df in valid_frames.items():
        validated = validate_table(df, table_name)
        assert validated.height == df.height


def test_validate_table_rejects_bad_data() -> None:
    """Verify Pandera rejects duplicate IDs, out-of-range TARGET, and non-positive credit."""
    duplicate_id_df = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 1],
            "TARGET": [0, 1],
            "AMT_INCOME_TOTAL": [100000.0, 120000.0],
            "AMT_CREDIT": [200000.0, 250000.0],
            "DAYS_BIRTH": [-10000, -12000],
            "DAYS_EMPLOYED": [-500, -600],
        }
    )
    with pytest.raises(pa_errors.SchemaError):
        validate_table(duplicate_id_df, "application_train")

    bad_target_df = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2],
            "TARGET": [0, 2],
            "AMT_INCOME_TOTAL": [100000.0, 120000.0],
            "AMT_CREDIT": [200000.0, 250000.0],
            "DAYS_BIRTH": [-10000, -12000],
            "DAYS_EMPLOYED": [-500, -600],
        }
    )
    with pytest.raises(pa_errors.SchemaError):
        validate_table(bad_target_df, "application_train")

    bad_credit_df = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2],
            "TARGET": [0, 1],
            "AMT_INCOME_TOTAL": [100000.0, 120000.0],
            "AMT_CREDIT": [0.0, 250000.0],
            "DAYS_BIRTH": [-10000, -12000],
            "DAYS_EMPLOYED": [-500, -600],
        }
    )
    with pytest.raises(pa_errors.SchemaError):
        validate_table(bad_credit_df, "application_train")


def test_audit_and_clean_application_anomalies() -> None:
    """Verify anomaly auditing counts and leakage-free DAYS_EMPLOYED cleaning."""
    raw_df = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "TARGET": [0, 1, 0, 0],
            "DAYS_BIRTH": [-12000, -13000, -15000, -20000],
            "DAYS_EMPLOYED": [-500, -1000, 365243, 365243],
            "CODE_GENDER": ["F", "M", "XNA", "F"],
            "EXT_SOURCE_1": [0.5, None, None, None],
        }
    )

    audit = audit_application_anomalies(raw_df, anomaly_days_employed=365243, target_col="TARGET")
    assert audit["n_rows"] == 4
    assert audit["days_employed_anomaly_count"] == 2
    assert audit["days_employed_anomaly_pct"] == 50.0
    assert audit["code_gender_xna_count"] == 1
    assert audit["positive_days_birth_count"] == 0
    assert audit["cols_over_50pct_missing_count"] == 1
    assert audit["target_default_rate"] == pytest.approx(0.25)
    assert audit["default_rate_anomalous_employed"] == pytest.approx(0.0)
    assert audit["default_rate_normal_employed"] == pytest.approx(0.5)

    cleaned = clean_application_anomalies(raw_df, anomaly_days_employed=365243)
    # Input DataFrame must remain untouched
    assert "DAYS_EMPLOYED_ANOM" not in raw_df.columns
    assert raw_df["DAYS_EMPLOYED"].to_list() == [-500, -1000, 365243, 365243]

    assert cleaned["DAYS_EMPLOYED_ANOM"].to_list() == [0, 0, 1, 1]
    assert cleaned["DAYS_EMPLOYED"].to_list() == [-500, -1000, None, None]


def test_check_referential_integrity_and_validate_all(tmp_path: Path) -> None:
    """Verify DuckDB train/test overlap check and auxiliary coverage reporting."""
    pq_dir = tmp_path / "parquet"
    pq_dir.mkdir()

    train_df = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "TARGET": [0, 1, 0],
            "AMT_INCOME_TOTAL": [100000.0, 150000.0, 200000.0],
            "AMT_CREDIT": [200000.0, 300000.0, 400000.0],
            "DAYS_BIRTH": [-10000, -12000, -14000],
            "DAYS_EMPLOYED": [-400, 365243, -900],
        }
    )
    test_df = pl.DataFrame(
        {
            "SK_ID_CURR": [4, 5],
            "AMT_INCOME_TOTAL": [110000.0, 160000.0],
            "AMT_CREDIT": [210000.0, 310000.0],
            "DAYS_BIRTH": [-10500, -12500],
            "DAYS_EMPLOYED": [-300, -700],
        }
    )
    bureau_df = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2, 4],
            "SK_ID_BUREAU": [10, 11, 12, 13],
            "DAYS_CREDIT": [-100, -200, -50, -30],
        }
    )

    train_df.write_parquet(pq_dir / "application_train.parquet")
    test_df.write_parquet(pq_dir / "application_test.parquet")
    bureau_df.write_parquet(pq_dir / "bureau.parquet")

    integrity = check_referential_integrity(pq_dir)
    assert integrity["train_test_id_overlap"] == 0
    assert integrity["auxiliary_coverage"]["bureau"] == {
        "n_rows": 4,
        "distinct_sk_id_curr": 3,
        "train_coverage_pct": 66.67,
    }

    cfg = load_config("configs/config.yaml")
    report_file = tmp_path / "reports" / "dq.json"
    summary = validate_all_parquets(pq_dir, cfg, report_path=report_file)
    assert summary["schema_validation"]["application_train"]["status"] == "valid"
    assert summary["schema_validation"]["bureau"]["status"] == "valid"
    assert summary["schema_validation"]["previous_application"]["status"] == "missing"
    assert report_file.is_file()


def test_ensure_kaggle_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify KAGGLE_API_TOKEN env var, access_token file, legacy kaggle.json, and missing error."""
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    with pytest.raises(FileNotFoundError):
        ensure_kaggle_credentials()

    # 1. New KAGGLE_API_TOKEN env var
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_dummy_token_for_test")
    assert ensure_kaggle_credentials() is None
    monkeypatch.delenv("KAGGLE_API_TOKEN")

    # 2. access_token file inside KAGGLE_CONFIG_DIR
    cfg_dir = tmp_path / "kaggle_cfg"
    cfg_dir.mkdir()
    token_file = cfg_dir / "access_token"
    token_file.write_text("KGAT_dummy_token_for_test", encoding="utf-8")
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(cfg_dir))
    assert ensure_kaggle_credentials() == token_file

    # 3. Legacy kaggle.json fallback inside KAGGLE_CONFIG_DIR
    token_file.unlink()
    legacy_file = cfg_dir / "kaggle.json"
    legacy_file.write_text('{"username":"u","key":"k"}', encoding="utf-8")
    assert ensure_kaggle_credentials() == legacy_file
