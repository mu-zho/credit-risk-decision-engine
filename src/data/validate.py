"""Pandera Polars schema validation, referential integrity checks, and anomaly auditing."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import pandera.polars as pa
import polars as pl

from src.config import AppConfig, load_config

logger = logging.getLogger(__name__)


def _build_schemas() -> dict[str, pa.DataFrameSchema]:
    """Construct Pandera Polars schemas for all 8 Home Credit tables."""
    app_common: dict[str, pa.Column] = {
        "SK_ID_CURR": pa.Column(pl.Int64, nullable=False, unique=True, coerce=True),
        "AMT_INCOME_TOTAL": pa.Column(
            pl.Float64, pa.Check.gt(0), nullable=False, coerce=True
        ),
        "AMT_CREDIT": pa.Column(pl.Float64, pa.Check.gt(0), nullable=False, coerce=True),
        "DAYS_BIRTH": pa.Column(pl.Int64, pa.Check.lt(0), nullable=False, coerce=True),
        "DAYS_EMPLOYED": pa.Column(pl.Int64, nullable=False, coerce=True),
    }

    return {
        "application_train": pa.DataFrameSchema(
            {
                "SK_ID_CURR": app_common["SK_ID_CURR"],
                "TARGET": pa.Column(
                    pl.Int64, pa.Check.isin([0, 1]), nullable=False, coerce=True
                ),
                "AMT_INCOME_TOTAL": app_common["AMT_INCOME_TOTAL"],
                "AMT_CREDIT": app_common["AMT_CREDIT"],
                "DAYS_BIRTH": app_common["DAYS_BIRTH"],
                "DAYS_EMPLOYED": app_common["DAYS_EMPLOYED"],
            },
            strict=False,
        ),
        "application_test": pa.DataFrameSchema(app_common, strict=False),
        "bureau": pa.DataFrameSchema(
            {
                "SK_ID_CURR": pa.Column(pl.Int64, nullable=False, coerce=True),
                "SK_ID_BUREAU": pa.Column(
                    pl.Int64, nullable=False, unique=True, coerce=True
                ),
                "DAYS_CREDIT": pa.Column(
                    pl.Int64, pa.Check.le(0), nullable=True, coerce=True
                ),
            },
            strict=False,
        ),
        "bureau_balance": pa.DataFrameSchema(
            {
                "SK_ID_BUREAU": pa.Column(pl.Int64, nullable=False, coerce=True),
                "MONTHS_BALANCE": pa.Column(
                    pl.Int64, pa.Check.le(0), nullable=False, coerce=True
                ),
            },
            strict=False,
        ),
        "previous_application": pa.DataFrameSchema(
            {
                "SK_ID_CURR": pa.Column(pl.Int64, nullable=False, coerce=True),
                "SK_ID_PREV": pa.Column(
                    pl.Int64, nullable=False, unique=True, coerce=True
                ),
            },
            strict=False,
        ),
        "pos_cash_balance": pa.DataFrameSchema(
            {
                "SK_ID_CURR": pa.Column(pl.Int64, nullable=False, coerce=True),
                "SK_ID_PREV": pa.Column(pl.Int64, nullable=False, coerce=True),
            },
            strict=False,
        ),
        "credit_card_balance": pa.DataFrameSchema(
            {
                "SK_ID_CURR": pa.Column(pl.Int64, nullable=False, coerce=True),
                "SK_ID_PREV": pa.Column(pl.Int64, nullable=False, coerce=True),
            },
            strict=False,
        ),
        "installments_payments": pa.DataFrameSchema(
            {
                "SK_ID_CURR": pa.Column(pl.Int64, nullable=False, coerce=True),
                "SK_ID_PREV": pa.Column(pl.Int64, nullable=False, coerce=True),
            },
            strict=False,
        ),
    }


TABLE_SCHEMAS: dict[str, pa.DataFrameSchema] = _build_schemas()


def _sql_literal(path: Path) -> str:
    """Return a resolved POSIX path safely escaped for DuckDB SQL string literals."""
    return path.resolve().as_posix().replace("'", "''")


def validate_table(df: pl.DataFrame, table_name: str) -> pl.DataFrame:
    """Validate a Polars DataFrame against the registered schema for ``table_name``."""
    key = table_name.lower()
    schema = TABLE_SCHEMAS.get(key)
    if schema is None:
        supported = ", ".join(sorted(TABLE_SCHEMAS))
        raise ValueError(f"Unknown table '{table_name}'. Supported tables: {supported}")
    return schema.validate(df)


def audit_application_anomalies(
    df: pl.DataFrame,
    anomaly_days_employed: int = 365243,
    target_col: str = "TARGET",
) -> dict[str, Any]:
    """Audit known domain anomalies and missingness in an application table."""
    n_rows, n_cols = df.shape
    denom = max(n_rows, 1)

    anom_mask = pl.col("DAYS_EMPLOYED") == anomaly_days_employed
    anom_count = int(df.filter(anom_mask).height) if "DAYS_EMPLOYED" in df.columns else 0

    xna_count = (
        int(df.filter(pl.col("CODE_GENDER") == "XNA").height)
        if "CODE_GENDER" in df.columns
        else 0
    )
    pos_birth_count = (
        int(df.filter(pl.col("DAYS_BIRTH") >= 0).height)
        if "DAYS_BIRTH" in df.columns
        else 0
    )

    null_counts = df.null_count().to_dicts()[0] if n_rows > 0 else {c: 0 for c in df.columns}
    missing_list = [
        {"column": col, "missing_pct": round(cnt / denom * 100.0, 2)}
        for col, cnt in null_counts.items()
    ]
    missing_list.sort(key=lambda item: (-item["missing_pct"], item["column"]))
    cols_over_50 = sum(1 for item in missing_list if item["missing_pct"] > 50.0)

    report: dict[str, Any] = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "days_employed_anomaly_count": anom_count,
        "days_employed_anomaly_pct": round(anom_count / denom * 100.0, 2),
        "code_gender_xna_count": xna_count,
        "positive_days_birth_count": pos_birth_count,
        "cols_over_50pct_missing_count": cols_over_50,
        "top_missing_cols": missing_list[:10],
    }

    if target_col in df.columns and n_rows > 0:
        overall_rate = df.select(pl.col(target_col).mean()).item()
        report["target_default_rate"] = (
            round(float(overall_rate), 6) if overall_rate is not None else None
        )
        if "DAYS_EMPLOYED" in df.columns:
            anom_df = df.filter(anom_mask)
            normal_df = df.filter(~anom_mask)
            anom_rate = (
                anom_df.select(pl.col(target_col).mean()).item() if anom_df.height > 0 else None
            )
            normal_rate = (
                normal_df.select(pl.col(target_col).mean()).item()
                if normal_df.height > 0
                else None
            )
            report["default_rate_anomalous_employed"] = (
                round(float(anom_rate), 6) if anom_rate is not None else None
            )
            report["default_rate_normal_employed"] = (
                round(float(normal_rate), 6) if normal_rate is not None else None
            )

    return report


def clean_application_anomalies(
    df: pl.DataFrame,
    anomaly_days_employed: int = 365243,
) -> pl.DataFrame:
    """Create ``DAYS_EMPLOYED_ANOM`` flag and replace sentinel ``DAYS_EMPLOYED`` with null.

    This is a deterministic row-level transform with zero data leakage.
    """
    return df.with_columns(
        pl.when(pl.col("DAYS_EMPLOYED") == anomaly_days_employed)
        .then(1)
        .otherwise(0)
        .cast(pl.Int8)
        .alias("DAYS_EMPLOYED_ANOM"),
        pl.when(pl.col("DAYS_EMPLOYED") == anomaly_days_employed)
        .then(None)
        .otherwise(pl.col("DAYS_EMPLOYED"))
        .alias("DAYS_EMPLOYED"),
    )


def check_referential_integrity(parquet_dir: Path) -> dict[str, Any]:
    """Check train/test ID overlap and auxiliary table SK_ID_CURR coverage using DuckDB."""
    parquet_dir = Path(parquet_dir)
    train_path = parquet_dir / "application_train.parquet"
    test_path = parquet_dir / "application_test.parquet"

    conn = duckdb.connect(":memory:")
    try:
        result: dict[str, Any] = {
            "train_test_id_overlap": None,
            "auxiliary_coverage": {},
        }

        train_distinct = 0
        if train_path.is_file():
            train_sql = _sql_literal(train_path)
            res = conn.execute(
                f"SELECT COUNT(DISTINCT SK_ID_CURR) FROM read_parquet('{train_sql}')"
            ).fetchone()
            train_distinct = int(res[0]) if res else 0

        if train_path.is_file() and test_path.is_file():
            train_sql = _sql_literal(train_path)
            test_sql = _sql_literal(test_path)
            overlap_res = conn.execute(
                f"""
                SELECT COUNT(*) FROM (
                    SELECT DISTINCT SK_ID_CURR FROM read_parquet('{train_sql}')
                    INTERSECT
                    SELECT DISTINCT SK_ID_CURR FROM read_parquet('{test_sql}')
                )
                """
            ).fetchone()
            result["train_test_id_overlap"] = int(overlap_res[0]) if overlap_res else 0

        aux_tables = (
            "bureau",
            "previous_application",
            "pos_cash_balance",
            "credit_card_balance",
            "installments_payments",
        )
        for table in aux_tables:
            aux_path = parquet_dir / f"{table}.parquet"
            if not aux_path.is_file():
                continue
            aux_sql = _sql_literal(aux_path)
            stats_res = conn.execute(
                f"""
                SELECT COUNT(*) AS n_rows, COUNT(DISTINCT SK_ID_CURR) AS distinct_ids
                FROM read_parquet('{aux_sql}')
                """
            ).fetchone()
            n_rows = int(stats_res[0]) if stats_res else 0
            distinct_ids = int(stats_res[1]) if stats_res else 0

            coverage_pct: float | None = None
            if train_path.is_file() and train_distinct > 0:
                train_sql = _sql_literal(train_path)
                cov_res = conn.execute(
                    f"""
                    SELECT COUNT(*) FROM (
                        SELECT DISTINCT SK_ID_CURR FROM read_parquet('{train_sql}')
                        INTERSECT
                        SELECT DISTINCT SK_ID_CURR FROM read_parquet('{aux_sql}')
                    )
                    """
                ).fetchone()
                matched = int(cov_res[0]) if cov_res else 0
                coverage_pct = round(matched / train_distinct * 100.0, 2)

            result["auxiliary_coverage"][table] = {
                "n_rows": n_rows,
                "distinct_sk_id_curr": distinct_ids,
                "train_coverage_pct": coverage_pct,
            }

        return result
    finally:
        conn.close()


def validate_all_parquets(
    parquet_dir: Path,
    config: AppConfig,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Validate available Parquet tables, audit application anomalies, and check integrity."""
    parquet_dir = Path(parquet_dir)
    if not parquet_dir.exists():
        raise FileNotFoundError(f"Parquet directory does not exist: {parquet_dir}")

    schema_results: dict[str, Any] = {}
    anomalies: dict[str, Any] = {}

    for table_name, schema in TABLE_SCHEMAS.items():
        pq_path = parquet_dir / f"{table_name}.parquet"
        if not pq_path.is_file():
            logger.warning("Parquet file missing for %s (%s); skipping.", table_name, pq_path)
            schema_results[table_name] = {"status": "missing"}
            continue

        schema_cols = list(schema.columns.keys())
        df_cols = pl.read_parquet(pq_path, columns=schema_cols)
        validate_table(df_cols, table_name)
        schema_results[table_name] = {
            "status": "valid",
            "n_rows": df_cols.height,
        }
        logger.info("Validated schema for %s (%d rows).", table_name, df_cols.height)

        if table_name in ("application_train", "application_test"):
            full_df = pl.read_parquet(pq_path)
            anomalies[table_name] = audit_application_anomalies(
                full_df,
                anomaly_days_employed=config.data.anomaly_days_employed,
                target_col=config.data.target_col,
            )

    referential = check_referential_integrity(parquet_dir)

    summary: dict[str, Any] = {
        "parquet_dir": str(parquet_dir),
        "schema_validation": schema_results,
        "application_anomalies": anomalies,
        "referential_integrity": referential,
    }

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        logger.info("Wrote data quality report to %s", report_path)

    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Parquet schema validation and anomaly reporting."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Validate Home Credit Parquet files and audit data quality."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/data_quality_summary.json"),
        help="Optional output path for JSON data quality report.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    summary = validate_all_parquets(
        parquet_dir=cfg.paths.parquet_data_dir,
        config=cfg,
        report_path=args.report,
    )
    overlap = summary["referential_integrity"].get("train_test_id_overlap")
    logger.info("Validation finished. Train/Test SK_ID_CURR overlap: %s", overlap)


if __name__ == "__main__":
    main()
