"""Leakage-free multi-table feature engineering using Polars and DuckDB."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import duckdb
import polars as pl

from src.config import AppConfig, load_config
from src.data.validate import clean_application_anomalies

logger = logging.getLogger(__name__)


def _sql_literal(path: Path) -> str:
    """Return a resolved POSIX path safely escaped for DuckDB single-quoted SQL literals."""
    return path.resolve().as_posix().replace("'", "''")


def _safe_ratio(numerator: pl.Expr, denominator_col: str) -> pl.Expr:
    """Divide ``numerator`` by ``denominator_col``, returning null when denominator is zero/null."""
    denom = pl.col(denominator_col).cast(pl.Float64)
    return (
        pl.when(denom.is_not_null() & (denom != 0.0))
        .then(numerator.cast(pl.Float64) / denom)
        .otherwise(None)
    )


def build_application_features(
    df: pl.DataFrame,
    anomaly_days_employed: int = 365243,
) -> pl.DataFrame:
    """Clean application anomalies and compute row-level domain ratios without leakage."""
    out = clean_application_anomalies(df, anomaly_days_employed=anomaly_days_employed)
    cols = set(out.columns)
    exprs: list[pl.Expr] = []

    if "DAYS_BIRTH" in cols:
        exprs.append((-pl.col("DAYS_BIRTH").cast(pl.Float64) / 365.25).alias("AGE_YEARS"))
    if "DAYS_EMPLOYED" in cols:
        exprs.append((-pl.col("DAYS_EMPLOYED").cast(pl.Float64) / 365.25).alias("EMPLOYED_YEARS"))
    if {"DAYS_EMPLOYED", "DAYS_BIRTH"}.issubset(cols):
        exprs.append(_safe_ratio(pl.col("DAYS_EMPLOYED"), "DAYS_BIRTH").alias("EMPLOYED_TO_AGE_RATIO"))

    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(cols):
        exprs.append(
            _safe_ratio(pl.col("AMT_CREDIT"), "AMT_INCOME_TOTAL").alias("CREDIT_TO_INCOME_RATIO")
        )
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(cols):
        exprs.append(
            _safe_ratio(pl.col("AMT_ANNUITY"), "AMT_INCOME_TOTAL").alias("ANNUITY_TO_INCOME_RATIO")
        )
    if {"AMT_ANNUITY", "AMT_CREDIT"}.issubset(cols):
        exprs.append(_safe_ratio(pl.col("AMT_ANNUITY"), "AMT_CREDIT").alias("CREDIT_TERM"))
    if {"AMT_GOODS_PRICE", "AMT_CREDIT"}.issubset(cols):
        exprs.append(
            _safe_ratio(pl.col("AMT_GOODS_PRICE"), "AMT_CREDIT").alias("GOODS_TO_CREDIT_RATIO")
        )
    if {"AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"}.issubset(cols):
        exprs.append(
            _safe_ratio(pl.col("AMT_INCOME_TOTAL"), "CNT_FAM_MEMBERS").alias(
                "INCOME_PER_FAMILY_MEMBER"
            )
        )
    if {"CNT_CHILDREN", "CNT_FAM_MEMBERS"}.issubset(cols):
        exprs.append(
            _safe_ratio(pl.col("CNT_CHILDREN"), "CNT_FAM_MEMBERS").alias("CHILDREN_RATIO")
        )

    ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in cols]
    if ext_cols:
        ext_list = pl.concat_list([pl.col(c).cast(pl.Float64) for c in ext_cols]).list.drop_nulls()
        exprs.extend(
            [
                ext_list.list.mean().alias("EXT_SOURCE_MEAN"),
                ext_list.list.min().alias("EXT_SOURCE_MIN"),
                ext_list.list.max().alias("EXT_SOURCE_MAX"),
                ext_list.list.std().alias("EXT_SOURCE_STD"),
                ext_list.list.len().cast(pl.Int8).alias("EXT_SOURCE_NON_NULL_COUNT"),
            ]
        )
    if {"EXT_SOURCE_1", "EXT_SOURCE_2"}.issubset(cols):
        exprs.append(
            (pl.col("EXT_SOURCE_1").cast(pl.Float64) * pl.col("EXT_SOURCE_2").cast(pl.Float64))
            .alias("EXT_SOURCE_1_X_2")
        )
    if {"EXT_SOURCE_2", "EXT_SOURCE_3"}.issubset(cols):
        exprs.append(
            (pl.col("EXT_SOURCE_2").cast(pl.Float64) * pl.col("EXT_SOURCE_3").cast(pl.Float64))
            .alias("EXT_SOURCE_2_X_3")
        )
    if {"EXT_SOURCE_1", "EXT_SOURCE_3"}.issubset(cols):
        exprs.append(
            (pl.col("EXT_SOURCE_1").cast(pl.Float64) * pl.col("EXT_SOURCE_3").cast(pl.Float64))
            .alias("EXT_SOURCE_1_X_3")
        )

    doc_cols = sorted(c for c in cols if c.startswith("FLAG_DOCUMENT_"))
    if doc_cols:
        exprs.append(
            pl.sum_horizontal([pl.col(c).fill_null(0).cast(pl.Int16) for c in doc_cols])
            .cast(pl.Int16)
            .alias("DOCUMENT_COUNT")
        )

    return out.with_columns(exprs) if exprs else out


def aggregate_bureau_features(
    conn: duckdb.DuckDBPyConnection,
    bureau_path: Path,
    bureau_balance_path: Path | None = None,
) -> pl.DataFrame:
    """Aggregate ``bureau`` and optional ``bureau_balance`` to 1 row per ``SK_ID_CURR``."""
    b_sql = _sql_literal(bureau_path)

    if bureau_balance_path is not None and bureau_balance_path.is_file():
        bb_sql = _sql_literal(bureau_balance_path)
        query = f"""
        WITH bb_agg AS (
            SELECT
                CAST(SK_ID_BUREAU AS BIGINT) AS SK_ID_BUREAU,
                CAST(COUNT(*) AS BIGINT) AS bb_months_count,
                CAST(SUM(CASE WHEN CAST(STATUS AS VARCHAR) IN ('1', '2', '3', '4', '5') THEN 1 ELSE 0 END) AS BIGINT)
                    AS bb_dpd_months_count,
                CAST(SUM(CASE WHEN CAST(STATUS AS VARCHAR) IN ('2', '3', '4', '5') THEN 1 ELSE 0 END) AS BIGINT)
                    AS bb_severe_dpd_count,
                CAST(SUM(CASE WHEN MONTHS_BALANCE >= -12 AND CAST(STATUS AS VARCHAR) IN ('1', '2', '3', '4', '5') THEN 1 ELSE 0 END) AS BIGINT)
                    AS bb_dpd_last_12m_count
            FROM read_parquet('{bb_sql}')
            GROUP BY SK_ID_BUREAU
        )
        SELECT
            CAST(b.SK_ID_CURR AS BIGINT) AS SK_ID_CURR,
            CAST(COUNT(*) AS BIGINT) AS bureau_loan_count,
            CAST(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) AS BIGINT) AS bureau_active_count,
            CAST(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Closed' THEN 1 ELSE 0 END) AS BIGINT) AS bureau_closed_count,
            CAST(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(*), 0) AS DOUBLE)
                AS bureau_active_ratio,
            CAST(COUNT(DISTINCT b.CREDIT_TYPE) AS BIGINT) AS bureau_credit_type_nunique,
            CAST(MIN(b.DAYS_CREDIT) AS DOUBLE) AS bureau_days_credit_min,
            CAST(MAX(b.DAYS_CREDIT) AS DOUBLE) AS bureau_days_credit_max,
            CAST(AVG(b.DAYS_CREDIT) AS DOUBLE) AS bureau_days_credit_mean,
            CAST(MAX(b.CREDIT_DAY_OVERDUE) AS DOUBLE) AS bureau_credit_day_overdue_max,
            CAST(SUM(COALESCE(b.AMT_CREDIT_SUM, 0.0)) AS DOUBLE) AS bureau_amt_credit_sum_total,
            CAST(SUM(COALESCE(b.AMT_CREDIT_SUM_DEBT, 0.0)) AS DOUBLE) AS bureau_amt_credit_debt_total,
            CAST(SUM(COALESCE(b.AMT_CREDIT_SUM_OVERDUE, 0.0)) AS DOUBLE) AS bureau_amt_credit_overdue_total,
            CAST(MAX(b.AMT_CREDIT_SUM_OVERDUE) AS DOUBLE) AS bureau_amt_credit_overdue_max,
            CAST(SUM(COALESCE(b.AMT_CREDIT_SUM_DEBT, 0.0)) * 1.0 / NULLIF(SUM(COALESCE(b.AMT_CREDIT_SUM, 0.0)), 0.0) AS DOUBLE)
                AS bureau_debt_to_credit_ratio,
            CAST(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN COALESCE(b.AMT_CREDIT_SUM_DEBT, 0.0) ELSE 0.0 END) AS DOUBLE)
                AS bureau_active_debt_sum,
            CAST(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN COALESCE(b.AMT_CREDIT_SUM, 0.0) ELSE 0.0 END) AS DOUBLE)
                AS bureau_active_credit_sum,
            CAST(
                SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN COALESCE(b.AMT_CREDIT_SUM_DEBT, 0.0) ELSE 0.0 END) * 1.0
                / NULLIF(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN COALESCE(b.AMT_CREDIT_SUM, 0.0) ELSE 0.0 END), 0.0)
                AS DOUBLE
            ) AS bureau_active_debt_to_credit_ratio,
            CAST(SUM(COALESCE(b.CNT_CREDIT_PROLONG, 0)) AS BIGINT) AS bureau_prolong_sum,
            CAST(SUM(COALESCE(bb.bb_dpd_months_count, 0)) AS BIGINT) AS bureau_bb_dpd_months_sum,
            CAST(SUM(COALESCE(bb.bb_severe_dpd_count, 0)) AS BIGINT) AS bureau_bb_severe_dpd_sum,
            CAST(SUM(COALESCE(bb.bb_dpd_last_12m_count, 0)) AS BIGINT) AS bureau_bb_dpd_last_12m_sum
        FROM read_parquet('{b_sql}') b
        LEFT JOIN bb_agg bb
            ON CAST(b.SK_ID_BUREAU AS BIGINT) = bb.SK_ID_BUREAU
        GROUP BY CAST(b.SK_ID_CURR AS BIGINT)
        """
    else:
        query = f"""
        SELECT
            CAST(b.SK_ID_CURR AS BIGINT) AS SK_ID_CURR,
            CAST(COUNT(*) AS BIGINT) AS bureau_loan_count,
            CAST(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) AS BIGINT) AS bureau_active_count,
            CAST(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Closed' THEN 1 ELSE 0 END) AS BIGINT) AS bureau_closed_count,
            CAST(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(*), 0) AS DOUBLE)
                AS bureau_active_ratio,
            CAST(COUNT(DISTINCT b.CREDIT_TYPE) AS BIGINT) AS bureau_credit_type_nunique,
            CAST(MIN(b.DAYS_CREDIT) AS DOUBLE) AS bureau_days_credit_min,
            CAST(MAX(b.DAYS_CREDIT) AS DOUBLE) AS bureau_days_credit_max,
            CAST(AVG(b.DAYS_CREDIT) AS DOUBLE) AS bureau_days_credit_mean,
            CAST(MAX(b.CREDIT_DAY_OVERDUE) AS DOUBLE) AS bureau_credit_day_overdue_max,
            CAST(SUM(COALESCE(b.AMT_CREDIT_SUM, 0.0)) AS DOUBLE) AS bureau_amt_credit_sum_total,
            CAST(SUM(COALESCE(b.AMT_CREDIT_SUM_DEBT, 0.0)) AS DOUBLE) AS bureau_amt_credit_debt_total,
            CAST(SUM(COALESCE(b.AMT_CREDIT_SUM_OVERDUE, 0.0)) AS DOUBLE) AS bureau_amt_credit_overdue_total,
            CAST(MAX(b.AMT_CREDIT_SUM_OVERDUE) AS DOUBLE) AS bureau_amt_credit_overdue_max,
            CAST(SUM(COALESCE(b.AMT_CREDIT_SUM_DEBT, 0.0)) * 1.0 / NULLIF(SUM(COALESCE(b.AMT_CREDIT_SUM, 0.0)), 0.0) AS DOUBLE)
                AS bureau_debt_to_credit_ratio,
            CAST(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN COALESCE(b.AMT_CREDIT_SUM_DEBT, 0.0) ELSE 0.0 END) AS DOUBLE)
                AS bureau_active_debt_sum,
            CAST(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN COALESCE(b.AMT_CREDIT_SUM, 0.0) ELSE 0.0 END) AS DOUBLE)
                AS bureau_active_credit_sum,
            CAST(
                SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN COALESCE(b.AMT_CREDIT_SUM_DEBT, 0.0) ELSE 0.0 END) * 1.0
                / NULLIF(SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN COALESCE(b.AMT_CREDIT_SUM, 0.0) ELSE 0.0 END), 0.0)
                AS DOUBLE
            ) AS bureau_active_debt_to_credit_ratio,
            CAST(SUM(COALESCE(b.CNT_CREDIT_PROLONG, 0)) AS BIGINT) AS bureau_prolong_sum,
            CAST(NULL AS BIGINT) AS bureau_bb_dpd_months_sum,
            CAST(NULL AS BIGINT) AS bureau_bb_severe_dpd_sum,
            CAST(NULL AS BIGINT) AS bureau_bb_dpd_last_12m_sum
        FROM read_parquet('{b_sql}') b
        GROUP BY CAST(b.SK_ID_CURR AS BIGINT)
        """

    return conn.sql(query).pl()


def aggregate_previous_application_features(
    conn: duckdb.DuckDBPyConnection,
    prev_app_path: Path,
) -> pl.DataFrame:
    """Aggregate ``previous_application`` history to 1 row per ``SK_ID_CURR``."""
    p_sql = _sql_literal(prev_app_path)
    query = f"""
    SELECT
        CAST(SK_ID_CURR AS BIGINT) AS SK_ID_CURR,
        CAST(COUNT(*) AS BIGINT) AS prev_app_count,
        CAST(SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END) AS BIGINT) AS prev_approved_count,
        CAST(SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END) AS BIGINT) AS prev_refused_count,
        CAST(SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Canceled' THEN 1 ELSE 0 END) AS BIGINT) AS prev_canceled_count,
        CAST(SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(*), 0) AS DOUBLE)
            AS prev_approval_rate,
        CAST(SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(*), 0) AS DOUBLE)
            AS prev_refusal_rate,
        CAST(AVG(AMT_APPLICATION) AS DOUBLE) AS prev_amt_application_mean,
        CAST(AVG(AMT_CREDIT) AS DOUBLE) AS prev_amt_credit_mean,
        CAST(MAX(AMT_CREDIT) AS DOUBLE) AS prev_amt_credit_max,
        CAST(AVG(AMT_ANNUITY) AS DOUBLE) AS prev_amt_annuity_mean,
        CAST(AVG(CASE WHEN AMT_CREDIT > 0 THEN AMT_APPLICATION * 1.0 / AMT_CREDIT ELSE NULL END) AS DOUBLE)
            AS prev_app_to_credit_ratio_mean,
        CAST(AVG(RATE_DOWN_PAYMENT) AS DOUBLE) AS prev_down_payment_ratio_mean,
        CAST(MIN(DAYS_DECISION) AS DOUBLE) AS prev_days_decision_min,
        CAST(MAX(DAYS_DECISION) AS DOUBLE) AS prev_days_decision_max,
        CAST(AVG(DAYS_DECISION) AS DOUBLE) AS prev_days_decision_mean,
        CAST(MAX(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN DAYS_DECISION ELSE NULL END) AS DOUBLE)
            AS prev_last_approved_days,
        CAST(MAX(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN DAYS_DECISION ELSE NULL END) AS DOUBLE)
            AS prev_last_refused_days,
        CAST(AVG(CNT_PAYMENT) AS DOUBLE) AS prev_cnt_payment_mean
    FROM read_parquet('{p_sql}')
    GROUP BY CAST(SK_ID_CURR AS BIGINT)
    """
    return conn.sql(query).pl()


def aggregate_installments_features(
    conn: duckdb.DuckDBPyConnection,
    installments_path: Path,
) -> pl.DataFrame:
    """Aggregate ``installments_payments`` delays and underpayments to 1 row per ``SK_ID_CURR``."""
    i_sql = _sql_literal(installments_path)
    query = f"""
    WITH inst_base AS (
        SELECT
            CAST(SK_ID_CURR AS BIGINT) AS SK_ID_CURR,
            CAST(SK_ID_PREV AS BIGINT) AS SK_ID_PREV,
            DAYS_INSTALMENT,
            CASE
                WHEN DAYS_ENTRY_PAYMENT IS NOT NULL AND DAYS_INSTALMENT IS NOT NULL
                    THEN GREATEST(CAST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT AS DOUBLE), 0.0)
                ELSE NULL
            END AS dpd,
            CASE
                WHEN DAYS_ENTRY_PAYMENT IS NOT NULL AND DAYS_INSTALMENT IS NOT NULL
                    THEN GREATEST(CAST(DAYS_INSTALMENT - DAYS_ENTRY_PAYMENT AS DOUBLE), 0.0)
                ELSE NULL
            END AS dbd,
            CASE
                WHEN AMT_INSTALMENT IS NOT NULL AND AMT_PAYMENT IS NOT NULL
                    THEN CAST(AMT_INSTALMENT - AMT_PAYMENT AS DOUBLE)
                ELSE NULL
            END AS payment_diff,
            CASE
                WHEN AMT_INSTALMENT IS NOT NULL AND AMT_INSTALMENT != 0 AND AMT_PAYMENT IS NOT NULL
                    THEN CAST(AMT_PAYMENT AS DOUBLE) / CAST(AMT_INSTALMENT AS DOUBLE)
                ELSE NULL
            END AS payment_ratio,
            CASE WHEN DAYS_INSTALMENT >= -180 THEN 1 ELSE 0 END AS is_last_180d
        FROM read_parquet('{i_sql}')
    )
    SELECT
        SK_ID_CURR,
        CAST(COUNT(*) AS BIGINT) AS inst_count,
        CAST(COUNT(DISTINCT SK_ID_PREV) AS BIGINT) AS inst_prev_nunique,
        CAST(MAX(dpd) AS DOUBLE) AS inst_dpd_max,
        CAST(AVG(dpd) AS DOUBLE) AS inst_dpd_mean,
        CAST(SUM(CASE WHEN dpd > 0.0 THEN 1 ELSE 0 END) AS BIGINT) AS inst_late_count,
        CAST(SUM(CASE WHEN dpd > 0.0 THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(dpd), 0) AS DOUBLE)
            AS inst_late_rate,
        CAST(AVG(dbd) AS DOUBLE) AS inst_dbd_mean,
        CAST(SUM(payment_diff) AS DOUBLE) AS inst_payment_diff_sum,
        CAST(AVG(payment_diff) AS DOUBLE) AS inst_payment_diff_mean,
        CAST(SUM(CASE WHEN payment_diff > 0.0 THEN 1 ELSE 0 END) AS BIGINT) AS inst_underpaid_count,
        CAST(SUM(CASE WHEN payment_diff > 0.0 THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(payment_diff), 0) AS DOUBLE)
            AS inst_underpaid_rate,
        CAST(AVG(payment_ratio) AS DOUBLE) AS inst_payment_ratio_mean,
        CAST(MIN(payment_ratio) AS DOUBLE) AS inst_payment_ratio_min,
        CAST(SUM(is_last_180d) AS BIGINT) AS inst_last_180d_count,
        CAST(MAX(CASE WHEN is_last_180d = 1 THEN dpd ELSE NULL END) AS DOUBLE) AS inst_last_180d_dpd_max,
        CAST(
            SUM(CASE WHEN is_last_180d = 1 AND dpd > 0.0 THEN 1 ELSE 0 END) * 1.0
            / NULLIF(SUM(CASE WHEN is_last_180d = 1 AND dpd IS NOT NULL THEN 1 ELSE 0 END), 0)
            AS DOUBLE
        ) AS inst_last_180d_late_rate,
        CAST(
            SUM(CASE WHEN is_last_180d = 1 AND payment_diff > 0.0 THEN 1 ELSE 0 END) * 1.0
            / NULLIF(SUM(CASE WHEN is_last_180d = 1 AND payment_diff IS NOT NULL THEN 1 ELSE 0 END), 0)
            AS DOUBLE
        ) AS inst_last_180d_underpaid_rate,
        CAST(
            (
                SUM(CASE WHEN is_last_180d = 1 AND dpd > 0.0 THEN 1 ELSE 0 END) * 1.0
                / NULLIF(SUM(CASE WHEN is_last_180d = 1 AND dpd IS NOT NULL THEN 1 ELSE 0 END), 0)
            ) - (
                SUM(CASE WHEN dpd > 0.0 THEN 1 ELSE 0 END) * 1.0
                / NULLIF(COUNT(dpd), 0)
            )
            AS DOUBLE
        ) AS inst_late_rate_trend_180d
    FROM inst_base
    GROUP BY SK_ID_CURR
    """
    return conn.sql(query).pl()


def aggregate_pos_cash_features(
    conn: duckdb.DuckDBPyConnection,
    pos_path: Path,
) -> pl.DataFrame:
    """Aggregate ``pos_cash_balance`` monthly snapshots to 1 row per ``SK_ID_CURR``."""
    pos_sql = _sql_literal(pos_path)
    query = f"""
    SELECT
        CAST(SK_ID_CURR AS BIGINT) AS SK_ID_CURR,
        CAST(COUNT(*) AS BIGINT) AS pos_months_count,
        CAST(COUNT(DISTINCT SK_ID_PREV) AS BIGINT) AS pos_prev_nunique,
        CAST(MAX(SK_DPD) AS DOUBLE) AS pos_dpd_max,
        CAST(AVG(SK_DPD) AS DOUBLE) AS pos_dpd_mean,
        CAST(MAX(SK_DPD_DEF) AS DOUBLE) AS pos_dpd_def_max,
        CAST(SUM(CASE WHEN SK_DPD > 0 THEN 1 ELSE 0 END) AS BIGINT) AS pos_dpd_months_count,
        CAST(SUM(CASE WHEN SK_DPD > 0 THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(SK_DPD), 0) AS DOUBLE)
            AS pos_dpd_rate,
        CAST(SUM(CASE WHEN MONTHS_BALANCE >= -12 AND SK_DPD > 0 THEN 1 ELSE 0 END) AS BIGINT)
            AS pos_last_12m_dpd_count,
        CAST(SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Completed' THEN 1 ELSE 0 END) AS BIGINT)
            AS pos_completed_count,
        CAST(SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Active' THEN 1 ELSE 0 END) AS BIGINT)
            AS pos_active_count,
        CAST(AVG(CNT_INSTALMENT_FUTURE) AS DOUBLE) AS pos_cnt_instalment_future_mean
    FROM read_parquet('{pos_sql}')
    GROUP BY CAST(SK_ID_CURR AS BIGINT)
    """
    return conn.sql(query).pl()


def aggregate_credit_card_features(
    conn: duckdb.DuckDBPyConnection,
    cc_path: Path,
) -> pl.DataFrame:
    """Aggregate ``credit_card_balance`` utilization and DPD to 1 row per ``SK_ID_CURR``."""
    cc_sql = _sql_literal(cc_path)
    query = f"""
    WITH cc_base AS (
        SELECT
            CAST(SK_ID_CURR AS BIGINT) AS SK_ID_CURR,
            CAST(SK_ID_PREV AS BIGINT) AS SK_ID_PREV,
            MONTHS_BALANCE,
            AMT_BALANCE,
            AMT_CREDIT_LIMIT_ACTUAL,
            AMT_DRAWINGS_CURRENT,
            AMT_DRAWINGS_ATM_CURRENT,
            AMT_PAYMENT_TOTAL_CURRENT,
            SK_DPD,
            SK_DPD_DEF,
            CASE
                WHEN AMT_CREDIT_LIMIT_ACTUAL IS NOT NULL AND AMT_CREDIT_LIMIT_ACTUAL > 0 AND AMT_BALANCE IS NOT NULL
                    THEN CAST(AMT_BALANCE AS DOUBLE) / CAST(AMT_CREDIT_LIMIT_ACTUAL AS DOUBLE)
                ELSE NULL
            END AS utilization
        FROM read_parquet('{cc_sql}')
    )
    SELECT
        SK_ID_CURR,
        CAST(COUNT(*) AS BIGINT) AS cc_months_count,
        CAST(COUNT(DISTINCT SK_ID_PREV) AS BIGINT) AS cc_prev_nunique,
        CAST(AVG(AMT_BALANCE) AS DOUBLE) AS cc_balance_mean,
        CAST(MAX(AMT_BALANCE) AS DOUBLE) AS cc_balance_max,
        CAST(AVG(AMT_CREDIT_LIMIT_ACTUAL) AS DOUBLE) AS cc_limit_mean,
        CAST(MAX(AMT_CREDIT_LIMIT_ACTUAL) AS DOUBLE) AS cc_limit_max,
        CAST(AVG(utilization) AS DOUBLE) AS cc_utilization_mean,
        CAST(MAX(utilization) AS DOUBLE) AS cc_utilization_max,
        CAST(AVG(CASE WHEN MONTHS_BALANCE >= -6 THEN utilization ELSE NULL END) AS DOUBLE)
            AS cc_last_6m_utilization_mean,
        CAST(AVG(AMT_DRAWINGS_CURRENT) AS DOUBLE) AS cc_drawings_mean,
        CAST(AVG(AMT_DRAWINGS_ATM_CURRENT) AS DOUBLE) AS cc_atm_drawings_mean,
        CAST(AVG(AMT_PAYMENT_TOTAL_CURRENT) AS DOUBLE) AS cc_payment_total_mean,
        CAST(MAX(SK_DPD) AS DOUBLE) AS cc_dpd_max,
        CAST(MAX(SK_DPD_DEF) AS DOUBLE) AS cc_dpd_def_max,
        CAST(SUM(CASE WHEN SK_DPD > 0 THEN 1 ELSE 0 END) AS BIGINT) AS cc_dpd_months_count,
        CAST(SUM(CASE WHEN SK_DPD > 0 THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(SK_DPD), 0) AS DOUBLE)
            AS cc_dpd_rate
    FROM cc_base
    GROUP BY SK_ID_CURR
    """
    return conn.sql(query).pl()


def build_feature_dataset(
    parquet_dir: Path,
    split: str = "train",
    anomaly_days_employed: int = 365243,
    allow_missing_aux: bool = False,
) -> pl.DataFrame:
    """Build complete feature table for ``train`` or ``test`` without row fan-out or leakage."""
    parquet_dir = Path(parquet_dir)
    app_path = parquet_dir / f"application_{split}.parquet"
    if not app_path.is_file():
        raise FileNotFoundError(f"Application Parquet file not found: {app_path}")

    app_df = pl.read_parquet(app_path).with_columns(pl.col("SK_ID_CURR").cast(pl.Int64))
    result = build_application_features(app_df, anomaly_days_employed=anomaly_days_employed)

    aux_specs: list[tuple[str, Path, bool]] = [
        ("bureau", parquet_dir / "bureau.parquet", True),
        ("previous_application", parquet_dir / "previous_application.parquet", False),
        ("installments_payments", parquet_dir / "installments_payments.parquet", False),
        ("pos_cash_balance", parquet_dir / "pos_cash_balance.parquet", False),
        ("credit_card_balance", parquet_dir / "credit_card_balance.parquet", False),
    ]
    bb_path = parquet_dir / "bureau_balance.parquet"

    conn = duckdb.connect(":memory:")
    try:
        for name, path, _ in aux_specs:
            if not path.is_file():
                if allow_missing_aux:
                    logger.warning("Auxiliary Parquet %s not found; skipping join.", path)
                    continue
                raise FileNotFoundError(f"Required auxiliary Parquet file not found: {path}")

            if name == "bureau":
                bb_arg = bb_path if bb_path.is_file() else None
                if bb_arg is None and not allow_missing_aux:
                    raise FileNotFoundError(f"Required auxiliary Parquet file not found: {bb_path}")
                agg_df = aggregate_bureau_features(conn, path, bb_arg)
            elif name == "previous_application":
                agg_df = aggregate_previous_application_features(conn, path)
            elif name == "installments_payments":
                agg_df = aggregate_installments_features(conn, path)
            elif name == "pos_cash_balance":
                agg_df = aggregate_pos_cash_features(conn, path)
            elif name == "credit_card_balance":
                agg_df = aggregate_credit_card_features(conn, path)
            else:
                continue

            result = result.join(agg_df, on="SK_ID_CURR", how="left", validate="1:1")
    finally:
        conn.close()

    cross_exprs: list[pl.Expr] = []
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL", "bureau_active_debt_sum"}.issubset(result.columns):
        total_debt = pl.col("AMT_CREDIT").cast(pl.Float64) + pl.col(
            "bureau_active_debt_sum"
        ).fill_null(0.0).cast(pl.Float64)
        cross_exprs.append(_safe_ratio(total_debt, "AMT_INCOME_TOTAL").alias("TOTAL_DEBT_TO_INCOME"))

    if {"bureau_amt_credit_sum_total", "AMT_CREDIT"}.issubset(result.columns):
        cross_exprs.append(
            _safe_ratio(pl.col("bureau_amt_credit_sum_total"), "AMT_CREDIT").alias(
                "BUREAU_TO_APP_CREDIT_RATIO"
            )
        )

    if cross_exprs:
        result = result.with_columns(cross_exprs)

    if result.height != app_df.height:
        raise RuntimeError(
            f"Row count mismatch after joins for split='{split}': "
            f"expected {app_df.height}, got {result.height}"
        )

    return result


def run_feature_pipeline(
    config: AppConfig,
    splits: tuple[str, ...] = ("train", "test"),
    allow_missing_aux: bool = False,
) -> dict[str, Path]:
    """Run feature engineering for requested splits and write ZSTD Parquet outputs."""
    out_dir = Path(config.paths.processed_data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}
    built_columns: dict[str, set[str]] = {}

    for split in splits:
        logger.info("Building features for split '%s'...", split)
        feat_df = build_feature_dataset(
            parquet_dir=config.paths.parquet_data_dir,
            split=split,
            anomaly_days_employed=config.data.anomaly_days_employed,
            allow_missing_aux=allow_missing_aux,
        )
        out_path = out_dir / f"{split}_features.parquet"
        feat_df.write_parquet(out_path, compression="zstd")
        size_mb = out_path.stat().st_size / (1024 * 1024)
        logger.info(
            "Wrote %s: %d rows x %d cols (%.2f MB)",
            out_path,
            feat_df.height,
            feat_df.width,
            size_mb,
        )
        outputs[split] = out_path
        built_columns[split] = set(feat_df.columns)

    if {"train", "test"}.issubset(built_columns):
        train_only = built_columns["train"] - {config.data.target_col}
        test_cols = built_columns["test"]
        if train_only != test_cols:
            diff_train = sorted(train_only - test_cols)
            diff_test = sorted(test_cols - train_only)
            raise RuntimeError(
                f"Train/test feature schema mismatch! train_only={diff_train}, test_only={diff_test}"
            )
        logger.info("Verified exact train/test feature schema parity (%d features).", len(test_cols))

    return outputs


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for building train and test feature Parquet files."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Build leakage-free multi-table features for Home Credit dataset."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "test"],
        choices=["train", "test"],
        help="Dataset splits to process.",
    )
    parser.add_argument(
        "--allow-missing-aux",
        action="store_true",
        help="Allow skipping missing auxiliary Parquet files.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run_feature_pipeline(
        config=cfg,
        splits=tuple(args.splits),
        allow_missing_aux=args.allow_missing_aux,
    )


if __name__ == "__main__":
    main()
