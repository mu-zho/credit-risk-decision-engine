"""Unit tests for leakage-free multi-table feature engineering."""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl
import pytest

from src.features.build_features import build_feature_dataset


@pytest.fixture()
def synthetic_parquets(tmp_path: Path) -> Path:
    """Create a complete 8-table synthetic Home Credit Parquet directory."""
    pq_dir = tmp_path / "parquet"
    pq_dir.mkdir()

    pl.DataFrame(
        {
            "SK_ID_CURR": [101, 102, 103],
            "TARGET": [0, 1, 0],
            "AMT_INCOME_TOTAL": [100000.0, 50000.0, 80000.0],
            "AMT_CREDIT": [200000.0, 150000.0, 160000.0],
            "AMT_ANNUITY": [20000.0, 15000.0, 16000.0],
            "AMT_GOODS_PRICE": [180000.0, 150000.0, 160000.0],
            "CNT_FAM_MEMBERS": [2.0, 1.0, 4.0],
            "CNT_CHILDREN": [1, 0, 2],
            "DAYS_BIRTH": [-14610, -18262, -10957],
            "DAYS_EMPLOYED": [-1461, 365243, -365],
            "EXT_SOURCE_1": [0.6, 0.2, None],
            "EXT_SOURCE_2": [0.4, None, 0.5],
            "EXT_SOURCE_3": [0.8, 0.6, None],
            "FLAG_DOCUMENT_2": [1, 0, 0],
            "FLAG_DOCUMENT_3": [1, 1, 0],
        }
    ).write_parquet(pq_dir / "application_train.parquet")

    pl.DataFrame(
        {
            "SK_ID_CURR": [201, 202],
            "AMT_INCOME_TOTAL": [120000.0, 90000.0],
            "AMT_CREDIT": [240000.0, 180000.0],
            "AMT_ANNUITY": [24000.0, 18000.0],
            "AMT_GOODS_PRICE": [200000.0, 170000.0],
            "CNT_FAM_MEMBERS": [2.0, 3.0],
            "CNT_CHILDREN": [0, 1],
            "DAYS_BIRTH": [-12000, -16000],
            "DAYS_EMPLOYED": [-1000, 365243],
            "EXT_SOURCE_1": [0.5, 0.3],
            "EXT_SOURCE_2": [0.6, 0.4],
            "EXT_SOURCE_3": [0.7, None],
            "FLAG_DOCUMENT_2": [1, 0],
            "FLAG_DOCUMENT_3": [0, 1],
        }
    ).write_parquet(pq_dir / "application_test.parquet")

    pl.DataFrame(
        {
            "SK_ID_CURR": [101, 101, 201],
            "SK_ID_BUREAU": [1, 2, 3],
            "CREDIT_ACTIVE": ["Active", "Closed", "Active"],
            "CREDIT_TYPE": ["Consumer credit", "Credit card", "Consumer credit"],
            "DAYS_CREDIT": [-400, -800, -200],
            "CREDIT_DAY_OVERDUE": [0, 5, 0],
            "AMT_CREDIT_SUM": [100000.0, 100000.0, 50000.0],
            "AMT_CREDIT_SUM_DEBT": [40000.0, 0.0, 10000.0],
            "AMT_CREDIT_SUM_OVERDUE": [0.0, 500.0, 0.0],
            "CNT_CREDIT_PROLONG": [0, 1, 0],
        }
    ).write_parquet(pq_dir / "bureau.parquet")

    pl.DataFrame(
        {
            "SK_ID_BUREAU": [1, 1, 2, 3],
            "MONTHS_BALANCE": [-2, -18, -3, -1],
            "STATUS": ["1", "2", "0", "0"],
        }
    ).write_parquet(pq_dir / "bureau_balance.parquet")

    pl.DataFrame(
        {
            "SK_ID_CURR": [101, 101, 101, 201],
            "SK_ID_PREV": [10, 11, 12, 20],
            "NAME_CONTRACT_STATUS": ["Approved", "Approved", "Refused", "Canceled"],
            "AMT_APPLICATION": [50000.0, 30000.0, 80000.0, 20000.0],
            "AMT_CREDIT": [50000.0, 30000.0, 100000.0, 20000.0],
            "AMT_ANNUITY": [5000.0, 3000.0, None, 2000.0],
            "RATE_DOWN_PAYMENT": [0.1, 0.0, None, 0.0],
            "DAYS_DECISION": [-100, -300, -50, -90],
            "CNT_PAYMENT": [12.0, 10.0, None, 6.0],
        }
    ).write_parquet(pq_dir / "previous_application.parquet")

    pl.DataFrame(
        {
            "SK_ID_CURR": [101, 101, 101, 101, 201],
            "SK_ID_PREV": [10, 10, 10, 10, 20],
            "DAYS_INSTALMENT": [-400, -300, -100, -30, -60],
            "DAYS_ENTRY_PAYMENT": [-405, -290, -95, -25, -60],
            "AMT_INSTALMENT": [1000.0, 1000.0, 1000.0, 1000.0, 500.0],
            "AMT_PAYMENT": [1000.0, 800.0, 1000.0, 1000.0, 500.0],
        }
    ).write_parquet(pq_dir / "installments_payments.parquet")

    pl.DataFrame(
        {
            "SK_ID_CURR": [101, 101, 201],
            "SK_ID_PREV": [10, 10, 20],
            "MONTHS_BALANCE": [-20, -6, -1],
            "SK_DPD": [0, 4, 0],
            "SK_DPD_DEF": [0, 2, 0],
            "NAME_CONTRACT_STATUS": ["Completed", "Active", "Active"],
            "CNT_INSTALMENT_FUTURE": [0.0, 6.0, 5.0],
        }
    ).write_parquet(pq_dir / "pos_cash_balance.parquet")

    pl.DataFrame(
        {
            "SK_ID_CURR": [101, 101, 201],
            "SK_ID_PREV": [50, 50, 60],
            "MONTHS_BALANCE": [-12, -2, -1],
            "AMT_BALANCE": [2000.0, 8000.0, 1000.0],
            "AMT_CREDIT_LIMIT_ACTUAL": [10000.0, 10000.0, 5000.0],
            "AMT_DRAWINGS_CURRENT": [500.0, 1500.0, 0.0],
            "AMT_DRAWINGS_ATM_CURRENT": [100.0, 300.0, 0.0],
            "AMT_PAYMENT_TOTAL_CURRENT": [400.0, 600.0, 200.0],
            "SK_DPD": [0, 0, 0],
            "SK_DPD_DEF": [0, 0, 0],
        }
    ).write_parquet(pq_dir / "credit_card_balance.parquet")

    return pq_dir


def test_no_row_fanout_and_exact_id_preservation(synthetic_parquets: Path) -> None:
    """Joining 1:N and 1:N:M tables must preserve exact primary row count and IDs."""
    train_feat = build_feature_dataset(synthetic_parquets, split="train")
    assert train_feat.height == 3
    assert train_feat["SK_ID_CURR"].to_list() == [101, 102, 103]
    assert train_feat["SK_ID_CURR"].n_unique() == 3


def test_application_ratios_and_anomaly_cleaning(synthetic_parquets: Path) -> None:
    """Verify sentinel DAYS_EMPLOYED cleaning, financial ratios, and EXT_SOURCE stats."""
    df = build_feature_dataset(synthetic_parquets, split="train")
    row_101 = df.filter(pl.col("SK_ID_CURR") == 101).to_dicts()[0]
    row_102 = df.filter(pl.col("SK_ID_CURR") == 102).to_dicts()[0]
    row_103 = df.filter(pl.col("SK_ID_CURR") == 103).to_dicts()[0]

    assert row_101["DAYS_EMPLOYED_ANOM"] == 0
    assert row_101["AGE_YEARS"] == pytest.approx(14610 / 365.25)
    assert row_101["EMPLOYED_YEARS"] == pytest.approx(1461 / 365.25)
    assert row_101["CREDIT_TO_INCOME_RATIO"] == pytest.approx(2.0)
    assert row_101["ANNUITY_TO_INCOME_RATIO"] == pytest.approx(0.2)
    assert row_101["CREDIT_TERM"] == pytest.approx(0.1)
    assert row_101["GOODS_TO_CREDIT_RATIO"] == pytest.approx(0.9)
    assert row_101["EXT_SOURCE_MEAN"] == pytest.approx(0.6)
    assert row_101["EXT_SOURCE_STD"] == pytest.approx(0.2)
    assert row_101["EXT_SOURCE_NON_NULL_COUNT"] == 3
    assert row_101["DOCUMENT_COUNT"] == 2

    assert row_102["DAYS_EMPLOYED_ANOM"] == 1
    assert row_102["EMPLOYED_YEARS"] is None
    assert row_102["EXT_SOURCE_MEAN"] == pytest.approx(0.4)
    assert row_102["EXT_SOURCE_NON_NULL_COUNT"] == 2
    assert row_102["DOCUMENT_COUNT"] == 1

    assert row_103["EXT_SOURCE_NON_NULL_COUNT"] == 1
    assert row_103["EXT_SOURCE_STD"] is None
    assert row_103["DOCUMENT_COUNT"] == 0


def test_auxiliary_aggregation_math(synthetic_parquets: Path) -> None:
    """Verify exact aggregation math across all 5 auxiliary groups and cross-table ratios."""
    df = build_feature_dataset(synthetic_parquets, split="train")
    row_101 = df.filter(pl.col("SK_ID_CURR") == 101).to_dicts()[0]
    row_103 = df.filter(pl.col("SK_ID_CURR") == 103).to_dicts()[0]

    # Bureau + Bureau Balance (1:N:M safely rolled up per SK_ID_BUREAU first)
    assert row_101["bureau_loan_count"] == 2
    assert row_101["bureau_active_ratio"] == pytest.approx(0.5)
    assert row_101["bureau_debt_to_credit_ratio"] == pytest.approx(0.2)
    assert row_101["bureau_bb_dpd_months_sum"] == 2
    assert row_101["bureau_bb_severe_dpd_sum"] == 1
    assert row_101["bureau_bb_dpd_last_12m_sum"] == 1

    # Previous application
    assert row_101["prev_approval_rate"] == pytest.approx(2.0 / 3.0)
    assert row_101["prev_refusal_rate"] == pytest.approx(1.0 / 3.0)
    assert row_101["prev_last_approved_days"] == pytest.approx(-100.0)
    assert row_101["prev_last_refused_days"] == pytest.approx(-50.0)

    # Installments payments
    assert row_101["inst_dpd_max"] == pytest.approx(10.0)
    assert row_101["inst_late_rate"] == pytest.approx(0.75)
    assert row_101["inst_last_180d_late_rate"] == pytest.approx(1.0)
    assert row_101["inst_late_rate_trend_180d"] == pytest.approx(0.25)
    assert row_101["inst_underpaid_rate"] == pytest.approx(0.25)

    # POS cash & Credit card
    assert row_101["pos_dpd_max"] == pytest.approx(4.0)
    assert row_101["pos_last_12m_dpd_count"] == 1
    assert row_101["cc_utilization_mean"] == pytest.approx(0.5)
    assert row_101["cc_utilization_max"] == pytest.approx(0.8)
    assert row_101["cc_last_6m_utilization_mean"] == pytest.approx(0.8)

    # Cross-table ratios
    assert row_101["TOTAL_DEBT_TO_INCOME"] == pytest.approx(2.4)
    assert row_101["BUREAU_TO_APP_CREDIT_RATIO"] == pytest.approx(1.0)

    # Client 103 has no bureau records -> TOTAL_DEBT_TO_INCOME still uses AMT_CREDIT / AMT_INCOME_TOTAL
    assert row_103["bureau_loan_count"] is None
    assert row_103["TOTAL_DEBT_TO_INCOME"] == pytest.approx(2.0)


def test_zero_target_leakage_and_train_test_schema_parity(synthetic_parquets: Path) -> None:
    """Flipping TARGET must not alter any engineered feature, and train/test schemas must match."""
    train_a = build_feature_dataset(synthetic_parquets, split="train")
    test_df = build_feature_dataset(synthetic_parquets, split="test")

    assert set(train_a.columns) - {"TARGET"} == set(test_df.columns)

    # Flip TARGET values and rebuild -> every feature column must remain bit-for-bit identical.
    train_path = synthetic_parquets / "application_train.parquet"
    flipped = pl.read_parquet(train_path).with_columns((1 - pl.col("TARGET")).alias("TARGET"))
    flipped.write_parquet(train_path)

    train_b = build_feature_dataset(synthetic_parquets, split="train")
    assert train_a.drop("TARGET").equals(train_b.drop("TARGET"))


def test_zero_division_safety_no_infinities(tmp_path: Path) -> None:
    """Zero denominators across application and auxiliary tables must yield null, never inf."""
    pq_dir = tmp_path / "zero_pq"
    pq_dir.mkdir()

    pl.DataFrame(
        {
            "SK_ID_CURR": [1],
            "TARGET": [0],
            "AMT_INCOME_TOTAL": [0.0],
            "AMT_CREDIT": [0.0],
            "AMT_ANNUITY": [100.0],
            "AMT_GOODS_PRICE": [100.0],
            "CNT_FAM_MEMBERS": [0.0],
            "CNT_CHILDREN": [0],
            "DAYS_BIRTH": [0],
            "DAYS_EMPLOYED": [-100],
        }
    ).write_parquet(pq_dir / "application_train.parquet")

    pl.DataFrame(
        {
            "SK_ID_CURR": [1],
            "SK_ID_BUREAU": [10],
            "CREDIT_ACTIVE": ["Active"],
            "CREDIT_TYPE": ["Consumer credit"],
            "DAYS_CREDIT": [-100],
            "CREDIT_DAY_OVERDUE": [0],
            "AMT_CREDIT_SUM": [0.0],
            "AMT_CREDIT_SUM_DEBT": [0.0],
            "AMT_CREDIT_SUM_OVERDUE": [0.0],
            "CNT_CREDIT_PROLONG": [0],
        }
    ).write_parquet(pq_dir / "bureau.parquet")

    pl.DataFrame(
        {
            "SK_ID_CURR": [1],
            "SK_ID_PREV": [20],
            "DAYS_INSTALMENT": [-10],
            "DAYS_ENTRY_PAYMENT": [-10],
            "AMT_INSTALMENT": [0.0],
            "AMT_PAYMENT": [100.0],
        }
    ).write_parquet(pq_dir / "installments_payments.parquet")

    pl.DataFrame(
        {
            "SK_ID_CURR": [1],
            "SK_ID_PREV": [30],
            "MONTHS_BALANCE": [-1],
            "AMT_BALANCE": [500.0],
            "AMT_CREDIT_LIMIT_ACTUAL": [0.0],
            "AMT_DRAWINGS_CURRENT": [0.0],
            "AMT_DRAWINGS_ATM_CURRENT": [0.0],
            "AMT_PAYMENT_TOTAL_CURRENT": [0.0],
            "SK_DPD": [0],
            "SK_DPD_DEF": [0],
        }
    ).write_parquet(pq_dir / "credit_card_balance.parquet")

    df = build_feature_dataset(pq_dir, split="train", allow_missing_aux=True)
    row = df.to_dicts()[0]
    assert row["CREDIT_TO_INCOME_RATIO"] is None
    assert row["CREDIT_TERM"] is None
    assert row["bureau_debt_to_credit_ratio"] is None
    assert row["inst_payment_ratio_mean"] is None
    assert row["cc_utilization_mean"] is None
    assert row["TOTAL_DEBT_TO_INCOME"] is None

    for col in df.columns:
        if df[col].dtype in (pl.Float32, pl.Float64):
            val = row[col]
            if val is not None:
                assert not math.isinf(val), f"Found infinity in column {col}"
