"""Streamlit underwriter decision simulator, SHAP auditor, and governance workbench."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api.main import enrich_request_features  # noqa: E402
from src.config import BusinessCostMatrixConfig, load_config  # noqa: E402
from src.models.decision_engine import (  # noqa: E402
    CreditDecisionEngine,
    format_display_value,
    format_feature_label,
    simulate_portfolio_pnl,
)
from src.monitoring.drift_report import (  # noqa: E402
    generate_drift_report,
    select_monitoring_columns,
    simulate_drifted_batch,
)
from src.monitoring.fairness_audit import run_fairness_audit  # noqa: E402

st.set_page_config(
    page_title="Credit risk underwriting & policy workbench",
    page_icon=":material/account_balance:",
    layout="wide",
)

PROFILE_OPTIONS = ["Low risk", "Borderline review", "High risk"]
PROFILE_MAP = {
    "Low risk": "Low Risk (Auto-Approve)",
    "Borderline review": "Medium Risk (Manual Review)",
    "High risk": "High Risk (Auto-Reject)",
}


@st.cache_resource(max_entries=2)
def load_engine(model_dir_str: str) -> CreditDecisionEngine | None:
    """Load trained CreditDecisionEngine from disk once per server process."""
    try:
        return CreditDecisionEngine.load_from_dir(Path(model_dir_str))
    except FileNotFoundError:
        return None


@st.cache_data(ttl="1h", max_entries=16)
def load_json_artifact(path_str: str) -> Any | None:
    """Load JSON artifact if present."""
    path = Path(path_str)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(ttl="1h", max_entries=4)
def load_reference_sample(path_str: str) -> pd.DataFrame | None:
    """Load reference Parquet sample into pandas."""
    path = Path(path_str)
    if not path.is_file():
        return None
    return pl.read_parquet(path).to_pandas()


def _pick_sample_applicant(
    ref_df: pd.DataFrame,
    engine: CreditDecisionEngine,
    preset: str,
) -> dict[str, Any]:
    """Select a representative applicant row matching the chosen risk tier."""
    if "calibrated_pd" not in ref_df.columns:
        return ref_df.iloc[0].to_dict()

    if preset == "Low Risk (Auto-Approve)":
        sub = ref_df[ref_df["calibrated_pd"] < engine.approve_max_pd]
    elif preset == "High Risk (Auto-Reject)":
        sub = ref_df[ref_df["calibrated_pd"] >= engine.reject_min_pd]
    else:
        sub = ref_df[
            (ref_df["calibrated_pd"] >= engine.approve_max_pd)
            & (ref_df["calibrated_pd"] < engine.reject_min_pd)
        ]

    if sub.empty:
        sub = ref_df
    return sub.iloc[0].to_dict()


def _init_sidebar_state(cfg: Any, engine: CreditDecisionEngine) -> None:
    """Initialize policy and cost assumption session state once."""
    defaults = {
        "p1_avg_loan": float(cfg.business_cost_matrix.avg_loan_amount),
        "p1_margin_rate": float(cfg.business_cost_matrix.interest_margin_rate),
        "p1_lgd_rate": float(cfg.business_cost_matrix.loss_given_default_rate),
        "p1_review_cost": float(cfg.business_cost_matrix.manual_review_cost),
        "p1_approve_max_pd": float(engine.approve_max_pd),
        "p1_reject_min_pd": max(float(engine.reject_min_pd), float(engine.approve_max_pd)),
        "p1_catch_rate": 0.70,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_cost_preset(
    margin: float,
    lgd: float,
    review_cost: float,
    catch_rate: float,
    approve_max: float | None = None,
    reject_min: float | None = None,
) -> None:
    """Update lending assumption widgets from a named economic scenario."""
    st.session_state.p1_margin_rate = margin
    st.session_state.p1_lgd_rate = lgd
    st.session_state.p1_review_cost = review_cost
    st.session_state.p1_catch_rate = catch_rate
    if approve_max is not None:
        st.session_state.p1_approve_max_pd = approve_max
    if reject_min is not None:
        st.session_state.p1_reject_min_pd = max(reject_min, st.session_state.p1_approve_max_pd)


def _render_portfolio_tab(
    ref_df: pd.DataFrame | None,
    cfg: Any,
    custom_cm: BusinessCostMatrixConfig,
    approve_max_pd: float,
    reject_min_pd: float,
    catch_rate: float,
) -> None:
    """Render Tab 1: Cost-sensitive 3-zone portfolio simulation and routing workload."""
    if ref_df is None or "calibrated_pd" not in ref_df.columns:
        st.warning(
            "`models/reference_sample.parquet` is missing. Run training to generate the reference portfolio.",
            icon=":material/warning:",
        )
        return

    y_true = ref_df[cfg.data.target_col].to_numpy()
    pd_scores = ref_df["calibrated_pd"].to_numpy()

    custom_res = simulate_portfolio_pnl(
        y_true=y_true,
        pd_scores=pd_scores,
        cost_matrix=custom_cm,
        approve_max_pd=approve_max_pd,
        reject_min_pd=reject_min_pd,
        manual_review_default_catch_rate=catch_rate,
    )
    naive_res = simulate_portfolio_pnl(
        y_true=y_true,
        pd_scores=pd_scores,
        cost_matrix=custom_cm,
        approve_max_pd=0.50,
        reject_min_pd=0.50,
        manual_review_default_catch_rate=catch_rate,
    )
    approve_all_res = simulate_portfolio_pnl(
        y_true=y_true,
        pd_scores=pd_scores,
        cost_matrix=custom_cm,
        approve_max_pd=1.01,
        reject_min_pd=1.01,
        manual_review_default_catch_rate=catch_rate,
    )

    lift_naive = float(custom_res["net_profit"]) - float(naive_res["net_profit"])
    lift_per_app = float(custom_res["profit_per_application"]) - float(naive_res["profit_per_application"])

    st.markdown(
        f"Evaluating **{len(ref_df):,}** stratified out-of-fold applications under "
        f"`[{approve_max_pd:.0%}, {reject_min_pd:.0%}]` PD cutoffs. "
        f"Compared against the calibrated `0.50` cutoff, the 3-zone policy adds "
        f"**${lift_naive:,.0f}** (**${lift_per_app:+,.2f}** per application)."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Simulated net profit",
        f"${custom_res['net_profit']:,.0f}",
        delta=f"${lift_naive:+,.0f} vs 0.50 cutoff",
        delta_color="normal" if lift_naive >= 0 else "inverse",
        border=True,
        height="stretch",
    )
    k2.metric(
        "Profit per application",
        f"${custom_res['profit_per_application']:,.2f}",
        delta=f"${lift_per_app:+,.2f} / app vs 0.50",
        delta_color="normal" if lift_per_app >= 0 else "inverse",
        border=True,
        height="stretch",
    )
    k3.metric(
        "Auto-approve rate",
        f"{custom_res['approve_rate']:.1%}",
        delta=f"{custom_res['approved_default_rate']:.2%} approved default rate",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k4.metric(
        "Manual review queue",
        f"{custom_res['manual_review_rate']:.1%}",
        delta=f"${custom_res['total_review_cost']:,.0f} review spend ({custom_res['n_manual_review']:,} apps)",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )

    col_pnl, col_route = st.columns([1.25, 0.95], gap="large")
    with col_pnl:
        with st.container(border=True, height="stretch"):
            st.subheader("Net portfolio profit by policy", anchor=False)
            st.caption("Active 3-zone policy vs. approve-all and naive 0.50 baselines.")
            pnl_df = pd.DataFrame(
                {
                    "policy": ["Approve all", "Naive 0.50 cutoff", "3-zone policy (active)"],
                    "net_profit": [
                        round(float(approve_all_res["net_profit"]), 0),
                        round(float(naive_res["net_profit"]), 0),
                        round(float(custom_res["net_profit"]), 0),
                    ],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                    "grid": {"left": 12, "right": 20, "top": 24, "bottom": 18, "containLabel": True},
                    "dataset": {"source": pnl_df},
                    "xAxis": {"type": "category", "axisLabel": {"fontSize": 12}},
                    "yAxis": {"type": "value", "axisLabel": {"formatter": "compact", "fontSize": 12}},
                    "series": [
                        {
                            "type": "bar",
                            "barMaxWidth": 64,
                            "encode": {"x": "policy", "y": "net_profit"},
                            "colorBy": "data",
                        }
                    ],
                },
                height=310,
                alt=(
                    f"Active 3-zone policy yields ${custom_res['net_profit']:,.0f} net profit "
                    f"compared to ${naive_res['net_profit']:,.0f} at 0.50 cutoff"
                ),
            )

    with col_route:
        with st.container(border=True, height="stretch"):
            st.subheader("Underwriting decision routing", anchor=False)
            st.caption("Share of applications routed to each underwriting tier.")
            route_df = pd.DataFrame(
                {
                    "decision_zone": ["Auto-approve", "Manual review", "Auto-reject"],
                    "share_pct": [
                        round(float(custom_res["approve_rate"]) * 100, 1),
                        round(float(custom_res["manual_review_rate"]) * 100, 1),
                        round(float(custom_res["reject_rate"]) * 100, 1),
                    ],
                    "applications": [
                        int(custom_res["n_approve"]),
                        int(custom_res["n_manual_review"]),
                        int(custom_res["n_reject"]),
                    ],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
                    "grid": {"left": 8, "right": 24, "top": 24, "bottom": 28, "containLabel": True},
                    "dataset": {"source": route_df[["decision_zone", "share_pct"]]},
                    "xAxis": {
                        "type": "value",
                        "name": "Portfolio share (%)",
                        "nameLocation": "middle",
                        "nameGap": 22,
                        "max": 100,
                        "axisLabel": {"fontSize": 12},
                    },
                    "yAxis": {"type": "category", "axisLabel": {"fontSize": 12}},
                    "series": [
                        {
                            "type": "bar",
                            "barMaxWidth": 34,
                            "encode": {"x": "share_pct", "y": "decision_zone"},
                            "colorBy": "data",
                        }
                    ],
                },
                height=310,
                alt=(
                    f"Routing splits {custom_res['approve_rate']:.1%} to auto-approve, "
                    f"{custom_res['manual_review_rate']:.1%} to manual review, and "
                    f"{custom_res['reject_rate']:.1%} to auto-reject"
                ),
            )

    with st.container(border=True):
        st.subheader("Policy P&L and loss breakdown", anchor=False)
        policy_rows = [
            {
                "Policy": name,
                "Auto-approve": f"{res['n_approve']:,} ({res['approve_rate']:.1%})",
                "Manual review": f"{res['n_manual_review']:,} ({res['manual_review_rate']:.1%})",
                "Auto-reject": f"{res['n_reject']:,} ({res['reject_rate']:.1%})",
                "Approved default rate": float(res["approved_default_rate"]) * 100.0,
                "Default loss": float(res["total_default_loss"]),
                "Review cost": float(res["total_review_cost"]),
                "Opportunity cost": float(res["opportunity_cost"]),
                "Net profit": float(res["net_profit"]),
            }
            for name, res in (
                ("Approve all", approve_all_res),
                ("Naive 0.50 cutoff", naive_res),
                ("3-zone policy (active)", custom_res),
            )
        ]
        st.dataframe(
            pd.DataFrame(policy_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Approved default rate": st.column_config.NumberColumn("Approved default", format="%.2f%%"),
                "Default loss": st.column_config.NumberColumn("Default loss", format="$%,.0f"),
                "Review cost": st.column_config.NumberColumn("Review cost", format="$%,.0f"),
                "Opportunity cost": st.column_config.NumberColumn("Opportunity cost", format="$%,.0f"),
                "Net profit": st.column_config.NumberColumn("Net profit", format="$%,.0f"),
            },
            alt="Portfolio default losses, review expenses, and net profit across the three underwriting policies",
        )

    exp_json = st.expander("Technical simulation payload (JSON)", on_change="rerun")
    if exp_json.open:
        with exp_json:
            st.json(custom_res)


@st.fragment
def _render_applicant_tab(
    ref_df: pd.DataFrame | None,
    engine: CreditDecisionEngine,
    cfg: Any,
    custom_cm: BusinessCostMatrixConfig,
    approve_max_pd: float,
    reject_min_pd: float,
) -> None:
    """Render Tab 2: Live single-applicant underwriter scorer and SHAP reason codes."""
    st.markdown(
        "Test real applicant profiles or override credit bureau and repayment signals "
        "to inspect calibrated default risk, expected loan profit, and adverse-action SHAP codes."
    )

    profile_choice = st.segmented_control(
        "Representative applicant profile",
        PROFILE_OPTIONS,
        default="Borderline review",
        key="p1_profile_tier",
    )
    selected_tier = PROFILE_MAP.get(profile_choice or "Borderline review", "Medium Risk (Manual Review)")

    base_row = (
        _pick_sample_applicant(ref_df, engine, selected_tier)
        if ref_df is not None
        else {
            "AMT_INCOME_TOTAL": 150000.0,
            "AMT_CREDIT": 300000.0,
            "AMT_ANNUITY": 22000.0,
            "AMT_GOODS_PRICE": 270000.0,
            "AGE_YEARS": 38.0,
            "EXT_SOURCE_1": 0.50,
            "EXT_SOURCE_2": 0.50,
            "EXT_SOURCE_3": 0.50,
            "inst_late_rate": 0.05,
            "cc_last_6m_utilization_mean": 0.25,
            "bureau_active_debt_sum": 20000.0,
        }
    )

    with st.container(border=True):
        st.markdown("**Applicant financials & credit signals**")
        col_a, col_b, col_c = st.columns(3, gap="medium")
        with col_a:
            income = st.number_input(
                "Annual income ($)",
                min_value=1000.0,
                value=float(base_row.get("AMT_INCOME_TOTAL") or 150000.0),
                step=5000.0,
                key=f"p1_inc_{selected_tier}",
            )
            credit = st.number_input(
                "Requested credit ($)",
                min_value=1000.0,
                value=float(base_row.get("AMT_CREDIT") or 300000.0),
                step=10000.0,
                key=f"p1_crd_{selected_tier}",
            )
            annuity = st.number_input(
                "Loan annuity ($ / yr)",
                min_value=100.0,
                value=float(base_row.get("AMT_ANNUITY") or 22000.0),
                step=1000.0,
                key=f"p1_ann_{selected_tier}",
            )
        with col_b:
            ext1 = st.slider(
                "External bureau score 1",
                0.0,
                1.0,
                float(np.clip(base_row.get("EXT_SOURCE_1") or 0.5, 0.0, 1.0)),
                0.01,
                help="Normalized external credit score (EXT_SOURCE_1).",
                key=f"p1_ext1_{selected_tier}",
            )
            ext2 = st.slider(
                "External bureau score 2",
                0.0,
                1.0,
                float(np.clip(base_row.get("EXT_SOURCE_2") or 0.5, 0.0, 1.0)),
                0.01,
                help="Normalized external credit score (EXT_SOURCE_2).",
                key=f"p1_ext2_{selected_tier}",
            )
            ext3 = st.slider(
                "External bureau score 3",
                0.0,
                1.0,
                float(np.clip(base_row.get("EXT_SOURCE_3") or 0.5, 0.0, 1.0)),
                0.01,
                help="Normalized external credit score (EXT_SOURCE_3).",
                key=f"p1_ext3_{selected_tier}",
            )
        with col_c:
            inst_late = st.slider(
                "Installment late payment rate",
                0.0,
                1.0,
                float(np.clip(base_row.get("inst_late_rate") or 0.0, 0.0, 1.0)),
                0.01,
                help="Share of past installments paid after due date.",
                key=f"p1_late_{selected_tier}",
            )
            cc_util = st.slider(
                "Credit card utilization (6M)",
                0.0,
                1.5,
                float(np.clip(base_row.get("cc_last_6m_utilization_mean") or 0.0, 0.0, 1.5)),
                0.05,
                help="Mean revolving balance-to-limit ratio over the past 6 months.",
                key=f"p1_cc_{selected_tier}",
            )
            bureau_debt = st.number_input(
                "Active external bureau debt ($)",
                min_value=0.0,
                value=float(max(base_row.get("bureau_active_debt_sum") or 0.0, 0.0)),
                step=5000.0,
                key=f"p1_debt_{selected_tier}",
            )

    edited = dict(base_row)
    edited.update(
        {
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": annuity,
            "EXT_SOURCE_1": ext1,
            "EXT_SOURCE_2": ext2,
            "EXT_SOURCE_3": ext3,
            "inst_late_rate": inst_late,
            "cc_last_6m_utilization_mean": cc_util,
            "bureau_active_debt_sum": bureau_debt,
        }
    )
    for derived in (
        "CREDIT_TO_INCOME_RATIO",
        "ANNUITY_TO_INCOME_RATIO",
        "CREDIT_TERM",
        "GOODS_TO_CREDIT_RATIO",
        "EXT_SOURCE_MEAN",
        "EXT_SOURCE_MIN",
        "EXT_SOURCE_MAX",
        "EXT_SOURCE_STD",
        "EXT_SOURCE_1_X_2",
        "EXT_SOURCE_2_X_3",
        "EXT_SOURCE_1_X_3",
    ):
        edited.pop(derived, None)

    enriched = enrich_request_features(edited, cfg.data.anomaly_days_employed)
    scored = engine.score_applications(pd.DataFrame([enriched]), include_shap=True)[0]
    cal_pd = float(scored["calibrated_pd"])
    live_exp_profit = engine.expected_loan_profit(cal_pd, cost_matrix=custom_cm)

    if cal_pd < approve_max_pd:
        decision_label = "Auto-approve"
        badge_color = "green"
        badge_icon = ":material/check_circle:"
    elif cal_pd >= reject_min_pd:
        decision_label = "Auto-reject"
        badge_color = "red"
        badge_icon = ":material/cancel:"
    else:
        decision_label = "Manual review"
        badge_color = "orange"
        badge_icon = ":material/manage_search:"

    d1, d2, d3 = st.columns(3)
    with d1:
        with st.container(border=True, height="stretch"):
            st.caption("Underwriting decision")
            st.badge(decision_label, icon=badge_icon, color=badge_color)
            st.caption(f"Policy cutoffs: < {approve_max_pd:.0%} approve, >= {reject_min_pd:.0%} reject")
    d2.metric(
        "Calibrated default probability",
        f"{cal_pd:.2%}",
        delta=f"Raw model score: {float(scored['raw_pd']):.2%}",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    d3.metric(
        "Expected loan profit",
        f"${live_exp_profit:,.2f}",
        delta="Positive EV" if live_exp_profit >= 0 else "Negative EV",
        delta_color="normal" if live_exp_profit >= 0 else "inverse",
        border=True,
        height="stretch",
    )

    reasons_df = pd.DataFrame(scored["reason_codes"])
    if not reasons_df.empty:
        col_chart, col_tbl = st.columns([1.05, 0.95], gap="large")
        with col_chart:
            with st.container(border=True, height="stretch"):
                st.subheader("Top-5 SHAP risk drivers", anchor=False)
                st.caption("Red bars raise default risk; blue bars reduce default risk (log-odds impact).")
                plot_reasons = reasons_df.iloc[::-1].copy()
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
                        "grid": {"left": 8, "right": 24, "top": 12, "bottom": 34, "containLabel": True},
                        "xAxis": {
                            "type": "value",
                            "name": "SHAP impact (log-odds)",
                            "nameLocation": "middle",
                            "nameGap": 24,
                            "axisLabel": {"fontSize": 12},
                        },
                        "yAxis": {
                            "type": "category",
                            "data": plot_reasons["label"].tolist(),
                            "axisLabel": {"fontSize": 12},
                        },
                        "series": [
                            {
                                "type": "bar",
                                "barMaxWidth": 28,
                                "data": [
                                    {
                                        "value": round(float(v), 4),
                                        "itemStyle": {"color": "#CF222E" if v >= 0 else "#0969DA"},
                                    }
                                    for v in plot_reasons["shap_impact"].tolist()
                                ],
                            }
                        ],
                    },
                    height=300,
                    alt=(
                        f"Top five SHAP drivers for {decision_label.lower()} applicant at "
                        f"{cal_pd:.2%} default probability"
                    ),
                )
        with col_tbl:
            with st.container(border=True, height="stretch"):
                st.subheader("Adverse-action audit trail", anchor=False)
                st.caption("Observed feature values and human-readable reason text.")
                display_reasons = pd.DataFrame(
                    {
                        "Risk factor": reasons_df["label"],
                        "Observed": [format_display_value(v) for v in reasons_df["feature_value"]],
                        "Impact": [f"{v:+.4f}" for v in reasons_df["shap_impact"]],
                        "Direction": [
                            "Increases risk" if v >= 0 else "Lowers risk"
                            for v in reasons_df["shap_impact"]
                        ],
                        "Explanation": reasons_df["reason_text"],
                    }
                )
                st.dataframe(
                    display_reasons,
                    width="stretch",
                    height=300,
                    hide_index=True,
                    alt="Top five applicant risk factors with observed values, SHAP direction, and explanations",
                )


def _render_governance_tab(
    ref_df: pd.DataFrame | None,
    metrics_data: Any | None,
    importance_data: Any | None,
    drift_summary_data: Any | None,
    cfg: Any,
    model_dir: Path,
    approve_max_pd: float,
    reject_min_pd: float,
) -> None:
    """Render Tab 3: Out-of-fold benchmarks, global drivers, ECOA fairness, and drift audit."""
    col_bench, col_imp = st.columns([1.0, 1.05], gap="large")
    with col_bench:
        with st.container(border=True, height="stretch"):
            st.subheader("Five-fold OOF model benchmark", anchor=False)
            st.caption("Isotonic-calibrated validation performance across 307,511 Home Credit applications.")
            if metrics_data:
                comp_rows = []
                for mname, minfo in metrics_data.get("models", {}).items():
                    cal_m = minfo["calibrated_metrics"]
                    th = minfo["threshold_optimization"]
                    comp_rows.append(
                        {
                            "Model": mname.upper(),
                            "ROC-AUC": float(cal_m["roc_auc"]),
                            "PR-AUC": float(cal_m["pr_auc"]),
                            "KS": float(cal_m["ks_statistic"]) * 100.0,
                            "ECE": float(cal_m["ece"]),
                            "Net profit": float(th["best_metrics"]["net_profit"]),
                            "Lift vs 0.50": float(th["profit_lift_vs_naive_050"]),
                        }
                    )
                st.dataframe(
                    pd.DataFrame(comp_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                        "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                        "KS": st.column_config.NumberColumn("KS (%)", format="%.2f%%"),
                        "ECE": st.column_config.NumberColumn(format="%.5f"),
                        "Net profit": st.column_config.NumberColumn(format="$%,.0f"),
                        "Lift vs 0.50": st.column_config.NumberColumn(format="+$%,.0f"),
                    },
                    alt="LightGBM outperforms XGBoost in calibrated PR-AUC, ECE, and expected portfolio profit",
                )
            else:
                st.caption("`models/training_metrics.json` not found.")

    with col_imp:
        with st.container(border=True, height="stretch"):
            st.subheader("Top-15 global portfolio risk drivers", anchor=False)
            st.caption("Ranked by LightGBM split gain; 10 of top 12 are engineered multi-table features.")
            if importance_data:
                imp_df = pd.DataFrame(importance_data).head(15).copy()
                imp_df["business_label"] = [format_feature_label(f) for f in imp_df["feature"]]
                imp_df["gain_k"] = (imp_df["gain"] / 1000.0).round(1)
                imp_plot = imp_df.iloc[::-1][["business_label", "gain_k"]]
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "%.1fk"},
                        "grid": {"left": 8, "right": 24, "top": 12, "bottom": 34, "containLabel": True},
                        "dataset": {"source": imp_plot},
                        "xAxis": {
                            "type": "value",
                            "name": "Total split gain (thousands)",
                            "nameLocation": "middle",
                            "nameGap": 24,
                            "axisLabel": {"fontSize": 12},
                        },
                        "yAxis": {"type": "category", "axisLabel": {"fontSize": 11}},
                        "series": [
                            {
                                "type": "bar",
                                "barMaxWidth": 20,
                                "encode": {"x": "gain_k", "y": "business_label"},
                            }
                        ],
                    },
                    height=390,
                    alt="External credit scores and multi-table behavioral ratios dominate LightGBM split gain",
                )

    if ref_df is not None and "calibrated_pd" in ref_df.columns:
        with st.container(border=True):
            st.subheader("Fairness & regulatory compliance audit (ECOA 80% rule)", anchor=False)
            st.caption(
                f"Evaluated dynamically across {len(ref_df):,} reference applications at "
                f"`[{approve_max_pd:.0%}, {reject_min_pd:.0%}]` cutoffs."
            )
            fairness = run_fairness_audit(
                df=ref_df,
                approve_max_pd=approve_max_pd,
                reject_min_pd=reject_min_pd,
                target_col=cfg.data.target_col,
            )
            attrs = fairness.get("attributes", {})
            if attrs:
                attr_cols = st.columns(len(attrs), gap="large")
                for idx, (attr_name, attr_res) in enumerate(attrs.items()):
                    with attr_cols[idx]:
                        passes = bool(attr_res["passes_80pct_rule"])
                        with st.container(horizontal=True, vertical_alignment="center"):
                            st.markdown(f"**{format_feature_label(attr_name)}**")
                            st.badge(
                                f"DI {attr_res['disparate_impact_ratio']:.4f} ({'PASS' if passes else 'FLAGGED'})",
                                icon=":material/verified:" if passes else ":material/flag:",
                                color="green" if passes else "orange",
                            )
                        grp_rows = [
                            {
                                "Subgroup": g["group"],
                                "Applicants": int(g["n_applicants"]),
                                "Approve rate": float(g["approve_rate"]) * 100.0,
                                "Manual review": float(g["manual_review_rate"]) * 100.0,
                                "Mean pred PD": float(g["mean_predicted_pd"]) * 100.0,
                                "Observed default": (
                                    float(g["observed_default_rate"]) * 100.0
                                    if g["observed_default_rate"] is not None
                                    else None
                                ),
                                "ROC-AUC": float(g["roc_auc"]) if g["roc_auc"] is not None else None,
                            }
                            for g in attr_res["groups"]
                        ]
                        st.dataframe(
                            pd.DataFrame(grp_rows),
                            width="stretch",
                            hide_index=True,
                            column_config={
                                "Applicants": st.column_config.NumberColumn(format="%d"),
                                "Approve rate": st.column_config.ProgressColumn(
                                    "Approve rate", min_value=0, max_value=100, format="%.1f%%"
                                ),
                                "Manual review": st.column_config.NumberColumn(format="%.1f%%"),
                                "Mean pred PD": st.column_config.NumberColumn(format="%.2f%%"),
                                "Observed default": st.column_config.NumberColumn(format="%.2f%%"),
                                "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                            },
                            alt=f"Approval rate, observed default rate, and AUC by {format_feature_label(attr_name)} subgroup",
                        )

    with st.container(border=True):
        drift_dir = ROOT_DIR / cfg.paths.drift_report_dir
        drift_html_path = drift_dir / "data_drift_report.html"
        drift_json_path = drift_dir / "drift_summary.json"

        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Evidently AI data drift audit", anchor=False)
            rerun_clicked = (
                st.button(
                    "Re-run simulated stress audit",
                    icon=":material/monitoring:",
                    type="primary",
                )
                if ref_df is not None
                else False
            )

        active_summary = drift_summary_data
        if rerun_clicked and ref_df is not None:
            drifted_df = simulate_drifted_batch(ref_df, random_state=cfg.project.random_state)
            monitored = select_monitoring_columns(
                ref_df,
                max_features=20,
                importance_path=model_dir / "feature_importance.json",
            )
            active_summary = generate_drift_report(
                reference_df=ref_df,
                current_df=drifted_df,
                output_html=drift_html_path,
                output_json=drift_json_path,
                monitored_columns=monitored,
            )
            load_json_artifact.clear()

        if active_summary:
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Monitored columns", active_summary["n_monitored_columns"], border=True, height="stretch")
            d2.metric("Drifted columns", active_summary["drifted_columns_count"], border=True, height="stretch")
            d3.metric("Drift share", f"{active_summary['drift_share']:.1%}", border=True, height="stretch")
            d4.metric(
                "Dataset drift alert",
                "TRIGGERED" if active_summary["dataset_drift_detected"] else "MONITORING",
                border=True,
                height="stretch",
            )
            if active_summary.get("drifted_columns"):
                shifted_labels = ", ".join(
                    f"{format_feature_label(col)} (`{col}`)"
                    for col in active_summary["drifted_columns"]
                )
                st.caption(f"Shifted features under stress simulation: {shifted_labels}")

        if drift_html_path.is_file():
            html_bytes = drift_html_path.read_bytes()
            with st.container(horizontal=True, vertical_alignment="center"):
                st.download_button(
                    "Download Evidently HTML report",
                    data=html_bytes,
                    file_name="data_drift_report.html",
                    mime="text/html",
                    icon=":material/download:",
                )
                show_inline = st.checkbox("Preview interactive Evidently report inline", key="p1_preview_drift")
            if show_inline:
                st.iframe(
                    html_bytes.decode("utf-8"),
                    height=650,
                    alt="Interactive Evidently AI feature drift report across Top-20 risk drivers",
                )


def main() -> None:
    """Render the Streamlit Credit Risk Decision Engine workbench."""
    cfg = load_config(ROOT_DIR / "configs/config.yaml")
    model_dir = ROOT_DIR / cfg.paths.model_dir
    drift_dir = ROOT_DIR / cfg.paths.drift_report_dir

    head_left, head_right = st.columns([4.2, 1.0], vertical_alignment="center")
    with head_left:
        st.title("Credit risk underwriting & policy workbench", anchor=False)
        st.caption(
            "Expected-profit 3-zone policy optimization, applicant SHAP adverse-action codes, "
            "and ECOA fairness monitoring on 307,511 Home Credit applications."
        )
    with head_right:
        with st.popover("Methodology & guide", icon=":material/menu_book:", width="stretch"):
            st.markdown("**Workbench views**")
            st.markdown(
                "- **Portfolio P&L simulator:** Optimize approval cutoffs against margin, LGD, and analyst cost.\n"
                "- **Applicant scorer & SHAP:** Score individual applicants and inspect Top-5 risk drivers.\n"
                "- **Model governance & drift:** Audit 5-fold benchmarks, ECOA 80% parity, and feature drift."
            )
            st.caption(
                "Zero-profit break-even PD = Margin / (Margin + LGD). Under base assumptions "
                "(15% margin, 85% LGD), break-even risk is 15.00%."
            )

    engine = load_engine(str(model_dir))
    ref_df = load_reference_sample(str(model_dir / "reference_sample.parquet"))
    metrics_data = load_json_artifact(str(model_dir / "training_metrics.json"))
    importance_data = load_json_artifact(str(model_dir / "feature_importance.json"))
    drift_summary_data = load_json_artifact(str(drift_dir / "drift_summary.json"))

    if engine is None:
        st.error(
            f"Model artifacts not found in `{model_dir}`. "
            "Run `uv run python -m src.models.train` to generate the model bundle.",
            icon=":material/error:",
        )
        return

    _init_sidebar_state(cfg, engine)

    with st.sidebar:
        st.header("Policy & cost assumptions", anchor=False)
        st.caption("Quick economic stress presets:")
        st.button(
            "Base case (15% / 85%)",
            width="stretch",
            on_click=_apply_cost_preset,
            args=(0.15, 0.85, 25.0, 0.70, float(engine.approve_max_pd), float(engine.reject_min_pd)),
        )
        st.button(
            "Conservative (13% / 90%)",
            width="stretch",
            on_click=_apply_cost_preset,
            args=(0.13, 0.90, 30.0, 0.60),
        )
        st.button(
            "Severe stress (12% / 95%)",
            width="stretch",
            on_click=_apply_cost_preset,
            args=(0.12, 0.95, 35.0, 0.55),
        )

        avg_loan = st.number_input(
            "Average loan amount ($)",
            min_value=1000.0,
            max_value=100000.0,
            step=1000.0,
            key="p1_avg_loan",
        )
        margin_rate = st.slider(
            "Interest margin rate (repaid loan)",
            min_value=0.05,
            max_value=0.35,
            step=0.01,
            key="p1_margin_rate",
        )
        lgd_rate = st.slider(
            "Loss given default (LGD)",
            min_value=0.20,
            max_value=1.00,
            step=0.05,
            key="p1_lgd_rate",
        )
        review_cost = st.number_input(
            "Manual review cost ($ / app)",
            min_value=0.0,
            max_value=200.0,
            step=5.0,
            key="p1_review_cost",
        )

        break_even_pd = margin_rate / (margin_rate + lgd_rate)
        st.caption(f"Zero-profit break-even PD: **{break_even_pd:.2%}**")

        approve_max_pd = st.slider(
            "Auto-approve max PD",
            min_value=0.01,
            max_value=0.40,
            step=0.01,
            key="p1_approve_max_pd",
        )
        if st.session_state.p1_reject_min_pd < approve_max_pd:
            st.session_state.p1_reject_min_pd = approve_max_pd
        reject_min_pd = st.slider(
            "Auto-reject min PD",
            min_value=approve_max_pd,
            max_value=0.60,
            step=0.01,
            key="p1_reject_min_pd",
        )
        catch_rate = st.slider(
            "Underwriter default catch rate",
            min_value=0.10,
            max_value=0.95,
            step=0.05,
            key="p1_catch_rate",
        )

    custom_cm = BusinessCostMatrixConfig(
        avg_loan_amount=avg_loan,
        interest_margin_rate=margin_rate,
        loss_given_default_rate=lgd_rate,
        manual_review_cost=review_cost,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Portfolio P&L simulator",
            "Applicant scorer & SHAP",
            "Model governance & drift",
        ],
        key="p1_tabs",
        on_change="rerun",
    )

    if tab1.open:
        with tab1:
            _render_portfolio_tab(
                ref_df, cfg, custom_cm, approve_max_pd, reject_min_pd, catch_rate
            )
    if tab2.open:
        with tab2:
            _render_applicant_tab(
                ref_df, engine, cfg, custom_cm, approve_max_pd, reject_min_pd
            )
    if tab3.open:
        with tab3:
            _render_governance_tab(
                ref_df,
                metrics_data,
                importance_data,
                drift_summary_data,
                cfg,
                model_dir,
                approve_max_pd,
                reject_min_pd,
            )


if __name__ == "__main__":
    main()
