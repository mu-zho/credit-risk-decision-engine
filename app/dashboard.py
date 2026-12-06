"""Streamlit underwriter decision simulator, SHAP auditor, and drift monitor."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import streamlit as st
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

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
    page_title="Credit Risk Decision Engine",
    page_icon=":material/account_balance:",
    layout="wide",
)


@st.cache_resource
def load_engine(model_dir_str: str) -> CreditDecisionEngine | None:
    """Load trained CreditDecisionEngine from disk once per Streamlit server process."""
    try:
        return CreditDecisionEngine.load_from_dir(Path(model_dir_str))
    except FileNotFoundError:
        return None


@st.cache_data
def load_json_artifact(path_str: str) -> Any | None:
    """Load JSON artifact if present."""
    path = Path(path_str)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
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


def main() -> None:
    """Render the Streamlit Credit Risk Decision Engine dashboard."""
    cfg = load_config(ROOT_DIR / "configs/config.yaml")
    model_dir = ROOT_DIR / cfg.paths.model_dir

    st.title("Credit Risk Scoring & Cost-Sensitive Decision Engine")
    st.caption(
        "Calibrated Probability of Default (PD) + Expected-Loss Threshold Policy + "
        "SHAP Audit Trail + Evidently AI Drift Monitoring"
    )

    engine = load_engine(str(model_dir))
    ref_df = load_reference_sample(str(model_dir / "reference_sample.parquet"))
    metrics_data = load_json_artifact(str(model_dir / "training_metrics.json"))
    importance_data = load_json_artifact(str(model_dir / "feature_importance.json"))

    if engine is None:
        st.error(
            f"Model artifacts not found in `{model_dir}`. "
            "Run `uv run python -m src.models.train` or extract Colab artifacts into `models/`."
        )
        return

    with st.sidebar:
        st.header("Policy & Cost Assumptions")
        avg_loan = st.number_input(
            "Average Loan Amount ($)",
            min_value=1000.0,
            max_value=100000.0,
            value=float(cfg.business_cost_matrix.avg_loan_amount),
            step=1000.0,
        )
        margin_rate = st.slider(
            "Interest Margin Rate (Good Loan)",
            min_value=0.05,
            max_value=0.35,
            value=float(cfg.business_cost_matrix.interest_margin_rate),
            step=0.01,
        )
        lgd_rate = st.slider(
            "Loss Given Default Rate (LGD)",
            min_value=0.20,
            max_value=1.00,
            value=float(cfg.business_cost_matrix.loss_given_default_rate),
            step=0.05,
        )
        review_cost = st.number_input(
            "Manual Review Cost ($ / App)",
            min_value=0.0,
            max_value=200.0,
            value=float(cfg.business_cost_matrix.manual_review_cost),
            step=5.0,
        )
        st.divider()
        approve_max_pd = st.slider(
            "Auto-Approve Max PD",
            min_value=0.01,
            max_value=0.40,
            value=float(engine.approve_max_pd),
            step=0.01,
        )
        reject_min_pd = st.slider(
            "Auto-Reject Min PD",
            min_value=approve_max_pd,
            max_value=0.60,
            value=max(float(engine.reject_min_pd), approve_max_pd),
            step=0.01,
        )
        catch_rate = st.slider(
            "Underwriter Default Catch Rate",
            min_value=0.10,
            max_value=0.95,
            value=0.70,
            step=0.05,
        )

    custom_cm = BusinessCostMatrixConfig(
        avg_loan_amount=avg_loan,
        interest_margin_rate=margin_rate,
        loss_given_default_rate=lgd_rate,
        manual_review_cost=review_cost,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Portfolio P&L Simulator",
            "Live Applicant Scorer & SHAP",
            "Model Metrics & Data Drift",
        ]
    )

    with tab1:
        st.subheader("Cost-Sensitive 3-Zone Policy Simulation")
        if ref_df is None or "calibrated_pd" not in ref_df.columns:
            st.warning("`models/reference_sample.parquet` is required for portfolio simulation.")
        else:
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
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric(
                "Simulated Net Profit",
                f"${custom_res['net_profit']:,.0f}",
                delta=f"${lift_naive:+,.0f} vs Naive 0.50",
            )
            c2.metric("Profit / Application", f"${custom_res['profit_per_application']:,.2f}")
            c3.metric("Auto-Approve Share", f"{custom_res['approve_rate']:.1%}")
            c4.metric("Manual Review Share", f"{custom_res['manual_review_rate']:.1%}")
            c5.metric("Approved Default Rate", f"{custom_res['approved_default_rate']:.2%}")

            fig, ax = plt.subplots(figsize=(8, 4.2))
            labels = ["Approve All", "Naive 0.50 Cutoff", "3-Zone Policy (Active)"]
            vals = [
                float(approve_all_res["net_profit"]),
                float(naive_res["net_profit"]),
                float(custom_res["net_profit"]),
            ]
            bars = ax.bar(labels, vals, color=["#95a5a6", "#f39c12", "#27ae60"])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x / 1e6:.1f}M"))
            y_min = min(0.0, min(vals) * 1.15)
            y_max = max(max(vals) * 1.18, 1.0)
            ax.set_ylim(y_min, y_max)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.set_axisbelow(True)
            ax.set_ylabel("Simulated Net Profit")
            ax.set_title(f"Portfolio P&L Across {len(ref_df):,} Reference Applications")
            for bar, val in zip(bars, vals, strict=True):
                offset = (y_max - y_min) * 0.02
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + (offset if val >= 0 else -offset),
                    f"${val:,.0f}",
                    ha="center",
                    va="bottom" if val >= 0 else "top",
                    fontweight="bold",
                )
            st.pyplot(
                fig,
                alt=(
                    f"Bar chart comparing net profit across Approve All, Naive 0.50, and "
                    f"3-zone policy (${custom_res['net_profit']:,.0f})"
                ),
            )
            plt.close(fig)

            policy_rows = [
                {
                    "Policy": name,
                    "Auto-Approve": f"{res['n_approve']:,} ({res['approve_rate']:.1%})",
                    "Manual Review": f"{res['n_manual_review']:,} ({res['manual_review_rate']:.1%})",
                    "Auto-Reject": f"{res['n_reject']:,} ({res['reject_rate']:.1%})",
                    "Default Loss": f"${res['total_default_loss']:,.0f}",
                    "Review Cost": f"${res['total_review_cost']:,.0f}",
                    "Opportunity Cost": f"${res['opportunity_cost']:,.0f}",
                    "Net Profit": f"${res['net_profit']:,.0f}",
                }
                for name, res in (
                    ("Approve All", approve_all_res),
                    ("Naive 0.50 Cutoff", naive_res),
                    ("3-Zone Policy (Active)", custom_res),
                )
            ]
            st.dataframe(
                pd.DataFrame(policy_rows),
                width="stretch",
                hide_index=True,
                alt="Portfolio P&L breakdown across Approve All, Naive 0.50, and active 3-zone policy",
            )

            with st.expander("View Technical Simulation Payload (JSON)"):
                st.json(custom_res)

    with tab2:
        st.subheader("Single Applicant Underwriting & SHAP Audit Trail")
        preset = st.selectbox(
            "Load Representative Applicant Profile",
            ["Low Risk (Auto-Approve)", "Medium Risk (Manual Review)", "High Risk (Auto-Reject)"],
        )
        base_row = (
            _pick_sample_applicant(ref_df, engine, preset)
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

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            income = st.number_input(
                "Annual Income",
                min_value=1000.0,
                value=float(base_row.get("AMT_INCOME_TOTAL") or 150000.0),
                step=5000.0,
            )
            credit = st.number_input(
                "Requested Credit",
                min_value=1000.0,
                value=float(base_row.get("AMT_CREDIT") or 300000.0),
                step=10000.0,
            )
            annuity = st.number_input(
                "Loan Annuity",
                min_value=100.0,
                value=float(base_row.get("AMT_ANNUITY") or 22000.0),
                step=1000.0,
            )
        with col_b:
            ext1 = st.slider(
                "EXT_SOURCE_1",
                0.0,
                1.0,
                float(np.clip(base_row.get("EXT_SOURCE_1") or 0.5, 0.0, 1.0)),
                0.01,
            )
            ext2 = st.slider(
                "EXT_SOURCE_2",
                0.0,
                1.0,
                float(np.clip(base_row.get("EXT_SOURCE_2") or 0.5, 0.0, 1.0)),
                0.01,
            )
            ext3 = st.slider(
                "EXT_SOURCE_3",
                0.0,
                1.0,
                float(np.clip(base_row.get("EXT_SOURCE_3") or 0.5, 0.0, 1.0)),
                0.01,
            )
        with col_c:
            inst_late = st.slider(
                "Installment Late Rate",
                0.0,
                1.0,
                float(np.clip(base_row.get("inst_late_rate") or 0.0, 0.0, 1.0)),
                0.01,
            )
            cc_util = st.slider(
                "Credit Card Utilization (6M)",
                0.0,
                1.5,
                float(np.clip(base_row.get("cc_last_6m_utilization_mean") or 0.0, 0.0, 1.5)),
                0.05,
            )
            bureau_debt = st.number_input(
                "Active Bureau Debt",
                min_value=0.0,
                value=float(max(base_row.get("bureau_active_debt_sum") or 0.0, 0.0)),
                step=5000.0,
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
            active_decision = "AUTO_APPROVE"
        elif cal_pd >= reject_min_pd:
            active_decision = "AUTO_REJECT"
        else:
            active_decision = "MANUAL_REVIEW"

        m1, m2, m3 = st.columns(3)
        m1.metric("Decision", active_decision)
        m2.metric("Calibrated Default Probability", f"{cal_pd:.2%}")
        m3.metric("Expected Loan Profit", f"${live_exp_profit:,.2f}")

        reasons_df = pd.DataFrame(scored["reason_codes"])
        if not reasons_df.empty:
            fig_shap, ax_shap = plt.subplots(figsize=(8, 3.6))
            colors = [
                "#d9534f" if val >= 0 else "#2b7bba"
                for val in reasons_df["shap_impact"].iloc[::-1]
            ]
            ax_shap.barh(
                reasons_df["label"].iloc[::-1],
                reasons_df["shap_impact"].iloc[::-1],
                color=colors,
            )
            ax_shap.axvline(0.0, color="black", linewidth=0.9)
            ax_shap.grid(axis="x", linestyle="--", alpha=0.35)
            ax_shap.set_axisbelow(True)
            ax_shap.set_xlabel("SHAP Impact (Log-Odds)")
            ax_shap.set_title("Top Risk Drivers for This Applicant")
            ax_shap.legend(
                handles=[
                    Patch(facecolor="#d9534f", label="Increases Default Risk"),
                    Patch(facecolor="#2b7bba", label="Reduces Default Risk"),
                ],
                loc="lower right",
            )
            st.pyplot(
                fig_shap,
                alt=f"Horizontal bar chart of top SHAP default-risk drivers for {active_decision} applicant",
            )
            plt.close(fig_shap)

            display_reasons = pd.DataFrame(
                {
                    "Risk Factor": reasons_df["label"],
                    "Applicant Value": [
                        format_display_value(v) for v in reasons_df["feature_value"]
                    ],
                    "SHAP Impact": [f"{v:+.4f}" for v in reasons_df["shap_impact"]],
                    "Audit Explanation": reasons_df["reason_text"],
                }
            )
            st.dataframe(
                display_reasons,
                width="stretch",
                hide_index=True,
                alt="Top applicant risk factors, observed values, SHAP impacts, and explanations",
            )

    with tab3:
        st.subheader("Champion Model Benchmarks & Evidently AI Drift Check")
        if metrics_data:
            comp_rows = []
            for mname, minfo in metrics_data.get("models", {}).items():
                cal_m = minfo["calibrated_metrics"]
                th = minfo["threshold_optimization"]
                comp_rows.append(
                    {
                        "Model": mname.upper(),
                        "ROC-AUC": f"{cal_m['roc_auc']:.4f}",
                        "PR-AUC": f"{cal_m['pr_auc']:.4f}",
                        "KS Stat": f"{cal_m['ks_statistic']:.2%}",
                        "Brier (Calibrated)": f"{cal_m['brier_score']:.4f}",
                        "ECE (Calibrated)": f"{cal_m['ece']:.5f}",
                        "Net Profit": f"${th['best_metrics']['net_profit']:,.0f}",
                        "Lift vs Naive 0.50": f"+${th['profit_lift_vs_naive_050']:,.0f}",
                    }
                )
            st.dataframe(
                pd.DataFrame(comp_rows),
                width="stretch",
                hide_index=True,
                alt="Out-of-fold validation comparison of LightGBM and XGBoost calibration and net profit",
            )

        if importance_data:
            imp_df = pd.DataFrame(importance_data).head(15).copy()
            imp_df["business_label"] = [format_feature_label(f) for f in imp_df["feature"]]
            fig_imp, ax_imp = plt.subplots(figsize=(8.5, 4.8))
            ax_imp.barh(
                imp_df["business_label"].iloc[::-1],
                imp_df["gain"].iloc[::-1],
                color="#2b7bba",
            )
            ax_imp.grid(axis="x", linestyle="--", alpha=0.35)
            ax_imp.set_axisbelow(True)
            ax_imp.set_title("Top 15 Portfolio Risk Drivers by Split Gain")
            ax_imp.set_xlabel("Total Split Gain")
            st.pyplot(
                fig_imp,
                alt="Horizontal bar chart of top 15 portfolio risk drivers ranked by LightGBM split gain",
            )
            plt.close(fig_imp)

        if ref_df is not None and "calibrated_pd" in ref_df.columns:
            st.divider()
            st.subheader("Fairness & Regulatory Compliance Audit (ECOA 80% Rule)")
            fairness = run_fairness_audit(
                df=ref_df,
                approve_max_pd=approve_max_pd,
                reject_min_pd=reject_min_pd,
                target_col=cfg.data.target_col,
            )
            attrs = fairness.get("attributes", {})
            if attrs:
                f_cols = st.columns(len(attrs))
                for idx, (attr_name, attr_res) in enumerate(attrs.items()):
                    status = "PASS (>= 0.80)" if attr_res["passes_80pct_rule"] else "REVIEW (< 0.80)"
                    f_cols[idx].metric(
                        f"{format_feature_label(attr_name)} Disparate Impact",
                        f"{attr_res['disparate_impact_ratio']:.2f}",
                        delta=status,
                    )

                for attr_name, attr_res in attrs.items():
                    st.markdown(f"**Subgroup Breakdown: {format_feature_label(attr_name)}**")
                    grp_rows = [
                        {
                            "Subgroup": g["group"],
                            "Applicants": f"{g['n_applicants']:,}",
                            "Approve Rate": f"{g['approve_rate']:.1%}",
                            "Manual Review": f"{g['manual_review_rate']:.1%}",
                            "Reject Rate": f"{g['reject_rate']:.1%}",
                            "Mean Pred PD": f"{g['mean_predicted_pd']:.2%}",
                            "Observed Default": (
                                f"{g['observed_default_rate']:.2%}"
                                if g["observed_default_rate"] is not None
                                else "N/A"
                            ),
                            "ROC-AUC": f"{g['roc_auc']:.4f}" if g["roc_auc"] is not None else "N/A",
                        }
                        for g in attr_res["groups"]
                    ]
                    st.dataframe(
                        pd.DataFrame(grp_rows),
                        width="stretch",
                        hide_index=True,
                        alt=f"ECOA subgroup fairness and calibration metrics for {format_feature_label(attr_name)}",
                    )

        st.divider()
        st.subheader("Evidently AI Data Drift Audit")
        drift_dir = ROOT_DIR / cfg.paths.drift_report_dir
        drift_html_path = drift_dir / "data_drift_report.html"

        if ref_df is not None and st.button("Run Simulated Stress Drift Audit (Evidently AI)"):
            drifted_df = simulate_drifted_batch(ref_df, random_state=cfg.project.random_state)
            monitored = select_monitoring_columns(
                ref_df,
                max_features=20,
                importance_path=model_dir / "feature_importance.json",
            )
            summary = generate_drift_report(
                reference_df=ref_df,
                current_df=drifted_df,
                output_html=drift_html_path,
                output_json=drift_dir / "drift_summary.json",
                monitored_columns=monitored,
            )
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Monitored Columns", summary["n_monitored_columns"])
            d2.metric("Drifted Columns", summary["drifted_columns_count"])
            d3.metric("Drift Share", f"{summary['drift_share']:.1%}")
            d4.metric(
                "Dataset Drift Alert",
                "TRIGGERED" if summary["dataset_drift_detected"] else "MONITORING",
            )
            if summary.get("drifted_columns"):
                st.markdown("**Columns with Statistically Significant Shift:**")
                for col in summary["drifted_columns"]:
                    st.markdown(f"- {format_feature_label(col)} (`{col}`)")

            with st.expander("View Technical Drift Payload (JSON)"):
                st.json(summary)

        if drift_html_path.is_file():
            html_bytes = drift_html_path.read_bytes()
            st.download_button(
                label="Download Evidently HTML Drift Report",
                data=html_bytes,
                file_name="data_drift_report.html",
                mime="text/html",
            )
            if st.checkbox("Preview Evidently HTML Report Inline"):
                st.iframe(
                    html_bytes.decode("utf-8"),
                    height=650,
                    alt="Evidently AI interactive feature drift report",
                )


if __name__ == "__main__":
    main()
