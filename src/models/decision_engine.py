"""Cost-sensitive credit decision engine, probability calibration, and SHAP reason codes."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.config import BusinessCostMatrixConfig

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "EXT_SOURCE_1": "External Credit Bureau Score 1",
    "EXT_SOURCE_2": "External Credit Bureau Score 2",
    "EXT_SOURCE_3": "External Credit Bureau Score 3",
    "EXT_SOURCE_MEAN": "Average External Credit Score",
    "EXT_SOURCE_MIN": "Minimum External Credit Score",
    "EXT_SOURCE_MAX": "Maximum External Credit Score",
    "EXT_SOURCE_STD": "External Credit Score Dispersion",
    "EXT_SOURCE_1_X_2": "External Score 1 x 2 Interaction",
    "EXT_SOURCE_2_X_3": "External Score 2 x 3 Interaction",
    "EXT_SOURCE_1_X_3": "External Score 1 x 3 Interaction",
    "CREDIT_TERM": "Monthly Annuity-to-Credit Term Ratio",
    "CREDIT_TO_INCOME_RATIO": "Requested Credit-to-Income Ratio",
    "ANNUITY_TO_INCOME_RATIO": "Debt-to-Income (Annuity/Income) Ratio",
    "GOODS_TO_CREDIT_RATIO": "Collateral Goods-to-Credit LTV Proxy",
    "AGE_YEARS": "Applicant Age (Years)",
    "EMPLOYED_YEARS": "Employment Tenure (Years)",
    "DAYS_EMPLOYED_ANOM": "Anomalous/Retired Employment Flag",
    "DAYS_BIRTH": "Applicant Age (Days)",
    "DAYS_EMPLOYED": "Employment Duration (Days)",
    "AMT_CREDIT": "Requested Loan Amount",
    "AMT_ANNUITY": "Monthly Loan Annuity",
    "AMT_INCOME_TOTAL": "Declared Annual Income",
    "AMT_GOODS_PRICE": "Financed Goods Price",
    "TOTAL_DEBT_TO_INCOME": "Combined Active Debt-to-Income Ratio",
    "BUREAU_TO_APP_CREDIT_RATIO": "External Bureau Credit vs Requested Loan",
    "bureau_debt_to_credit_ratio": "External Bureau Debt Utilization Ratio",
    "bureau_active_debt_sum": "Total Active External Bureau Debt",
    "bureau_active_count": "Active External Credit Accounts",
    "bureau_loan_count": "Total Historical External Credit Accounts",
    "bureau_bb_dpd_last_12m_sum": "External Bureau Past-Due Months (Last 12M)",
    "prev_refusal_rate": "Prior Application Refusal Rate",
    "prev_approval_rate": "Prior Application Approval Rate",
    "prev_last_approved_days": "Days Since Last Approved Application",
    "inst_late_rate": "Installment Late Payment Rate",
    "inst_dpd_max": "Max Installment Days Past Due",
    "inst_last_180d_late_rate": "Recent Installment Late Rate (Last 180D)",
    "inst_late_rate_trend_180d": "Installment Delinquency Trend (180D vs History)",
    "inst_underpaid_rate": "Installment Underpayment Rate",
    "pos_dpd_max": "Max POS Cash Loan Days Past Due",
    "cc_utilization_mean": "Average Credit Card Limit Utilization",
    "cc_last_6m_utilization_mean": "Recent Credit Card Utilization (Last 6M)",
    "NAME_EDUCATION_TYPE": "Education Level",
    "CODE_GENDER": "Applicant Gender",
    "FLAG_OWN_CAR": "Car Ownership",
    "FLAG_OWN_REALTY": "Real Estate Ownership",
    "FLAG_DOCUMENT_3": "Submitted Primary Loan Document",
    "ORGANIZATION_TYPE": "Employer Industry / Organization",
    "DAYS_ID_PUBLISH": "Days Since ID Document Updated",
    "DAYS_REGISTRATION": "Days Since Registration Changed",
    "DAYS_LAST_PHONE_CHANGE": "Days Since Last Phone Change",
    "OWN_CAR_AGE": "Owned Car Age (Years)",
    "CNT_CHILDREN": "Number of Children",
    "CNT_FAM_MEMBERS": "Household Family Size",
    "INCOME_PER_FAMILY_MEMBER": "Annual Income per Family Member",
    "CHILDREN_RATIO": "Dependents-to-Family Ratio",
    "DOCUMENT_COUNT": "Total Verification Documents Submitted",
    "pos_cnt_instalment_future_mean": "Avg. Remaining POS Loan Installments",
    "pos_last_12m_dpd_count": "POS Past-Due Months (Last 12M)",
    "pos_prev_nunique": "Distinct Historical POS Loans",
    "pos_active_count": "Active POS Loan Monthly Records",
    "pos_dpd_def_max": "Max POS Past-Due Days (With Tolerance)",
    "prev_amt_annuity_mean": "Prior Loans Avg. Monthly Annuity",
    "prev_app_count": "Total Prior Loan Applications",
    "prev_amt_credit_mean": "Prior Loans Avg. Credit Amount",
    "inst_last_180d_dpd_max": "Max Installment Delay (Last 180D)",
    "inst_dpd_mean": "Avg. Installment Days Past Due",
    "inst_payment_ratio_mean": "Avg. Installment Payment-to-Due Ratio",
    "bureau_days_credit_max": "Days Since Most Recent Bureau Credit",
    "bureau_active_debt_to_credit_ratio": "Active External Bureau Debt-to-Credit Ratio",
}


def format_feature_label(name: str) -> str:
    """Return human-readable business label for a raw or engineered feature name."""
    if name in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[name]
    return name.replace("_", " ").title()


def format_display_value(val: float | str | None) -> str:
    """Format a scalar feature value cleanly for audit explanations and UI tables."""
    if val is None:
        return "missing"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if abs(val) >= 100.0:
            return f"{val:,.1f}"
        if abs(val) >= 1.0:
            return f"{val:.2f}"
        return f"{val:.3f}"
    return str(val)


class ProbabilityCalibrator:
    """Post-hoc probability calibrator fitted on out-of-fold predictions."""

    def __init__(self, method: Literal["isotonic", "sigmoid"] = "isotonic") -> None:
        if method not in ("isotonic", "sigmoid"):
            raise ValueError(f"Unsupported calibration method '{method}'. Use 'isotonic' or 'sigmoid'.")
        self.method = method
        self._isotonic: IsotonicRegression | None = None
        self._sigmoid: LogisticRegression | None = None

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        """Fit calibration mapping from raw model probabilities to binary default targets."""
        probs = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        targets = np.asarray(y_true, dtype=np.int64)

        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(probs, targets)
            self._isotonic = iso
            self._sigmoid = None
        else:
            logits = np.log(probs / (1.0 - probs)).reshape(-1, 1)
            lr = LogisticRegression(C=1e6, solver="lbfgs")
            lr.fit(logits, targets)
            self._sigmoid = lr
            self._isotonic = None

        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        """Transform raw probabilities into calibrated ``[0, 1]`` default probabilities."""
        probs = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            if self._isotonic is None:
                raise RuntimeError("ProbabilityCalibrator must be fitted before calling predict().")
            calibrated = self._isotonic.predict(probs)
        else:
            if self._sigmoid is None:
                raise RuntimeError("ProbabilityCalibrator must be fitted before calling predict().")
            logits = np.log(probs / (1.0 - probs)).reshape(-1, 1)
            calibrated = self._sigmoid.predict_proba(logits)[:, 1]
        return np.clip(np.asarray(calibrated, dtype=np.float64), 0.0, 1.0)


def simulate_portfolio_pnl(
    y_true: np.ndarray,
    pd_scores: np.ndarray,
    cost_matrix: BusinessCostMatrixConfig,
    approve_max_pd: float,
    reject_min_pd: float,
    manual_review_default_catch_rate: float = 0.70,
    manual_review_good_approve_rate: float = 0.85,
) -> dict[str, float | int]:
    """Simulate portfolio P&L under a 3-zone PD decision policy."""
    y = np.asarray(y_true, dtype=np.int64)
    pds = np.asarray(pd_scores, dtype=np.float64)
    n_total = int(y.shape[0])
    if n_total == 0:
        raise ValueError("Cannot simulate portfolio P&L on an empty array.")

    loan_amt = float(cost_matrix.avg_loan_amount)
    margin = loan_amt * float(cost_matrix.interest_margin_rate)
    lgd = loan_amt * float(cost_matrix.loss_given_default_rate)
    review_cost = float(cost_matrix.manual_review_cost)

    approve_mask = pds < approve_max_pd
    reject_mask = pds >= reject_min_pd
    review_mask = (~approve_mask) & (~reject_mask)

    n_approve = int(np.sum(approve_mask))
    n_review = int(np.sum(review_mask))
    n_reject = int(np.sum(reject_mask))

    approve_good = int(np.sum(approve_mask & (y == 0)))
    approve_bad = int(np.sum(approve_mask & (y == 1)))

    review_good = int(np.sum(review_mask & (y == 0)))
    review_bad = int(np.sum(review_mask & (y == 1)))

    reject_good = int(np.sum(reject_mask & (y == 0)))

    approve_profit = approve_good * margin
    approve_loss = approve_bad * lgd

    review_profit = review_good * manual_review_good_approve_rate * margin
    review_loss = review_bad * (1.0 - manual_review_default_catch_rate) * lgd
    total_review_cost = n_review * review_cost

    total_default_loss = approve_loss + review_loss
    net_profit = approve_profit + review_profit - total_default_loss - total_review_cost
    opportunity_cost = reject_good * margin

    approved_default_rate = (approve_bad / n_approve) if n_approve > 0 else 0.0

    return {
        "approve_max_pd": round(float(approve_max_pd), 4),
        "reject_min_pd": round(float(reject_min_pd), 4),
        "n_applications": n_total,
        "n_approve": n_approve,
        "n_manual_review": n_review,
        "n_reject": n_reject,
        "approve_rate": round(n_approve / n_total, 4),
        "manual_review_rate": round(n_review / n_total, 4),
        "reject_rate": round(n_reject / n_total, 4),
        "approved_default_rate": round(float(approved_default_rate), 6),
        "net_profit": round(float(net_profit), 2),
        "profit_per_application": round(float(net_profit / n_total), 2),
        "total_default_loss": round(float(total_default_loss), 2),
        "total_review_cost": round(float(total_review_cost), 2),
        "opportunity_cost": round(float(opportunity_cost), 2),
    }


def optimize_decision_thresholds(
    y_true: np.ndarray,
    pd_scores: np.ndarray,
    cost_matrix: BusinessCostMatrixConfig,
    max_manual_review_rate: float = 0.25,
    manual_review_default_catch_rate: float = 0.70,
    manual_review_good_approve_rate: float = 0.85,
) -> dict[str, Any]:
    """Grid-search 3-zone PD thresholds maximizing net portfolio profit."""
    approve_grid = np.round(np.arange(0.02, 0.305, 0.01), 4)
    best_metrics: dict[str, float | int] | None = None

    for app_th in approve_grid:
        reject_grid = np.round(np.arange(float(app_th), 0.56, 0.02), 4)
        for rej_th in reject_grid:
            metrics = simulate_portfolio_pnl(
                y_true=y_true,
                pd_scores=pd_scores,
                cost_matrix=cost_matrix,
                approve_max_pd=float(app_th),
                reject_min_pd=float(rej_th),
                manual_review_default_catch_rate=manual_review_default_catch_rate,
                manual_review_good_approve_rate=manual_review_good_approve_rate,
            )
            if float(metrics["manual_review_rate"]) > max_manual_review_rate:
                continue
            if best_metrics is None or float(metrics["net_profit"]) > float(
                best_metrics["net_profit"]
            ):
                best_metrics = metrics

    if best_metrics is None:
        best_metrics = simulate_portfolio_pnl(
            y_true=y_true,
            pd_scores=pd_scores,
            cost_matrix=cost_matrix,
            approve_max_pd=0.08,
            reject_min_pd=0.08,
            manual_review_default_catch_rate=manual_review_default_catch_rate,
            manual_review_good_approve_rate=manual_review_good_approve_rate,
        )

    approve_all = simulate_portfolio_pnl(
        y_true=y_true,
        pd_scores=pd_scores,
        cost_matrix=cost_matrix,
        approve_max_pd=1.01,
        reject_min_pd=1.01,
        manual_review_default_catch_rate=manual_review_default_catch_rate,
        manual_review_good_approve_rate=manual_review_good_approve_rate,
    )
    naive_050 = simulate_portfolio_pnl(
        y_true=y_true,
        pd_scores=pd_scores,
        cost_matrix=cost_matrix,
        approve_max_pd=0.50,
        reject_min_pd=0.50,
        manual_review_default_catch_rate=manual_review_default_catch_rate,
        manual_review_good_approve_rate=manual_review_good_approve_rate,
    )

    best_profit = float(best_metrics["net_profit"])
    return {
        "best_approve_max_pd": float(best_metrics["approve_max_pd"]),
        "best_reject_min_pd": float(best_metrics["reject_min_pd"]),
        "best_metrics": best_metrics,
        "baselines": {
            "approve_all": approve_all,
            "naive_050": naive_050,
        },
        "profit_lift_vs_naive_050": round(best_profit - float(naive_050["net_profit"]), 2),
        "profit_lift_vs_approve_all": round(best_profit - float(approve_all["net_profit"]), 2),
    }


def _extract_positive_shap_values(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP output across tree models and SHAP versions into ``(n_samples, n_features)``."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _to_json_scalar(val: Any) -> float | int | str | None:
    """Convert pandas/numpy scalar to a pure JSON-serializable Python value."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return None if np.isnan(fval) or np.isinf(fval) else fval
    return str(val)


class CreditDecisionEngine:
    """End-to-end scoring, 3-zone policy routing, and SHAP audit reason-code generator."""

    def __init__(
        self,
        model: Any,
        calibrator: ProbabilityCalibrator,
        feature_names: list[str],
        categorical_categories: dict[str, list[str]],
        approve_max_pd: float,
        reject_min_pd: float,
        top_k_reason_codes: int,
        cost_matrix: BusinessCostMatrixConfig,
        model_name: str = "lightgbm",
    ) -> None:
        self.model = model
        self.calibrator = calibrator
        self.feature_names = list(feature_names)
        self.categorical_categories = {k: list(v) for k, v in categorical_categories.items()}
        self.approve_max_pd = float(approve_max_pd)
        self.reject_min_pd = float(reject_min_pd)
        self.top_k_reason_codes = int(top_k_reason_codes)
        self.cost_matrix = cost_matrix
        self.model_name = model_name
        self._explainer: shap.TreeExplainer | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Exclude cached SHAP explainer from pickle serialization."""
        state = self.__dict__.copy()
        state["_explainer"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore pickled state cleanly with an uninitialized explainer cache."""
        self.__dict__.update(state)
        self._explainer = None

    def _get_explainer(self) -> shap.TreeExplainer:
        """Lazily build and cache ``shap.TreeExplainer`` for low-latency scoring."""
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    def align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align columns and dtypes to the exact training schema."""
        aligned = df.reindex(columns=self.feature_names).copy()
        cat_set = set(self.categorical_categories)

        for col in self.feature_names:
            if col in cat_set:
                series = aligned[col].astype("object")
                series = series.where(series.isna(), series.astype(str))
                aligned[col] = pd.Categorical(
                    series,
                    categories=self.categorical_categories[col],
                )
            else:
                aligned[col] = pd.to_numeric(aligned[col], errors="coerce").astype(np.float32)

        return aligned

    def predict_raw_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict uncalibrated positive-class probabilities."""
        aligned = self.align_features(df)
        raw = self.model.predict_proba(aligned)[:, 1]
        return np.asarray(raw, dtype=np.float64)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict calibrated default probabilities."""
        raw = self.predict_raw_proba(df)
        return self.calibrator.predict(raw)

    def decide(self, pd_score: float) -> str:
        """Map calibrated PD score into a 3-zone credit decision."""
        if pd_score < self.approve_max_pd:
            return "AUTO_APPROVE"
        if pd_score >= self.reject_min_pd:
            return "AUTO_REJECT"
        return "MANUAL_REVIEW"

    def risk_band(self, pd_score: float) -> str:
        """Return LOW / MEDIUM / HIGH risk tier matching the decision thresholds."""
        if pd_score < self.approve_max_pd:
            return "LOW"
        if pd_score >= self.reject_min_pd:
            return "HIGH"
        return "MEDIUM"

    def expected_loan_profit(
        self,
        pd_score: float,
        cost_matrix: BusinessCostMatrixConfig | None = None,
    ) -> float:
        """Compute expected dollar profit/loss for an approved loan at ``pd_score``."""
        cm = cost_matrix if cost_matrix is not None else self.cost_matrix
        loan_amt = float(cm.avg_loan_amount)
        margin = loan_amt * float(cm.interest_margin_rate)
        lgd = loan_amt * float(cm.loss_given_default_rate)
        return round((1.0 - pd_score) * margin - pd_score * lgd, 2)

    def score_applications(
        self,
        df: pd.DataFrame,
        include_shap: bool = True,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Score one or more applications and attach audit-ready Top-K SHAP reason codes."""
        aligned = self.align_features(df)
        raw_probs = np.asarray(self.model.predict_proba(aligned)[:, 1], dtype=np.float64)
        cal_probs = self.calibrator.predict(raw_probs)

        k = min(top_k if top_k is not None else self.top_k_reason_codes, len(self.feature_names))
        shap_matrix: np.ndarray | None = None

        if include_shap and len(aligned) > 0:
            explainer = self._get_explainer()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                raw_shap = explainer.shap_values(aligned)
            shap_matrix = _extract_positive_shap_values(raw_shap)

        results: list[dict[str, Any]] = []
        for idx in range(len(aligned)):
            raw_pd = float(raw_probs[idx])
            cal_pd = float(cal_probs[idx])
            decision = self.decide(cal_pd)
            reasons: list[dict[str, Any]] = []

            if shap_matrix is not None and k > 0:
                row_shap = shap_matrix[idx]
                top_indices = np.argsort(np.abs(row_shap))[::-1][:k]
                for feat_idx in top_indices:
                    fname = self.feature_names[int(feat_idx)]
                    impact = float(row_shap[int(feat_idx)])
                    raw_val = aligned.iloc[idx, int(feat_idx)]
                    clean_val = _to_json_scalar(raw_val)
                    if isinstance(clean_val, float):
                        clean_val = round(clean_val, 4)
                    label = format_feature_label(fname)
                    direction = "increases_risk" if impact >= 0.0 else "decreases_risk"
                    verb = "increases" if impact >= 0.0 else "reduces"
                    val_str = format_display_value(clean_val)
                    reasons.append(
                        {
                            "feature": fname,
                            "label": label,
                            "feature_value": clean_val,
                            "shap_impact": round(impact, 6),
                            "direction": direction,
                            "reason_text": f"{label} ({val_str}) {verb} default risk ({impact:+.4f})",
                        }
                    )

            results.append(
                {
                    "raw_pd": round(raw_pd, 6),
                    "calibrated_pd": round(cal_pd, 6),
                    "decision": decision,
                    "risk_band": self.risk_band(cal_pd),
                    "expected_profit": self.expected_loan_profit(cal_pd),
                    "thresholds": {
                        "approve_max_pd": self.approve_max_pd,
                        "reject_min_pd": self.reject_min_pd,
                    },
                    "reason_codes": reasons,
                }
            )

        return results

    def save_portable(self, model_dir: Path) -> Path:
        """Persist engine metadata, native XGBoost JSON (if applicable), and joblib bundle."""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "calibrator": self.calibrator,
            "feature_names": self.feature_names,
            "categorical_categories": self.categorical_categories,
            "approve_max_pd": self.approve_max_pd,
            "reject_min_pd": self.reject_min_pd,
            "top_k_reason_codes": self.top_k_reason_codes,
            "cost_matrix": self.cost_matrix.model_dump(),
            "model_name": self.model_name,
        }
        joblib.dump(meta, model_dir / "engine_metadata.joblib", compress=3)

        xgb_json = model_dir / "xgboost_model.json"
        if self.model_name == "xgboost" and hasattr(self.model, "save_model"):
            self.model.save_model(str(xgb_json))
        elif xgb_json.is_file():
            xgb_json.unlink()

        engine_path = model_dir / "decision_engine.joblib"
        joblib.dump(self, engine_path, compress=3)
        return engine_path

    @classmethod
    def load_from_dir(cls, model_dir: Path) -> CreditDecisionEngine:
        """Load ``CreditDecisionEngine`` using portable XGBoost JSON when available."""
        model_dir = Path(model_dir)
        xgb_json = model_dir / "xgboost_model.json"
        meta_path = model_dir / "engine_metadata.joblib"

        if xgb_json.is_file() and meta_path.is_file():
            meta = joblib.load(meta_path)
            if meta.get("model_name") == "xgboost":
                model = xgb.XGBClassifier()
                model.load_model(str(xgb_json))
                raw_cm = meta["cost_matrix"]
                cost_matrix = (
                    BusinessCostMatrixConfig(**raw_cm) if isinstance(raw_cm, dict) else raw_cm
                )
                return cls(
                    model=model,
                    calibrator=meta["calibrator"],
                    feature_names=meta["feature_names"],
                    categorical_categories=meta["categorical_categories"],
                    approve_max_pd=meta["approve_max_pd"],
                    reject_min_pd=meta["reject_min_pd"],
                    top_k_reason_codes=meta["top_k_reason_codes"],
                    cost_matrix=cost_matrix,
                    model_name=meta["model_name"],
                )

        engine_path = model_dir / "decision_engine.joblib"
        if engine_path.is_file():
            return joblib.load(engine_path)

        raise FileNotFoundError(
            f"No trained decision engine artifacts found in {model_dir}. "
            "Expected xgboost_model.json + engine_metadata.joblib or decision_engine.joblib."
        )
