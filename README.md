# Credit Risk Scoring & Audit-Ready Decision Engine

[![CI](https://github.com/mu-zho/credit-risk-decision-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/credit-risk-decision-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.36%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end, production-grade **Credit Risk Scoring, Cost-Sensitive Policy Optimization, and Regulatory Audit Engine** built on the real 7-table [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) relational dataset (>58M historical records across 307,511 applications).

Instead of stopping at a Jupyter notebook claiming high AUC with an arbitrary `0.50` cutoff, this system translates calibrated default probabilities into **maximum expected portfolio profit**, attaches **individual SHAP reason codes** for every credit decision, and monitors **data drift** and **ECOA 80% fairness compliance**.

---

## Executive Summary & Business Impact

Under a standard consumer-lending cost structure (`$10,000` average principal, `15%` good-loan interest margin = `+$1,500`, `85%` Loss Given Default = `-$8,500`, `$25` manual analyst review cost), **one defaulted loan wipes out the profit of ~5.7 repaid loans**.

Optimizing a 3-zone policy (**Auto-Approve `< 9%` PD**, **Manual Review `9%–27%` PD**, **Auto-Reject `>= 27%` PD**) on **Isotonic-calibrated XGBoost** delivers:

| Metric | Approve All Baseline | Naive `0.50` Cutoff | **Champion 3-Zone Engine (XGBoost)** |
|---|---:|---:|---:|
| **OOF ROC-AUC / PR-AUC** | — | — | **`0.7849`** / **`0.2752`** |
| **KS-Statistic** | — | — | **`43.05%`** |
| **Calibration (Brier / ECE)** | — | `0.1668` / `0.2827` *(raw)* | **`0.0660`** / **`0.00033`** *(isotonic)* |
| **Approved Default Rate** | `8.07%` | `7.73%` | **`3.53%`** *(-54% vs Naive)* |
| **Total Default Loss (307k apps)** | `$211.01M` | `$200.50M` | **`$94.32M`** |
| **Simulated Net Profit (OOF)** | `$213.02M` | `$222.05M` | **`$299.16M`** (**`+$77.11M` lift**) |
| **Net Profit / Application** | `$692.71` | `$722.07` | **`$972.84`** (**`+$250.77` / app**) |

---

## System Architecture

```mermaid
flowchart LR
    A[7 Kaggle CSV Tables<br/>307k Apps + 58M History] --> B[DuckDB Streaming<br/>ZSTD Parquet]
    B --> C[Pandera Polars<br/>Schema & Integrity Audit]
    C --> D[DuckDB + Polars<br/>225 Leakage-Free Features]
    D --> E[Stratified 5-Fold CV<br/>LightGBM vs XGBoost + MLflow]
    E --> F[OOF Isotonic Calibration<br/>+ 3-Zone P&L Optimizer]
    F --> G[Portable Model Bundle<br/>XGBoost JSON + Metadata]
    G --> H[FastAPI REST API<br/>/predict + Top-5 SHAP]
    G --> I[Streamlit Underwriter<br/>P&L & Risk Simulator]
    G --> J[Evidently AI Drift &<br/>ECOA 80% Fairness Audit]
```

---

## Visual Evaluation & Explainability

### 1. Probability Calibration & 3-Zone Portfolio P&L Lift
Isotonic calibration eliminates the upward bias introduced by class-imbalance weighting (`scale_pos_weight ≈ 11.4`), reducing Expected Calibration Error (ECE) by **99.9%** (`0.2827 → 0.00033`) so predicted PDs map directly to dollar expected loss:

![Calibration and Portfolio PnL](docs/assets/calibration_and_pnl.png)

### 2. Global Portfolio Risk Drivers & Individual SHAP Audit Trail
Six of the Top-12 global split-gain drivers are engineered multi-table features (`EXT_SOURCE_MEAN`, `EXT_SOURCE_MIN`, `cc_last_6m_utilization_mean`, `GOODS_TO_CREDIT_RATIO`, `inst_late_rate`, `inst_last_180d_dpd_max`). Every decision returns an individual Top-5 SHAP breakdown:

![Top Features and SHAP Audit](docs/assets/top_features_and_shap.png)

---

## Data Engineering, Governance & Compliance

### Multi-Table Anti-Leakage Engineering ([`src/features/build_features.py`](src/features/build_features.py))
- **Zero Entity Leakage Verified:** DuckDB cross-check confirms `0` overlapping `SK_ID_CURR` identifiers between `application_train` (`307,511`) and `application_test` (`48,744`).
- **Two-Stage `bureau_balance → bureau` Rollup:** Aggregates 27.3M monthly bureau balance rows by `SK_ID_BUREAU` before rolling up to `SK_ID_CURR`, preventing 1:N:M row fan-out (enforced at runtime with Polars `validate="1:1"` joins).
- **Real-World Anomaly Handling ([`src/data/validate.py`](src/data/validate.py)):** Captures `DAYS_EMPLOYED = 365243` (`55,374` rows / `18.01%`, which exhibit a lower `5.40%` default rate vs `8.66%` normal) into a binary `DAYS_EMPLOYED_ANOM` signal before nulling the sentinel.
- **Automated Anti-Leakage Tests ([`tests/test_features.py`](tests/test_features.py)):** Verifies bit-for-bit identical features when `TARGET` is flipped and exact train/test schema parity.

### Evidently AI Drift & ECOA Fairness Audits
- **Data Drift ([`src/monitoring/drift_report.py`](src/monitoring/drift_report.py)):** Runs `DataDriftPreset()` over Top-20 features + `calibrated_pd`. Under simulated macro stress (`--simulate-stress`), detects `3/21` (`14.29%`) shifted features (`EXT_SOURCE_MEAN`, `inst_late_rate`, `calibrated_pd`) and exports an interactive HTML report.
- **Subgroup Fairness Audit ([`src/monitoring/fairness_audit.py`](src/monitoring/fairness_audit.py)):** Evaluated on 5,000 stratified reference applications (`approve < 9%`, `reject >= 27%`):
  - **`CODE_GENDER`:** Disparate Impact Ratio = **`0.8284`** (**PASS** ECOA 80% rule; Female `75.1%` approve / `7.25%` obs. default vs Male `62.2%` approve / `9.71%` obs. default; calibration gap `<= 0.32%`).
  - **`AGE_BAND`:** Disparate Impact Ratio = **`0.6225`** (**FLAGGED for compliance review**; `<30` cohort exhibits `11.95%` observed default rate vs `60+` at `4.66%`, calibration gap `<= 0.53%` across all bands — transparently surfaced for ECOA age-neutral policy review).

---

## Audit-Ready REST API (`POST /predict`)

Interactive Swagger docs are served at `http://localhost:8000/docs`. Sample live response from the loaded champion XGBoost engine (with lazy-cached `shap.TreeExplainer`, ~`150ms` warm single-request CPU latency):

```json
{
  "applicant_id": 100002,
  "model_name": "xgboost",
  "raw_pd": 0.782934,
  "calibrated_pd": 0.26875,
  "decision": "MANUAL_REVIEW",
  "risk_band": "MEDIUM",
  "expected_profit": -1187.5,
  "thresholds": {
    "approve_max_pd": 0.09,
    "reject_min_pd": 0.27
  },
  "reason_codes": [
    {
      "feature": "GOODS_TO_CREDIT_RATIO",
      "label": "Collateral Goods-to-Credit LTV Proxy",
      "feature_value": 0.7163,
      "shap_impact": 0.198597,
      "direction": "increases_risk",
      "reason_text": "Collateral Goods-to-Credit LTV Proxy (0.716) increases default risk (+0.1986)"
    },
    {
      "feature": "ORGANIZATION_TYPE",
      "label": "Employer Industry / Organization",
      "feature_value": "Housing",
      "shap_impact": -0.169341,
      "direction": "decreases_risk",
      "reason_text": "Employer Industry / Organization (Housing) reduces default risk (-0.1693)"
    }
  ]
}
```

---

## Repository Structure

```text
credit-risk-decision-engine/
├── .github/workflows/ci.yml              # GitHub Actions: Ruff + Pytest on every push
├── app/dashboard.py                      # Streamlit Underwriter P&L, SHAP & Fairness UI
├── configs/config.yaml                   # Centralized paths, cost matrix, & thresholds
├── docs/
│   ├── assets/                           # Portfolio charts embedded in README
│   └── INTERVIEW_GUIDE.md                # Client pitch & technical Q&A cheat-sheet
├── notebooks/
│   ├── 01_eda_data_quality.ipynb         # Colab EDA, DuckDB Parquet & Pandera audit
│   └── 02_modeling_and_decision_engine.ipynb # Colab training, Optuna, calibration & SHAP
├── src/
│   ├── api/{main.py,schemas.py}          # FastAPI endpoints (/health, /model-info, /predict)
│   ├── data/{ingest.py,validate.py}      # Kaggle CLI + DuckDB Parquet + Pandera schemas
│   ├── features/build_features.py        # 225 leakage-free DuckDB/Polars features
│   ├── models/{train.py,decision_engine.py} # CV training, calibrator, P&L optimizer, SHAP
│   └── monitoring/{drift_report.py,fairness_audit.py} # Evidently AI & ECOA 80% audit
├── tests/                                # 25 automated unit & integration tests
├── Dockerfile
├── docker-compose.yml                    # One-command API (:8000) + Dashboard (:8501)
├── Makefile
└── pyproject.toml
```

---

## Quickstart

### 1. Local Setup (`uv`)
```bash
git clone https://github.com/mu-zho/credit-risk-decision-engine.git
cd credit-risk-decision-engine
uv sync --extra dev
```

### 2. Run Tests & Linter
```bash
uv run ruff check src tests app
uv run pytest -v
```

### 3. Launch API & Underwriter Dashboard
```bash
# Option A: Local processes
uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
uv run streamlit run app/dashboard.py

# Option B: Full stack via Docker Compose (requires trained artifacts in ./models)
docker compose up --build
```

### 4. Reproduce Full Dataset Pipeline (Local or Google Colab)
1. Configure `KAGGLE_API_TOKEN` (or `~/.kaggle/kaggle.json`) and accept rules for `home-credit-default-risk`.
2. Run the pipeline end-to-end via `Makefile` (or run [`notebooks/01_eda_data_quality.ipynb`](notebooks/01_eda_data_quality.ipynb) & [`notebooks/02_modeling_and_decision_engine.ipynb`](notebooks/02_modeling_and_decision_engine.ipynb) in Google Colab):
   ```bash
   make ingest validate features train drift fairness
   ```

---

## License

Released under the [MIT License](LICENSE).
