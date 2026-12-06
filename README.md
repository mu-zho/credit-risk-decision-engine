# Credit Risk Scoring & Cost-Sensitive Decision Engine

[![CI](https://github.com/mu-zho/credit-risk-decision-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/credit-risk-decision-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A **Credit Risk Scoring, Cost-Sensitive Policy Optimization, and Compliance Audit System** built on the real 7-table [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) relational dataset (>58M historical records across 307,511 applications).

Instead of stopping at a Jupyter notebook claiming high AUC with an arbitrary `0.50` cutoff, this system maps calibrated default probabilities to **maximum expected portfolio profit**, attaches **individual SHAP reason codes** for every credit decision, and runs **data drift** and **ECOA 80% fairness compliance** checks. Every number below comes from [`models/training_metrics.json`](models/training_metrics.json) and matches the 9-slide deck.

> **Executive Presentation:** View or download [`docs/Credit_Risk_Decision_Engine_Case_Study.pdf`](docs/Credit_Risk_Decision_Engine_Case_Study.pdf) (9 slides, reproducible via `uv run python -m src.reporting.build_deck`). | **Streamlit App:** Pre-configured with [`.streamlit/config.toml`](.streamlit/config.toml), [`requirements.txt`](requirements.txt), and the `models/` inference bundle for Streamlit Community Cloud.

---

## Executive Summary & Business Impact

Under a standard consumer-lending cost structure (`$10,000` average principal, `15%` good-loan interest margin = `+$1,500`, `85%` Loss Given Default = `-$8,500`, `$25` manual analyst review cost), **one defaulted loan wipes out the profit of ~5.7 repaid loans**.

Optimizing a 3-zone policy (**Auto-Approve `< 8%` PD**, **Manual Review `8%–22%` PD**, **Auto-Reject `>= 22%` PD**) on **Optuna-tuned, Isotonic-calibrated LightGBM** (which outperformed XGBoost in 5-fold Stratified CV) delivers:

| Metric | Approve All Baseline | Naive `0.50` Cutoff | XGBoost Runner-Up | **Champion Engine (LightGBM)** |
|---|---:|---:|---:|---:|
| **OOF ROC-AUC / PR-AUC** | N/A *(no model)* | `0.7868` / `0.2778` *(same model)* | `0.7836` / `0.2735` | **`0.7868`** / **`0.2778`** |
| **KS-Statistic** | N/A *(no model)* | `43.50%` *(same model)* | `42.72%` | **`43.50%`** |
| **Calibration (Brier / ECE)** | N/A *(no model)* | `0.0659` / `0.00020` *(isotonic)* | `0.0661` / `0.00038` | **`0.0659`** / **`0.00020`** *(isotonic)* |
| **Decision Cutoffs** | None *(100% approve)* | `0.50` / `0.50` | `8%` / `24%` | **`8%` / `22%`** |
| **Approved Default Rate** | `8.07%` | `7.78%` | `3.44%` | **`3.23%`** *(-58% vs Naive)* |
| **Total Default Loss (307k apps)** | `$211.01M` | `$202.26M` | `$87.32M` | **`$81.36M`** |
| **Simulated Net Profit (OOF)** | `$213.02M` | `$220.63M` | `$298.01M` | **`$298.80M`** (**`+$78.17M` lift**) |
| **Net Profit / Application** | `$692.71` | `$717.48` | `$969.11` | **`$971.66`** (**`+$254.18` / app**) |

> **Calibration note:** Both `Naive 0.50 Cutoff` and `Champion Engine (LightGBM)` evaluate on the same isotonic-calibrated OOF probabilities to isolate the P&L impact of cost-sensitive thresholding. Before calibration, raw class-weighted LightGBM scores recorded `ROC-AUC 0.7874`, `KS 43.56%`, `Brier 0.1741`, and `ECE 0.2946`.

### Economic Sensitivity Analysis (5,000 Stratified OOF Sample)

Evaluated on [`models/reference_sample.parquet`](models/reference_sample.parquet) via `simulate_portfolio_pnl` to stress-test the `[8%, 22%]` policy under tightening credit margins and higher default severity (`$10,000` average principal):

| Scenario | Economic Assumptions | Naive `0.50` Profit / App | 3-Zone `[8%, 22%]` Profit / App | Incremental Lift / App |
|---|---|---:|---:|---:|
| **Severe Stress** | `12%` margin, `95%` LGD, `$35` review, `55%` catch | `$352.98` | **`$630.10`** | **`+$277.12`** |
| **Conservative** | `13%` margin, `90%` LGD, `$30` review, `60%` catch | `$483.92` | **`$753.51`** | **`+$269.59`** |
| **Base Case** | `15%` margin, `85%` LGD, `$25` review, `70%` catch | `$706.50` | **`$977.58`** | **`+$271.08`** |
| **Optimistic** | `17%` margin, `80%` LGD, `$20` review, `75%` catch | `$929.08` | **`$1,185.67`** | **`+$256.59`** |

---

## System Architecture

```mermaid
flowchart LR
    A["7 Kaggle CSV Tables<br/>307k Apps + 58M History"] --> B["DuckDB Streaming<br/>ZSTD Parquet"]
    B --> C["Pandera Polars<br/>Schema & Integrity Audit"]
    C --> D["DuckDB + Polars<br/>225 Leakage-Free Features"]
    D --> E["Stratified 5-Fold CV<br/>LightGBM vs XGBoost + Optuna + MLflow"]
    E --> F["OOF Isotonic Calibration<br/>+ 3-Zone P&L Optimizer"]
    F --> G["Portable Model Bundle<br/>Decision Engine + Metadata"]
    G --> H["FastAPI REST API<br/>/predict + Top-5 SHAP"]
    G --> I["Streamlit Underwriter<br/>P&L, SHAP & Fairness UI"]
    G --> J["Evidently AI Drift &<br/>ECOA 80% Fairness Audit"]
```

---

## Visual Evaluation & Explainability

### 1. Probability Calibration & 3-Zone Portfolio P&L Lift
Isotonic calibration eliminates the upward bias introduced by class-imbalance weighting (`scale_pos_weight ≈ 11.4`), reducing Expected Calibration Error (ECE) by **99.9%** (`0.2946 → 0.00020`) so predicted PDs map directly to dollar expected loss:

![Calibration and Portfolio PnL](docs/assets/calibration_and_pnl.png)

### 2. Global Portfolio Risk Drivers & Individual SHAP Audit Trail
Ten of the Top-12 global split-gain drivers are engineered multi-table features (`EXT_SOURCE_MEAN`, `CREDIT_TERM`, `EXT_SOURCE_MIN`, `EXT_SOURCE_2_X_3`, `GOODS_TO_CREDIT_RATIO`, `pos_cnt_instalment_future_mean`, `cc_last_6m_utilization_mean`, `inst_late_rate`, `EXT_SOURCE_MAX`, `bureau_active_debt_to_credit_ratio`). Every decision returns an individual Top-5 SHAP breakdown:

![Top Features and SHAP Audit](docs/assets/top_features_and_shap.png)

---

## Data Engineering, Governance & Compliance

### Multi-Table Anti-Leakage Engineering ([`src/features/build_features.py`](src/features/build_features.py))
- **Zero Entity Leakage Verified:** DuckDB cross-check confirms `0` overlapping `SK_ID_CURR` identifiers between `application_train` (`307,511`) and `application_test` (`48,744`).
- **Two-Stage `bureau_balance → bureau` Rollup:** Aggregates 27.3M monthly bureau balance rows by `SK_ID_BUREAU` before rolling up to `SK_ID_CURR`, preventing 1:N:M row fan-out (enforced at runtime with Polars `validate="1:1"` joins).
- **Real-World Anomaly Handling ([`src/data/validate.py`](src/data/validate.py)):** Captures `DAYS_EMPLOYED = 365243` (`55,374` rows / `18.01%`, which exhibit a lower `5.40%` default rate vs `8.66%` normal) into a binary `DAYS_EMPLOYED_ANOM` signal before nulling the sentinel.
- **Automated Anti-Leakage Tests ([`tests/test_features.py`](tests/test_features.py)):** Verifies bit-for-bit identical features when `TARGET` is flipped and exact train/test schema parity.

### Evidently AI Drift & ECOA Fairness Audits
- **Data Drift ([`src/monitoring/drift_report.py`](src/monitoring/drift_report.py)):** Runs `DataDriftPreset()` over Top-20 features + `calibrated_pd`. Under simulated macro stress (`--simulate-stress`), detects `4/21` (`19.05%`) shifted features (`EXT_SOURCE_MEAN`, `inst_late_rate`, `EXT_SOURCE_3`, `calibrated_pd`) and exports an interactive HTML report.
- **Subgroup Fairness Audit ([`src/monitoring/fairness_audit.py`](src/monitoring/fairness_audit.py)):** Evaluated on 5,000 stratified reference applications (`approve < 8%`, `reject >= 22%`):
  - **`CODE_GENDER`:** Disparate Impact Ratio = **`0.8039`** (**PASS** ECOA 80% rule; Female `71.8%` approve / `7.25%` obs. default vs Male `57.7%` approve / `9.71%` obs. default; calibration gap `<= 0.37%`).
  - **`AGE_BAND`:** Disparate Impact Ratio = **`0.5831`** (**FLAGGED for compliance review**; `<30` cohort exhibits `11.95%` observed default rate vs `60+` at `4.66%`, calibration gap `<= 0.47%` across all bands, transparently surfaced for ECOA age-neutral policy review).

---

## REST API (`POST /predict`)

Interactive Swagger docs are served at `http://localhost:8000/docs`. Sample live response from the loaded champion LightGBM engine (with lazy-cached `shap.TreeExplainer`, ~`121ms` warm single-request CPU latency):

```json
{
  "applicant_id": 100001,
  "model_name": "lightgbm",
  "raw_pd": 0.808569,
  "calibrated_pd": 0.282597,
  "decision": "AUTO_REJECT",
  "risk_band": "HIGH",
  "expected_profit": -1325.97,
  "thresholds": {
    "approve_max_pd": 0.08,
    "reject_min_pd": 0.22
  },
  "reason_codes": [
    {
      "feature": "EXT_SOURCE_MEAN",
      "label": "Average External Credit Score",
      "feature_value": 0.3159,
      "shap_impact": 0.634876,
      "direction": "increases_risk",
      "reason_text": "Average External Credit Score (0.316) increases default risk (+0.6349)"
    },
    {
      "feature": "pos_last_12m_dpd_count",
      "label": "POS Past-Due Months (Last 12M)",
      "feature_value": 10.0,
      "shap_impact": 0.289309,
      "direction": "increases_risk",
      "reason_text": "POS Past-Due Months (Last 12M) (10.00) increases default risk (+0.2893)"
    }
  ]
}
```

---

## Repository Structure

```text
credit-risk-decision-engine/
├── .github/workflows/ci.yml              # GitHub Actions: Ruff + Pytest on every push
├── .streamlit/config.toml                # Dual editorial light/dark Streamlit theme
├── app/dashboard.py                      # Streamlit Underwriter P&L, SHAP & Fairness UI
├── configs/config.yaml                   # Centralized paths, cost matrix & thresholds
├── docs/
│   ├── assets/                           # Portfolio charts embedded in README
│   └── Credit_Risk_Decision_Engine_Case_Study.pdf # 9-slide large-type editorial PDF
├── models/                               # Lightweight LightGBM bundle, metrics JSON & 5k sample (~2.3 MB)
├── notebooks/
│   ├── 01_eda_data_quality.ipynb         # Colab EDA, DuckDB Parquet & Pandera audit
│   └── 02_modeling_and_decision_engine.ipynb # Colab training, Optuna, calibration & SHAP
├── reports/drift/drift_summary.json      # Tracked Evidently stress-test JSON summary
├── src/
│   ├── api/{main.py,schemas.py}          # FastAPI endpoints (/health, /model-info, /predict)
│   ├── data/{ingest.py,validate.py}      # Kaggle CLI + DuckDB Parquet + Pandera schemas
│   ├── features/build_features.py        # 225 leakage-free DuckDB/Polars features
│   ├── models/{train.py,decision_engine.py} # CV training, calibrator, P&L optimizer, SHAP
│   ├── monitoring/{drift_report.py,fairness_audit.py} # Evidently AI & ECOA 80% audit
│   └── reporting/build_deck.py           # Reproducible 9-slide PDF deck generator
├── tests/                                # 25 automated unit & integration tests
├── Dockerfile
├── docker-compose.yml                    # One-command API (:8000) + Dashboard (:8501)
├── Makefile
├── pyproject.toml
└── requirements.txt                      # Lean dependency list for Streamlit Community Cloud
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

# Regenerate the 9-slide case study PDF from models/ & reports/
uv run python -m src.reporting.build_deck

# Option B: Full stack via Docker Compose
docker compose up --build
```

### 4. Reproduce Full Dataset Pipeline (Local or Google Colab)
1. Configure `KAGGLE_API_TOKEN` (or `~/.kaggle/kaggle.json`) and accept rules for `home-credit-default-risk`.
2. Run all pipeline stages via `Makefile` (or run [`notebooks/01_eda_data_quality.ipynb`](notebooks/01_eda_data_quality.ipynb) & [`notebooks/02_modeling_and_decision_engine.ipynb`](notebooks/02_modeling_and_decision_engine.ipynb) in Google Colab):
   ```bash
   make ingest validate features train drift fairness
   ```

---

## License, Dataset & Author

- Source code licensed under the [MIT License](LICENSE).
- Underlying Home Credit Default Risk dataset (`home-credit-default-risk`) remains subject to Kaggle competition terms.
- Author: **Rifqi Sirojul Muzhoffar** ([github.com/mu-zho](https://github.com/mu-zho))
