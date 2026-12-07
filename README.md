# Credit Risk Scoring & Cost-Sensitive Decision Engine

[![CI](https://github.com/mu-zho/credit-risk-decision-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/credit-risk-decision-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Cost-sensitive credit underwriting, SHAP adverse-action explainability, and governance system built on the 7-table [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset (>58M historical records across 307,511 applications). Maps isotonic-calibrated default probabilities to maximum expected portfolio profit instead of an arbitrary `0.50` cutoff. All metrics below come from [`models/training_metrics.json`](models/training_metrics.json) and match [`docs/Credit_Risk_Decision_Engine_Case_Study.pdf`](docs/Credit_Risk_Decision_Engine_Case_Study.pdf).

**Live Demo:** [Open Interactive Streamlit Underwriter App](https://credit-risk-decision-engine.streamlit.app/) | [View 9-Slide Case Study PDF](docs/Credit_Risk_Decision_Engine_Case_Study.pdf)

---

## Business Impact & Executive Summary

Under standard consumer-lending economics (`$10,000` average principal, `15%` good-loan margin = `+$1,500`, `85%` Loss Given Default = `-$8,500`, `$25` manual analyst review cost), one defaulted loan wipes out the profit of `5.67` repaid loans. Optimizing a 3-zone policy (**Auto-Approve `< 8%` PD**, **Manual Review `8% to 22%` PD**, **Auto-Reject `>= 22%` PD**) on Optuna-tuned, isotonic-calibrated LightGBM delivers `+$78.17M` net profit lift over the calibrated `0.50` cutoff:

| Metric | Approve All Baseline | Naive `0.50` Cutoff | XGBoost Runner-Up | **Champion Engine (LightGBM)** |
|---|---:|---:|---:|---:|
| **OOF ROC-AUC / PR-AUC** | N/A | `0.7868` / `0.2778` | `0.7836` / `0.2735` | **`0.7868`** / **`0.2778`** |
| **KS-Statistic** | N/A | `43.50%` | `42.72%` | **`43.50%`** |
| **Calibration (Brier / ECE)** | N/A | `0.0659` / `0.00020` | `0.0661` / `0.00038` | **`0.0659`** / **`0.00020`** |
| **Decision Cutoffs** | None (`100%` approve) | `0.50` / `0.50` | `8%` / `24%` | **`8%` / `22%`** |
| **Approved Default Rate** | `8.07%` | `7.78%` | `3.44%` | **`3.23%`** (`-58%` vs Naive) |
| **Total Default Loss (307k apps)** | `$211.01M` | `$202.26M` | `$87.32M` | **`$81.36M`** |
| **Simulated Net Profit (OOF)** | `$213.02M` | `$220.63M` | `$298.01M` | **`$298.80M`** (`+$78.17M` lift) |
| **Net Profit / Application** | `$692.71` | `$717.48` | `$969.11` | **`$971.66`** (`+$254.18` / app) |

> **Calibration note:** Both `Naive 0.50 Cutoff` and `Champion Engine` evaluate on the same isotonic-calibrated OOF probabilities to isolate policy thresholding impact. Pre-calibration class-weighted LightGBM recorded `ROC-AUC 0.7874`, `KS 43.56%`, `Brier 0.1741`, and `ECE 0.2946`.

![Calibration and Portfolio PnL](docs/assets/calibration_and_pnl.png)

### Economic Sensitivity Analysis (5,000 Stratified OOF Sample)

Stress-tested on [`models/reference_sample.parquet`](models/reference_sample.parquet) via `simulate_portfolio_pnl`:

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

A typed YAML contract ([`src/config.py`](src/config.py)) shares cost assumptions, feature schemas, and calibrated cutoffs across offline DuckDB/Polars training, FastAPI scoring (`/predict`, interactive schema at `/docs`), and the Streamlit underwriter workbench.

---

## Key Engineering Decisions

### 1. Zero Entity Leakage & Fan-Out Prevention

Verified `0` overlapping `SK_ID_CURR` identifiers between `application_train` (`307,511`) and `application_test` (`48,744`) ([`src/features/build_features.py`](src/features/build_features.py)). Monthly `bureau_balance` (`27.3M` rows) aggregates by `SK_ID_BUREAU` before rolling up to `SK_ID_CURR`, enforced with Polars `validate="1:1"` joins and automated target-flip tests ([`tests/test_features.py`](tests/test_features.py)).

### 2. Sentinel Anomaly Isolation

Captures `DAYS_EMPLOYED = 365243` (`55,374` rows / `18.01%`, exhibiting a `5.40%` default rate vs. `8.66%` normal) in a binary `DAYS_EMPLOYED_ANOM` flag before nulling the sentinel ([`src/data/validate.py`](src/data/validate.py)).

### 3. Isotonic Calibration & Cached SHAP Explainability

Corrects `scale_pos_weight` (`~11.4`) upward bias by reducing ECE `99.9%` (`0.2946` to `0.00020`) ([`src/models/decision_engine.py`](src/models/decision_engine.py)). Ten of the Top-12 split-gain drivers are engineered multi-table features, and a lazy-cached `shap.TreeExplainer` serves Top-5 applicant reason codes in `~121 ms` warm CPU latency via `POST /predict` (interactive Swagger schema at `/docs`).

![Top Features and SHAP Audit](docs/assets/top_features_and_shap.png)

### 4. ECOA 80% Fairness & Drift Governance

Evaluated at `[8%, 22%]` on 5,000 stratified reference rows ([`src/monitoring/`](src/monitoring/)): `CODE_GENDER` passes ECOA parity (`DI = 0.8039`; Female `71.8%` vs. Male `57.7%` approval), while `AGE_BAND` flags `DI = 0.5831` (`<30` cohort `11.95%` observed default vs. `60+` at `4.66%`) with subgroup calibration gaps `<= 0.47 pp`. Under simulated macro stress (`--simulate-stress`), Evidently AI flags `4/21` (`19.05%`) shifted features (`EXT_SOURCE_MEAN`, `inst_late_rate`, `EXT_SOURCE_3`, `calibrated_pd`).

---

## Project Structure

```text
credit-risk-decision-engine/
├── .github/workflows/ci.yml              # GitHub Actions: Ruff + Pytest on every push
├── .streamlit/config.toml                # Streamlit light/dark theme config
├── app/dashboard.py                      # Streamlit Underwriter P&L, SHAP & Fairness UI
├── configs/config.yaml                   # Centralized paths, cost matrix & thresholds
├── docs/
│   ├── assets/                           # Portfolio charts embedded in README
│   └── Credit_Risk_Decision_Engine_Case_Study.pdf # 9-slide minimalist PDF case study
├── models/                               # LightGBM bundle, metrics JSON & 5k reference sample
├── notebooks/
│   ├── 01_eda_data_quality.ipynb         # Colab EDA, DuckDB Parquet & Pandera audit
│   └── 02_modeling_and_decision_engine.ipynb # Colab training, Optuna, calibration & SHAP
├── reports/drift/drift_summary.json      # Tracked Evidently stress-test JSON summary
├── src/
│   ├── api/{main.py,schemas.py}          # FastAPI endpoints (/health, /model-info, /predict)
│   ├── config.py                         # Typed YAML settings loader
│   ├── data/{ingest.py,validate.py}      # Kaggle CLI + DuckDB Parquet + Pandera schemas
│   ├── features/build_features.py        # 225 leakage-free DuckDB/Polars features
│   ├── models/{train.py,decision_engine.py} # CV training, calibrator, P&L optimizer, SHAP
│   └── monitoring/{drift_report.py,fairness_audit.py} # Evidently AI & ECOA 80% audit
├── tests/                                # 25 automated unit & integration tests
├── Dockerfile
├── docker-compose.yml                    # API (:8000) + Dashboard (:8501)
├── Makefile
├── pyproject.toml
└── requirements.txt                      # Lean dependency list for Streamlit Community Cloud
```

---

## Quickstart

Prerequisites: Python 3.12, `uv`, and Docker (optional). Note that the Streamlit app and tests run directly from the tracked `models/` bundle without downloading raw Kaggle files.

```bash
# 1. Install dependencies & verify lint/tests
uv sync --extra dev
uv run ruff check .
uv run pytest -v

# 2. Launch FastAPI (/docs) and Streamlit workbench
uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
uv run streamlit run app/dashboard.py

# 3. Or run full stack via Docker Compose
docker compose up --build

# 4. Reproduce full Kaggle pipeline (requires KAGGLE_API_TOKEN)
make ingest validate features train drift fairness
```

---

## License & Author

- Source code licensed under the [MIT License](LICENSE); underlying `home-credit-default-risk` data remains subject to Kaggle competition terms.
- Author: **Rifqi Sirojul Muzhoffar (mu-zho)** ([github.com/mu-zho](https://github.com/mu-zho))
