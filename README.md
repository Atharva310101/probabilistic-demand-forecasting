# 🛒 Retail Pulse: Probabilistic Demand Intelligence

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-Probabilistic-brightgreen.svg)
![Polars](https://img.shields.io/badge/Polars-Data_Engineering-yellow.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-Microservice-009688.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-BI_Dashboard-FF4B4B.svg)

## 📌 Executive Summary
**Retail Pulse** is an end-to-end, probabilistic machine learning pipeline designed to optimize supply chain inventory and reduce holding costs. Trained on 59M+ rows of hierarchical retail data (M5 Forecasting), the system replaces traditional point-estimate forecasting with risk-aware quantile regression (P10, P50, P90). 

By implementing custom asymmetric loss functions and serving predictions via a real-time FastAPI microservice, this architecture successfully demonstrated a **5.7% reduction in inventory waste, projecting an annualized operational savings of ~$2.1M across 10 retail locations.**

---

## 🏗️ System Architecture & Tech Stack

The project is structured as a full-stack data product, encompassing Data Engineering, MLOps, Model Serving, and Business Intelligence.

* **Data Engineering & ETL:** `Polars` (Out-of-Core Processing), `DuckDB` (Analytical Querying)
* **Data Validation:** Automated schema & anomaly contracts prior to training.
* **Machine Learning:** `LightGBM` (Quantile Regression), `SHAP` (Game-Theoretic Explainability)
* **Experiment Tracking:** `MLflow` (Hyperparameter & Artifact Management)
* **Model Serving:** `FastAPI`, `Uvicorn` (REST API Microservice)
* **Business Intelligence:** `Streamlit`, `Plotly` (Interactive UI & Financial Simulation)

---

## 💰 Business Impact & Financial Backtesting
A custom backtesting engine was developed to translate forecast accuracy (RMSE) into direct operational ROI. The simulation penalized stockouts at 5x the cost of overstocking to reflect real-world grocery margins.

* **Baseline (28-Day Moving Average):** $294,046 in penalty costs (missed sales + spoilage).
* **AI System (LightGBM):** $277,283 in penalty costs.
* **Net ROI:** **$16,763 saved per location, per month.**

---

## 🧠 Machine Learning: Explainability & Features

To ensure stakeholder trust, the "black box" of gradient boosting was dismantled using SHAP (SHapley Additive exPlanations). 

![SHAP Feature Importance Plot](images/shap_summary_plot.png)

**Key Engineered Signals:**
1. **Short-Term Momentum (`rolling_mean_7`):** Proved to be the dominant driver of demand spikes.
2. **Price Elasticity (`price_discount_ratio`):** Allowed the model to dynamically adjust to promotional markdowns.
3. **Exogenous Calendar Events (`snap_CA`):** Successfully captured localized macroeconomic demand surges related to state food assistance distributions.
4. **Cyclical Time Encoding:** Utilized trigonometric Sine/Cosine transformations to eliminate year-end temporal boundary errors.

---

## 🖥️ The Application Layer

### 1. The Executive BI Dashboard (Streamlit + DuckDB)
An interactive interface allowing supply chain managers to monitor macro-level categorical performance and drill down into SKU-level predictive analytics. The dashboard visualizes the "Cone of Uncertainty," mapping the P10 (Conservative) to P90 (Safety Stock) confidence intervals.

![Streamlit Executive Dashboard](images/image1.png)
![Streamlit Executive Dashboard 2](images/image2.png)
### 2. The Inference Microservice (FastAPI)
A production-ready REST API that loads serialized `.txt` model artifacts into memory and serves sub-second, risk-aware inventory forecasts to downstream supply chain software.

```json
// Example POST /predict Response
{
  "store_id": "CA_1",
  "item_id": "FOODS_3_822",
  "conservative_estimate": 10,
  "expected_sales": 14,
  "safety_stock_max": 18
}

```

---

## 📂 Repository Structure

```text
RetailPulse/
│
├── data/                   # (Ignored in Git) Raw data, Parquet files, and outputs
├── images/                 # Architecture diagrams and UI screenshots
│
├── src/
│   ├── api/                
│   │   └── app.py                  # FastAPI inference microservice
│   ├── app/                
│   │   └── dashboard.py            # Streamlit BI UI
│   ├── etl/                
│   │   ├── transform_final.py      # Polars data aggregation
│   │   └── validate_data.py        # Automated data quality contracts
│   ├── features/           
│   │   └── create_features.py      # Lags, rolling windows, trigonometric time
│   └── models/             
│       ├── train_lgbm.py           # Baseline LightGBM point-estimate training
│       ├── train_advanced.py       # LightGBM Quantile Regression + MLflow
│       ├── evaluate_business.py    # ROI Financial Simulator
│       └── explain_shap.py         # SHAP value generation
│
├── README.md
└── pyproject.toml          # Environment dependencies (uv)

```

---

## 🚀 Quick Start Guide

**1. Clone the repository and install dependencies:**

```bash
git clone [https://github.com/yourusername/RetailPulse.git](https://github.com/yourusername/RetailPulse.git)
cd RetailPulse
uv sync

```

**2. Generate Features & Validate Data Quality:**

```bash
uv run python src/features/create_features.py
uv run python src/etl/validate_data.py

```

**3. Train the Models:**

```bash
# Train the baseline point-estimate model
uv run python src/models/train_lgbm.py

# Train the advanced probabilistic models (P10, P50, P90) with MLflow tracking
uv run python src/models/train_advanced.py

```

**4. Run Analytics & Explainability:**

```bash
# Evaluate Business ROI
uv run python src/models/evaluate_business.py

# Generate SHAP Explainability Plots
uv run python src/models/explain_shap.py

```

**5. Launch the Production Interfaces:**

```bash
# Start the FastAPI Microservice
uv run uvicorn src.api.app:app --reload

# Start the Streamlit Executive Dashboard
uv run streamlit run src/app/dashboard.py

```

---

**Author:** Atharva Pargaonkar