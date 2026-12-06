> This file is the concise, one-page technical summary. The detailed academic report, with expanded methodology, equations, data analysis, charts, evaluation, limitations and references, is maintained separately at [Project_Report.md](Project_Report.md).

# One-Page Project Report: Electricity Consumption Prediction System

**Course:** Machine Learning Fundamentals (B.Tech CSE, Semester III)  
**Case Study:** Case Study No. 189 | Module: Supervised Learning – Regression (CO5)  
**Deliverable:** End-to-End Regression Pipeline, Automated Tests & Streamlit Application

---

## 1. Problem Statement & Synthetic Dataset Design

Accurate monthly residential electricity forecasting (kWh) supports household utility budgeting and grid peak-capacity planning. This system predicts `electricity_consumption_kwh` (mean `440.97 kWh`, median `418.30 kWh`, range `103.2–998.9 kWh`) from five inputs: `household_size`, `previous_usage_kwh`, `temperature_c`, `appliance_count`, and `season`.

The **1,000-record dataset** (`src/generate_dataset.py`, fixed seed `42`) is **synthetically generated** using physical and seasonal modeling rules (non-linear AC cooling surges above 28 °C, winter heating loads below 18 °C, and `15` missing input values: `temperature_c`: 8, `previous_usage_kwh`: 7; `0` missing target values). *Disclaimer: Metrics reflect performance on this synthetic benchmark and do not establish real-world utility meter forecasting accuracy.*

## 2. Leakage-Free Preprocessing & Nested Cross-Validation

To prevent data leakage, an **80:20 train/test split** (`800` training / `200` untouched test records, `random_state=42`) was performed before fitting any transformer. All preprocessing is encapsulated inside a Scikit-Learn `ColumnTransformer` + `Pipeline`:
- **Numeric features** (`household_size`, `previous_usage_kwh`, `temperature_c`, `appliance_count`): median `SimpleImputer` followed by `StandardScaler` (with `PolynomialFeatures(degree=2, include_bias=False)` inside the numeric branch prior to scaling for Polynomial Ridge).
- **Categorical feature** (`season`): most-frequent `SimpleImputer` followed by `OneHotEncoder(handle_unknown="ignore")`.

Model selection used **Nested Cross-Validation** (`5`-fold outer CV × `5`-fold inner `GridSearchCV`) strictly on the 800-row training split, choosing the winner by **lowest mean outer CV RMSE** without touching the test set. Final models were then tuned on the full training set and evaluated once on the untouched test set.

## 3. Four-Model Comparison & Selection Justification

| Model | Outer CV MAE | Outer CV RMSE (± Std) | Outer CV R² | Test MAE (kWh) | Test RMSE (kWh) | Test R² | Tuned Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Linear Regression | 28.20 | 37.36 ± 1.95 | 0.9397 | 29.02 | 40.09 | 0.9445 | Default |
| **Polynomial Regression (Degree 2, Ridge)** | **17.09** | **22.79 ± 2.08** | **0.9776** | **16.88** | **21.57** | **0.9839** | `alpha=0.1` |
| Decision Tree Regressor | 30.53 | 39.67 ± 3.96 | 0.9322 | 27.13 | 34.78 | 0.9582 | `max_depth=10, min_samples_leaf=2, min_samples_split=5` |
| Random Forest Regressor | 21.62 | 28.93 ± 3.65 | 0.9638 | 22.70 | 28.84 | 0.9713 | `n_estimators=250, max_depth=None, min_samples_leaf=1` |

**Justification:** **Polynomial Regression (Degree 2, Ridge)** (`alpha=0.1`) won with the lowest Outer CV RMSE (`22.79 kWh`) and achieved Test MAE `16.88 kWh`, Test RMSE `21.57 kWh`, and Test R² `0.9839`. It cuts Outer CV RMSE by **39.0%** and Test RMSE by **46.2%** versus Linear Regression by modeling smooth quadratic thermal surges (`temperature_c²`) and `temperature_c × appliance_count` interactions while controlling multicollinearity with L2 regularization, outperforming step-wise tree approximations.

## 4. Permutation Feature Importance & Error Significance

Held-out test permutation importance ranks the features as: **Ambient Temperature (°C)** (`33.13%`, `+81.63 kWh`), **Previous Usage (kWh)** (`23.88%`, `+58.84 kWh`), **Appliance Count** (`23.25%`, `+57.29 kWh`), **Household Size** (`13.52%`, `+33.32 kWh`), and **Season** (`6.21%`, `+15.30 kWh`).

Minimizing prediction error is operationally critical: **under-prediction** leaves households with unexpected bills and utilities short of peak capacity, whereas **over-prediction** inflates household budgets and wastes reserve generation. Tracking **RMSE** alongside **MAE** penalizes large summer heatwave errors heavily.

## 5. Serialization, Verification & Deployment

The winning Scikit-Learn `Pipeline` is serialized with Joblib (`models/electricity_consumption_pipeline.joblib`, `compress=3`, `0.002 MB`) alongside synchronized `models/model_metadata.json`, verified via an automated `pytest` suite (`tests/test_pipeline.py`), and served through `app.py` with one-click demo presets, live what-if sensitivity analysis, illustrative/custom tariff bill estimation, and dynamic four-model analytics ready for **Streamlit Community Cloud**.
