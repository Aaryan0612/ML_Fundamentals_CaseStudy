# Electricity Consumption Prediction System (Case Study No. 189)

A complete end-to-end **Supervised Machine Learning (Regression)** system that predicts monthly residential electricity consumption (in kWh) based on previous usage, household size, ambient temperature, appliance count, and seasonal conditions.

Built for **B.Tech CSE Semester III — Machine Learning Fundamentals (CO5)** and ready for deployment on **Streamlit Community Cloud**.

---

## Project Structure

```text
Electricity_Consumption_Prediction/
├── app.py                                      # Interactive Streamlit web application
├── requirements.txt                            # Python dependencies for local & cloud deployment
├── README.md                                   # Project documentation
├── data/
│   └── electricity_consumption.csv             # 1,000 residential household records
├── src/
│   ├── generate_dataset.py                     # Reproducible synthetic dataset generator (seed=42)
│   └── train_models.py                         # Leakage-free pipeline training, CV, evaluation & plots
├── models/
│   ├── electricity_consumption_pipeline.joblib # Saved best Scikit-Learn Pipeline (Joblib)
│   └── model_metadata.json                     # Verified metrics & feature importances
├── notebooks/
│   └── electricity_consumption_prediction.ipynb # Full EDA, model comparison & evaluation notebook
├── graphs/                                     # Publication-grade EDA & evaluation plots
└── docs/
    └── Short_Report.md                         # One-page model & deployment summary report
```

---

## Dataset Summary

- **Records:** 1,000 residential households (`800` train / `200` held-out test, 80:20 split)
- **Features:**
  - `household_size`: Number of residents (1–8)
  - `previous_usage_kwh`: Previous month's electricity usage in kWh
  - `temperature_c`: Average ambient temperature in °C (10–44 °C, seasonal distribution)
  - `appliance_count`: Number of active major appliances (2–18)
  - `season`: Categorical (`Summer`, `Monsoon`, `Winter`, `Spring`)
- **Target:** `electricity_consumption_kwh` (mean: `440.97 kWh`, median: `418.30 kWh`, range: `103.2–998.9 kWh`)
- **Missing Values:** 15 realistic missing entries (`temperature_c`: 8, `previous_usage_kwh`: 7) handled inside the Scikit-Learn `Pipeline` via `SimpleImputer(strategy="median")` to prevent data leakage.

---

## Model Comparison (5-Fold CV & Held-Out Test Set)

All three regression models share the same leakage-free `ColumnTransformer` preprocessing pipeline (`SimpleImputer` + `StandardScaler` for numeric features; `SimpleImputer` + `OneHotEncoder` for `season`).

| Model | 5-Fold CV MAE | 5-Fold CV RMSE | 5-Fold CV R² | Test MAE (kWh) | Test RMSE (kWh) | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 28.20 | 37.36 | 0.9397 | 29.02 | 40.09 | 0.9445 |
| Decision Tree Regressor (Tuned) | 30.48 | 39.64 | 0.9323 | 28.18 | 35.40 | 0.9567 |
| **Random Forest Regressor (Tuned)** | **21.61** | **28.89** | **0.9639** | **22.70** | **28.84** | **0.9713** |

**Selected Model:** **Random Forest Regressor** (`n_estimators=250`, `max_depth=12`, `min_samples_leaf=2`)
- Reduces Test RMSE by **28.1%** compared to Linear Regression (`40.09` → `28.84 kWh`) by capturing non-linear cooling surges above 28 °C and temperature × appliance interactions.
- Outperforms a single Decision Tree by averaging 250 trees, reducing prediction variance across folds.

![Model Comparison](graphs/04_model_comparison.png)

---

## Feature Importance (Permutation Importance)

| Rank | Feature | RMSE Increase When Shuffled (kWh) | Relative Importance (%) |
| :---: | :--- | :---: | :---: |
| 1 | Previous Usage (kWh) | +141.52 | 59.46% |
| 2 | Ambient Temperature (°C) | +72.55 | 30.48% |
| 3 | Appliance Count | +14.52 | 6.10% |
| 4 | Season | +6.38 | 2.68% |
| 5 | Household Size | +3.05 | 1.28% |

![Feature Importance](graphs/07_feature_importance.png)

---

## Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate dataset and retrain models
python src/generate_dataset.py
python src/train_models.py

# 3. Launch the Streamlit web app
streamlit run app.py
```

---

## Deploying to Streamlit Community Cloud

1. Push this folder (`Electricity_Consumption_Prediction`) to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy** — Streamlit Cloud will install `requirements.txt` and publish your public URL.
