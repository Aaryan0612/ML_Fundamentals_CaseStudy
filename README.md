# Electricity Consumption Prediction System (Case Study No. 189)

An end-to-end **Supervised Machine Learning (Regression)** system that predicts monthly residential electricity consumption (in kWh) from household size, previous month's usage, ambient temperature, active appliance count, and season.

Built for **B.Tech CSE Semester III — Machine Learning Fundamentals (CO5)** and hosted live on **Railway** at [electricity-predictor-production.up.railway.app](https://electricity-predictor-production.up.railway.app).

---

## Project Structure

```text
Electricity_Consumption_Prediction/
├── app.py                                              # Interactive Streamlit web application
├── requirements.txt                                    # Tested deployment dependencies
├── README.md                                           # Synchronized project documentation
├── data/
│   └── electricity_consumption.csv                     # 1,000-record synthetic dataset (seed=42)
├── src/
│   ├── generate_dataset.py                             # Reproducible synthetic dataset generator
│   └── train_models.py                                 # Nested CV training, evaluation & plots
├── models/
│   ├── electricity_consumption_pipeline.joblib         # Serialized winning Pipeline (compress=3)
│   └── model_metadata.json                             # Ground-truth metrics, config & versions
├── notebooks/
│   ├── electricity_consumption_prediction.ipynb        # Executed 4-model case study notebook
│   └── ml_fundamentals_syllabus_companion.ipynb        # Executed Sem III syllabus companion (Modules I–IX)
├── tests/
│   └── test_pipeline.py                                # Automated pytest verification suite
├── graphs/                                             # Generated EDA & evaluation visualizations
├── screenshots/                                        # Verified live Streamlit app screenshots
└── docs/
    ├── Short_Report.md                                 # Synchronized one-page report source
    └── Case_Study_189_One_Page_Report.pdf              # Strictly one-page formatted PDF report
```

---

## Dataset & Preprocessing Summary

- **Records:** `1,000` synthetic residential household records (`800` training / `200` untouched test, 80:20 split, `random_state=42`).
- **Synthetic Data Disclaimer:** The dataset is generated via `src/generate_dataset.py` using physical and seasonal modeling rules (non-linear cooling surges above 28 °C and winter heating loads below 18 °C). Evaluation metrics reflect performance on this synthetic distribution and **do not establish real-world utility forecasting accuracy**.
- **Features:**
  - `household_size`: Number of residents (1–8; mean `3.96`)
  - `previous_usage_kwh`: Prior month's usage in kWh (range `92.5–827.9`; mean `392.15`)
  - `temperature_c`: Average ambient temperature in °C (range `10.3–44.0`; mean `27.33`)
  - `appliance_count`: Number of active major appliances (2–18; mean `8.28`)
  - `season`: Categorical (`Summer`: 308, `Winter`: 258, `Monsoon`: 237, `Spring`: 197)
- **Target:** `electricity_consumption_kwh` (mean `440.97 kWh`, median `418.30 kWh`, std `156.49 kWh`, range `103.2–998.9 kWh`; `0` missing values).
- **Leakage-Free Preprocessing (`ColumnTransformer` + `Pipeline`):**
  - Numeric features: median `SimpleImputer` → `StandardScaler` (with `PolynomialFeatures(degree=2, include_bias=False)` applied inside the numeric branch prior to scaling for Polynomial Ridge).
  - Categorical feature (`season`): most-frequent `SimpleImputer` → `OneHotEncoder(handle_unknown="ignore")`.
  - Handles the `15` missing input values (`temperature_c`: 8, `previous_usage_kwh`: 7) strictly within CV folds with zero test leakage.

---

## Nested Cross-Validation & Four-Model Comparison

To prevent hyperparameter selection bias and test-set leakage, all four candidates were evaluated via **Nested Cross-Validation** (`5` outer folds × `5` inner `GridSearchCV` folds) on the `800`-record training split. The winning model was selected strictly by **lowest mean outer CV RMSE** before evaluating once on the untouched `200`-record test set.

| Model | Outer CV MAE | Outer CV RMSE (± Std) | Outer CV R² | Test MAE (kWh) | Test RMSE (kWh) | Test R² | Tuned Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Linear Regression | 28.20 | 37.36 ± 1.95 | 0.9397 | 29.02 | 40.09 | 0.9445 | Default |
| **Polynomial Regression (Degree 2, Ridge)** | **17.09** | **22.79 ± 2.08** | **0.9776** | **16.88** | **21.57** | **0.9839** | `alpha=0.1` |
| Decision Tree Regressor | 30.53 | 39.67 ± 3.96 | 0.9322 | 27.13 | 34.78 | 0.9582 | `max_depth=10, min_samples_leaf=2, min_samples_split=5` |
| Random Forest Regressor | 21.62 | 28.93 ± 3.65 | 0.9638 | 22.70 | 28.84 | 0.9713 | `n_estimators=250, max_depth=None, min_samples_leaf=1` |

**Why Polynomial Regression (Degree 2, Ridge) Won:**
- Reduces Outer CV RMSE by **39.0%** (`37.36` → `22.79 kWh`) and Test RMSE by **46.2%** (`40.09` → `21.57 kWh`) compared to Linear Regression.
- Captures smooth quadratic thermal surges (`temperature_c²`) and interaction effects (`temperature_c × appliance_count`, `temperature_c × household_size`) directly, while `Ridge` L2 regularization (`alpha=0.1`) controls multicollinearity.
- Outperforms Decision Tree and Random Forest ensembles, which approximate smooth continuous curves using rectangular step regions.

![Four-Model Comparison](graphs/04_model_comparison.png)

---

## Feature Importance & Error Analysis

Held-out test permutation importance (20 repeats, scoring by RMSE increase when shuffled):

| Rank | Feature | Test RMSE Increase (kWh) | Relative Importance (%) |
| :---: | :--- | :---: | :---: |
| 1 | Ambient Temperature (°C) | +81.63 | 33.13% |
| 2 | Previous Usage (kWh) | +58.84 | 23.88% |
| 3 | Appliance Count | +57.29 | 23.25% |
| 4 | Household Size | +33.32 | 13.52% |
| 5 | Season | +15.30 | 6.21% |

**Why Prediction Errors Matter:** Under-prediction exposes households to unexpected bills and causes utilities to under-provision peak grid demand during heatwaves, while over-prediction inflates monthly budgets and reserves excess capacity. Tracking **RMSE** alongside **MAE** penalizes large heatwave errors heavily.

![Permutation Feature Importance](graphs/07_feature_importance.png)

---

## Live Application Evidence (`screenshots/`)

Captured from the refreshed **WattWise** Streamlit interface (configured via `.streamlit/config.toml` and hosted live at [electricity-predictor-production.up.railway.app](https://electricity-predictor-production.up.railway.app)):

### 1. Household Scenario Presets, Forecast & What-If Analysis (`Forecast details`)
![WattWise Forecast and What-If Demo](screenshots/01_prediction_summer_demo.png)

### 2. Four-Model Nested CV & Held-Out Test Comparison (`Model evaluation`)
![WattWise Model Evaluation Tab](screenshots/02_model_comparison_tab.png)

### 3. Permutation Importance, Correlations & Error Diagnostics (`Consumption drivers`)
![WattWise Consumption Drivers Tab](screenshots/03_feature_error_analysis_tab.png)

---

## Notebooks & Automated Testing

- **Main Case Study Notebook:** [notebooks/electricity_consumption_prediction.ipynb](notebooks/electricity_consumption_prediction.ipynb) — complete executed workflow with inline plots, nested CV, 4-model comparison, Joblib export, and inference verification.
- **Semester III Syllabus Companion:** [notebooks/ml_fundamentals_syllabus_companion.ipynb](notebooks/ml_fundamentals_syllabus_companion.ipynb) — standalone beginner-friendly guide covering Modules I–IX (NumPy/Pandas/Matplotlib, Preprocessing, Regression vs. Classification, Cross-Validation & Confusion Matrices, K-Means/Hierarchical Clustering, PCA/Bagging/Boosting, Perceptron/MLPClassifier, Joblib & Deployment) with runnable Scikit-Learn demos, exercises, and viva Q&As.
- **Automated Test Suite:** `tests/test_pipeline.py` (`10` passing tests verified via `pytest -v`).

---

## Running Locally

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install runtime dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate dataset & retrain models
python src/generate_dataset.py
python src/train_models.py

# 4. Run automated tests (requires pytest)
pytest -v

# 5. Launch the Streamlit application
streamlit run app.py
```

---

## Live Deployment (Railway)

- **Live URL:** [https://electricity-predictor-production.up.railway.app](https://electricity-predictor-production.up.railway.app)
- **Healthcheck:** `/_stcore/health`

### Deploying to Streamlit Community Cloud (Alternative)

1. Push the repository to GitHub (`main` branch).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New app**, select the repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy** — Streamlit Cloud installs `requirements.txt` and serves the pre-trained `models/electricity_consumption_pipeline.joblib` artifact (with exact architecture/hyperparameter fallback from `models/model_metadata.json` if needed).


---

## Full Academic Project Report

The detailed report covers the problem definition, data dictionary, dataset profile, exploratory analysis, preprocessing, nested cross-validation, regression theory, metric interpretation, four-model results, permutation importance, application architecture, verification, limitations and references.

- **Full report source (Markdown):** [docs/Project_Report.md](docs/Project_Report.md)
- **Short technical summary:** [docs/Short_Report.md](docs/Short_Report.md)
- **Existing one-page PDF summary:** [docs/Case_Study_189_One_Page_Report.pdf](docs/Case_Study_189_One_Page_Report.pdf)

## Streamlit Interface Refresh (WattWise)

The Streamlit interface uses the **WattWise** energy-analytics layout configured in `.streamlit/config.toml` (light palette with `#087E78` primary accent and `#F5F8F7` surface background):
- **Household Scenario Presets & Inputs:** Inline cards (`Apartment`, `Family home`, `Large household`) plus five live household/weather controls and an optional local tariff override.
- **Forecast Summary & What-If Analysis:** Prominent monthly kWh forecast card, KPI strip (change vs. prior month, daily average, illustrative bill range), tailored observations, and single-factor counterfactuals evaluated by the selected pipeline.
- **Model Evaluation & Consumption Drivers:** Dedicated tabs for four-model nested CV vs. test metrics, actual-vs-predicted scatter, permutation importance, correlation matrix, and residual diagnostics.
- **Screenshots:** All three images in `screenshots/` have been recaptured from the updated WattWise interface.
