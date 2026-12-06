# One-Page Project Report: Electricity Consumption Prediction System

**Course:** Machine Learning Fundamentals (B.Tech CSE, Semester III)  
**Case Study:** Case Study No. 189 | Module: Supervised Learning – Regression (CO5)  
**Deliverable:** End-to-End Regression Pipeline & Deployed Streamlit Application

---

## 1. Problem Statement & Objective

Residential electricity providers need accurate monthly consumption forecasts to help households budget energy expenses and to plan peak grid capacity. This project builds a supervised regression system that estimates a household's monthly electricity consumption (in kWh) from five inputs: **previous month's usage**, **household size**, **average ambient temperature**, **major appliance count**, and **season**.

## 2. Dataset & Preprocessing Pipeline

A realistic synthetic dataset of **1,000 residential records** was generated (`src/generate_dataset.py`, fixed seed `42`) incorporating seasonal temperature distributions, household appliance baselines, non-linear summer cooling surges above 28 °C, winter heating loads below 18 °C, and 15 realistic missing entries (`temperature_c`: 8, `previous_usage_kwh`: 7).

To prevent **data leakage**, the data was split **80:20** (`800` training / `200` test records) before fitting any transformers. All preprocessing was encapsulated inside a Scikit-Learn `ColumnTransformer` + `Pipeline`:
- **Numeric features** (`household_size`, `previous_usage_kwh`, `temperature_c`, `appliance_count`): `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
- **Categorical feature** (`season`): `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.

## 3. Model Comparison & Selection Justification

Three regression algorithms were trained using 5-fold Cross-Validation (`GridSearchCV` for tree hyperparameters) and evaluated on the held-out 20% test set:

| Model | CV MAE (kWh) | CV RMSE (kWh) | CV R² | Test MAE (kWh) | Test RMSE (kWh) | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 28.20 | 37.36 | 0.9397 | 29.02 | 40.09 | 0.9445 |
| Decision Tree Regressor (Tuned) | 30.48 | 39.64 | 0.9323 | 28.18 | 35.40 | 0.9567 |
| **Random Forest Regressor (Tuned)** | **21.61** | **28.89** | **0.9639** | **22.70** | **28.84** | **0.9713** |

**Justification:** Linear Regression assumes a strictly linear relationship and underfits non-linear summer AC load spikes (Test RMSE `40.09 kWh`). A single Decision Tree captures non-linearity (`35.40 kWh`) but exhibits higher variance across folds. **Random Forest Regressor** (ensemble of 250 trees, `max_depth=12`, `min_samples_leaf=2`) reduces variance while preserving non-linear interactions, achieving the lowest Test MAE (**22.70 kWh**), lowest Test RMSE (**28.84 kWh**), and highest Test R² (**0.9713**).

## 4. Feature Analysis & Importance of Prediction Error

Permutation importance on the test set identified **Previous Usage (59.46%)** and **Ambient Temperature (30.48%)** as the primary drivers of consumption, followed by **Appliance Count (6.10%)**, **Season (2.68%)**, and **Household Size (1.28%)** (whose effect is partly captured through previous usage and appliance count).

Minimizing prediction error is operationally critical: **under-prediction** causes unexpected utility bills for households and peak-load shortages for providers, while **over-prediction** inflates household budgets and wastes grid reserve capacity. Tracking **RMSE** alongside **MAE** ensures large heatwave-driven errors are penalized heavily.

## 5. Serialization & Deployment Process

The winning Scikit-Learn `Pipeline` (preprocessing + Random Forest model) was serialized as a single artifact (`models/electricity_consumption_pipeline.joblib`) using **Joblib** so inference applies the exact same imputation, scaling, and encoding transformations. A **Streamlit** web application (`app.py`) loads this pipeline to provide real-time kWh predictions, approximate INR bill ranges, usage deltas, tailored energy-saving tips, and interactive model/feature diagnostics. The repository (`app.py`, `models/`, `requirements.txt`, `README.md`) is structured for one-click deployment on **Streamlit Community Cloud**.
