# Graph Report - Electricity_Consumption_Prediction  (2026-12-07)

## Corpus Check
- Corpus is ~11,770 words - fits in a single context window. You may not need a graph.

## Summary
- 287 nodes · 452 edges · 15 communities
- Extraction: 87% EXTRACTED · 13% INFERRED · 0% AMBIGUOUS · INFERRED: 61 edges (avg confidence: 0.93)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Streamlit Web Application
- Project Reports & Methodology
- Training Pipeline & ML Libraries
- Consumption Drivers UI Tab
- Project Execution Specification
- WattWise Forecast & Presets UI
- Model Architecture & CV Specs
- Model Evaluation UI Tab
- EDA Feature Distributions
- Four-Model Benchmark Metrics
- Feature Correlation Matrix
- Seasonal Thermal Non-Linearity
- Residual Error Diagnostics
- Permutation Feature Importance
- Actual vs Predicted Parity

## God Nodes (most connected - your core abstractions)
1. `Project Report: Electricity Consumption Prediction System` - 18 edges
2. `Electricity Consumption Prediction System (Case Study No. 189)` - 12 edges
3. `main()` - 10 edges
4. `Antigravity Execution Spec: Upgrade & Finalize Case Study No. 189` - 10 edges
5. `Feature Correlation Matrix Heatmap` - 9 edges
6. `Four-Model Comparison: Nested Outer 5-Fold CV vs. Untouched Held-Out Test Set` - 9 edges
7. `save_evaluation_charts()` - 8 edges
8. `requirements.txt Runtime Dependencies` - 8 edges
9. `Non-Linear Temperature Impact on Consumption Scatter Plot` - 8 edges
10. `Model Evaluation Tab (Model Benchmark)` - 8 edges

## Surprising Connections (you probably didn't know these)
- `Case Study 189 One-Page Report (PDF)` --semantically_similar_to--> `One-Page Project Report: Electricity Consumption Prediction System`  [INFERRED] [semantically similar]
  docs/Case_Study_189_One_Page_Report.pdf → docs/Short_Report.md
- `Leakage-Free Preprocessing & Nested Cross-Validation Methodology` --semantically_similar_to--> `Leakage-Free Preprocessing & Nested Cross-Validation`  [INFERRED] [semantically similar]
  docs/Case_Study_189_One_Page_Report.pdf → docs/Short_Report.md
- `Four-Model Evaluation & Polynomial Ridge Selection (alpha=0.1)` --semantically_similar_to--> `Selected Model: Polynomial Regression (Degree 2, Ridge, alpha=0.1)`  [INFERRED] [semantically similar]
  docs/Case_Study_189_One_Page_Report.pdf → docs/Short_Report.md
- `Permutation Feature Importance & Operational Error Significance` --semantically_similar_to--> `Permutation Feature Importance & Operational Error Rationale`  [INFERRED] [semantically similar]
  docs/Case_Study_189_One_Page_Report.pdf → docs/Short_Report.md
- `Serialization, Automated Testing & Streamlit Application` --semantically_similar_to--> `Joblib Serialization, Pytest Verification & Streamlit Deployment`  [INFERRED] [semantically similar]
  docs/Case_Study_189_One_Page_Report.pdf → docs/Short_Report.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **EDA Feature and Target Variable Suite (N = 1,000)** — graphs_01_eda_distributions_electricity_consumption, graphs_01_eda_distributions_previous_month_usage, graphs_01_eda_distributions_ambient_temperature, graphs_01_eda_distributions_household_size, graphs_01_eda_distributions_appliance_count, graphs_01_eda_distributions_records_by_season [EXTRACTED 1.00]
- **Complete Seasonal Partition of 1,000 Records** — graphs_01_eda_distributions_season_summer, graphs_01_eda_distributions_season_winter, graphs_01_eda_distributions_season_monsoon, graphs_01_eda_distributions_season_spring [EXTRACTED 1.00]
- **Strongly Correlated Household Feature Cluster (r = 0.76 to 0.90)** — graphs_02_correlation_heatmap_household_size, graphs_02_correlation_heatmap_previous_usage, graphs_02_correlation_heatmap_appliance_count [EXTRACTED 1.00]
- **Feature Correlation Matrix Variables** — graphs_02_correlation_heatmap_household_size, graphs_02_correlation_heatmap_previous_usage, graphs_02_correlation_heatmap_temperature_c, graphs_02_correlation_heatmap_appliance_count, graphs_02_correlation_heatmap_consumption_kwh [EXTRACTED 1.00]
- **Seasonal Regimes Forming Non-Linear Temperature-Consumption Curve** — graphs_03_seasonal_consumption_summer_season, graphs_03_seasonal_consumption_winter_season, graphs_03_seasonal_consumption_monsoon_season, graphs_03_seasonal_consumption_spring_season, graphs_03_seasonal_consumption_nonlinear_temp_curve_insight [INFERRED 0.95]
- **Four Evaluated Regression Models** — graphs_04_model_comparison_linear_reg, graphs_04_model_comparison_poly_deg2_ridge, graphs_04_model_comparison_decision_tree, graphs_04_model_comparison_random_forest [EXTRACTED 1.00]
- **Three Model Evaluation Metrics (MAE, RMSE, R²)** — graphs_04_model_comparison_mae_metric, graphs_04_model_comparison_rmse_metric, graphs_04_model_comparison_r2_metric [EXTRACTED 1.00]
- **Actual vs Predicted Regression Accuracy Evaluation** — graphs_05_actual_vs_predicted_chart, graphs_05_actual_vs_predicted_polynomial_regression_degree_2, graphs_05_actual_vs_predicted_actual_consumption_kwh, graphs_05_actual_vs_predicted_predicted_consumption_kwh, graphs_05_actual_vs_predicted_perfect_prediction_line, graphs_05_actual_vs_predicted_diagonal_alignment_accuracy [INFERRED 0.95]
- **Polynomial Regression Residual Diagnostics** — graphs_06_residuals_analysis_polynomial_regression_ridge, graphs_06_residuals_analysis_residuals_vs_predicted_plot, graphs_06_residuals_analysis_error_distribution_histogram, graphs_06_residuals_analysis_homoscedasticity, graphs_06_residuals_analysis_zero_centered_error_distribution [INFERRED 0.85]
- **Permutation Importance Feature Ranking: Ambient Temperature (33.1%) > Previous Usage (23.9%) > Appliance Count (23.2%) > Household Size (13.5%) > Season (6.2%)** — graphs_07_feature_importance_permutation_importance, graphs_07_feature_importance_ambient_temperature, graphs_07_feature_importance_previous_usage, graphs_07_feature_importance_appliance_count, graphs_07_feature_importance_household_size, graphs_07_feature_importance_season [EXTRACTED 1.00]
- **Four Regression Approaches Evaluated in Model Benchmark** — screenshots_02_model_comparison_tab_linear_regression_baseline, screenshots_02_model_comparison_tab_polynomial_ridge_model, screenshots_02_model_comparison_tab_decision_tree_regressor, screenshots_02_model_comparison_tab_random_forest_regressor [EXTRACTED 1.00]
- **Model Evaluation Tab Evidence Stack (Table, Grouped Bars, Parity Scatter)** — screenshots_02_model_comparison_tab_nested_cv_protocol, screenshots_02_model_comparison_tab_benchmark_metrics_table, screenshots_02_model_comparison_tab_grouped_bar_comparison_chart, screenshots_02_model_comparison_tab_actual_vs_predicted_scatter [INFERRED 0.95]
- **Consumption Drivers Tab Three-Tier Diagnostic Flow** — screenshots_03_feature_error_analysis_tab_consumption_drivers_tab, screenshots_03_feature_error_analysis_tab_permutation_importance_chart, screenshots_03_feature_error_analysis_tab_correlation_heatmap, screenshots_03_feature_error_analysis_tab_seasonal_and_temp_panel, screenshots_03_feature_error_analysis_tab_error_diagnostics_card [INFERRED 0.95]
- **Five Model Input Features Ranked by Permutation Importance** — screenshots_03_feature_error_analysis_tab_feature_ambient_temperature, screenshots_03_feature_error_analysis_tab_feature_previous_usage, screenshots_03_feature_error_analysis_tab_feature_appliance_count, screenshots_03_feature_error_analysis_tab_feature_household_size, screenshots_03_feature_error_analysis_tab_feature_season [EXTRACTED 1.00]

## Communities (15 total, 0 thin omitted)

### Community 0 - "Streamlit Web Application"
Cohesion: 0.07
Nodes (19): build_selected_pipeline(), dynamic_model_summary(), format_params(), load_metadata(), load_pipeline(), safe_chart(), models/electricity_consumption_pipeline.joblib & model_metadata.json, generate_electricity_dataset() (+11 more)

### Community 1 - "Project Reports & Methodology"
Cohesion: 0.10
Nodes (33): Serialization, Automated Testing & Streamlit Application, Case Study 189 One-Page Report (PDF), Four-Model Evaluation & Polynomial Ridge Selection (alpha=0.1), Leakage-Free Preprocessing & Nested Cross-Validation Methodology, Permutation Feature Importance & Operational Error Significance, Synthetic Dataset Design (1,000 records, seed=42), graphs/04_model_comparison.png, graphs/02_correlation_heatmap.png (+25 more)

### Community 2 - "Training Pipeline & ML Libraries"
Cohesion: 0.09
Nodes (7): build_candidate_specs(), build_preprocessor(), clean_param_names(), collect_library_versions(), main(), save_eda_charts(), save_evaluation_charts()

### Community 3 - "Consumption Drivers UI Tab"
Cohesion: 0.08
Nodes (29): Consumption Drivers Tab (Active View), Feature Correlation Matrix Heatmap, Dataset Transparency Callout Banner, Error Diagnostics Card — Polynomial Regression (Degree 2, Ridge), Ambient Temperature (°C) — 33.1% Impact, Appliance Count — 23.2% Impact, Household Size — 13.5% Impact, Previous Usage (kWh) — 23.9% Impact (+21 more)

### Community 4 - "Project Execution Specification"
Cohesion: 0.09
Nodes (28): Antigravity Execution Spec: Upgrade & Finalize Case Study No. 189, Task 1: Environment & Baseline Verification, Task 3: Upgrade Streamlit App for Live Viva Demo, Task 4: Execute & Polish Jupyter Notebook, Task 5: Automated Test Suite Specification, Task 6: Capture Demo Evidence Screenshots (1440x900), Task 7: Sync Documentation & Export One-Page PDF Report, Final Verification Checklist (+20 more)

### Community 5 - "WattWise Forecast & Presets UI"
Cohesion: 0.17
Nodes (17): Dataset Transparency Callout Banner, Editorial Numbered Sections & Teal-Neutral Palette, Progressive Disclosure via Tabs & Expanders, Transparent Academic & Non-Advisory Framing, Primary vs Secondary Visual Hierarchy, 3-Tab Forecast Analysis Navigation, Dark Teal Hero Banner, 5-Column Household Input Controls Bar (+9 more)

### Community 6 - "Model Architecture & CV Specs"
Cohesion: 0.12
Nodes (15): Machine Learning Fundamentals_Sem3.xlsx, Task 2: Syllabus Alignment — Add Polynomial Regression (Module IV), Dataset Features and Target (electricity_consumption_kwh), Decision Tree Regressor Candidate, graphs/07_feature_importance.png, graphs/04_model_comparison.png, Linear Regression Candidate, Nested Cross-Validation (5x5 Outer/Inner GridSearchCV) (+7 more)

### Community 7 - "Model Evaluation UI Tab"
Cohesion: 0.21
Nodes (15): Actual vs. Predicted Consumption Parity Scatter Plot (y = x Diagonal), Four-Model Regression Benchmark Table (CV & Test MAE, RMSE, R2), Collapsed Configuration & Academic Project Expanders, Dataset Transparency Notice Banner (1,000 Synthetic Records), Decision Tree Regressor (CV RMSE 39.67, Test RMSE 34.78), 02 Forecast Four-Card KPI Summary Strip (644.9 kWh), Visual Model Comparison Grouped Bar Charts (MAE, RMSE, R2: Outer CV vs Held-Out Test), 01 Household Profile Scenario Presets & Feature Sliders (+7 more)

### Community 8 - "EDA Feature Distributions"
Cohesion: 0.21
Nodes (14): Ambient Temperature (°C), Appliance Count, EDA: Feature & Target Distributions Chart (N = 1,000), Electricity Consumption (kWh), Household Size (Members), Right-Skewed Consumption & Lagged Usage Alignment, Seasonal Imbalance Drives Warm Temperature Density, Previous Month Usage (kWh) (+6 more)

### Community 9 - "Four-Model Benchmark Metrics"
Cohesion: 0.44
Nodes (11): Four-Model Comparison: Nested Outer 5-Fold CV vs. Untouched Held-Out Test Set, Decision Tree (CV MAE 30.53, Test MAE 27.13, CV RMSE 39.67, Test RMSE 34.78, CV R² 0.9322, Test R² 0.9582), Untouched Held-Out Test Set (20%), Linear Reg. (CV MAE 28.20, Test MAE 29.02, CV RMSE 37.36, Test RMSE 40.09, CV R² 0.9397, Test R² 0.9445), MAE (kWh) — Lower is Better, Nested Outer 5-Fold CV Evaluation, Poly Deg-2 (Ridge) (CV MAE 17.09, Test MAE 16.88, CV RMSE 22.79, Test RMSE 21.57, CV R² 0.9776, Test R² 0.9839), R² Score — Higher is Better (+3 more)

### Community 10 - "Feature Correlation Matrix"
Cohesion: 0.49
Nodes (10): Appliance Count, Feature Correlation Matrix Heatmap, Consumption (kWh), Household Size, High Inter-Feature Collinearity Among Household Features (r=0.76 to 0.90), Pearson Correlation (r), Previous Usage, Strong Linear Predictors of Consumption (kWh): Previous Usage (r=0.87), Appliance Count (r=0.77), Household Size (r=0.74) (+2 more)

### Community 11 - "Seasonal Thermal Non-Linearity"
Cohesion: 0.44
Nodes (10): Ambient Temperature (°C), Seasonal Consumption & Temperature Impact Chart, Electricity Consumption (kWh), Monsoon Season (~380 kWh Median, 21–34°C), Non-Linear J-Shaped Temperature-Consumption Curve (>30°C Surge), Non-Linear Temperature Impact on Consumption Scatter Plot, Electricity Consumption by Season Boxplot, Spring Season (Lowest ~365 kWh Median, 20–32°C) (+2 more)

### Community 12 - "Residual Error Diagnostics"
Cohesion: 0.33
Nodes (9): Error Diagnostics — Polynomial Regression (Degree 2, Ridge), Distribution of Prediction Errors (Residuals) Histogram, Approximate Homoscedasticity Around Zero, Polynomial Regression (Degree 2, Ridge), Predicted Consumption (kWh), Residual / Prediction Error (Actual - Predicted, kWh), Residuals vs. Predicted Values Scatter Plot, Zero-Centered Unimodal Error Distribution (+1 more)

### Community 13 - "Permutation Feature Importance"
Cohesion: 0.43
Nodes (8): Ambient Temperature (°C) — Rank 1 (33.1%), Appliance Count — Rank 3 (23.2%), Major Factors Driving Electricity Consumption (Permutation Importance) Chart, Electricity Consumption Prediction Accuracy, Household Size — Rank 4 (13.5%), Permutation Feature Importance (Relative Impact on Prediction Accuracy %), Previous Usage (kWh) — Rank 2 (23.9%), Season — Rank 5 (6.2%)

### Community 14 - "Actual vs Predicted Parity"
Cohesion: 0.53
Nodes (6): Actual Consumption (kWh), Actual vs. Predicted Consumption Scatter Plot, High Model Accuracy via Tight y=x Diagonal Alignment, Perfect Prediction Reference Line (y = x), Polynomial Regression (Degree 2) Model, Predicted Consumption (kWh)

## Knowledge Gaps
- **47 isolated node(s):** `Supervised Machine Learning (Regression)`, `Streamlit Community Cloud Deployment`, `Linear Regression Candidate`, `Decision Tree Regressor Candidate`, `Random Forest Regressor Candidate` (+42 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 86 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Project Report: Electricity Consumption Prediction System` connect `Project Reports & Methodology` to `Streamlit Web Application`?**
  _High betweenness centrality (0.091) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `Project Report: Electricity Consumption Prediction System` (e.g. with `Case Study 189 One-Page Report (PDF)` and `One-Page Project Report: Electricity Consumption Prediction System`) actually correct?**
  _`Project Report: Electricity Consumption Prediction System` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Supervised Machine Learning (Regression)`, `Streamlit Community Cloud Deployment`, `Linear Regression Candidate` to the rest of the system?**
  _47 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Streamlit Web Application` be split into smaller, more focused modules?**
  _Cohesion score 0.0726950354609929 - nodes in this community are weakly interconnected._
- **Why does `Electricity Consumption Prediction System (Case Study No. 189)` connect `Project Execution Specification` to `Streamlit Web Application`?**
  _High betweenness centrality (0.054) - this node is a cross-community bridge._
- **Should `Project Reports & Methodology` be split into smaller, more focused modules?**
  _Cohesion score 0.09659090909090909 - nodes in this community are weakly interconnected._
- **Why does `Nested Cross-Validation (5x5 Outer/Inner GridSearchCV)` connect `Model Architecture & CV Specs` to `Training Pipeline & ML Libraries`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._