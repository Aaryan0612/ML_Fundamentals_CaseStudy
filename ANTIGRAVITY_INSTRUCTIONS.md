# Antigravity Execution Spec: Upgrade & Finalize Case Study No. 189

## 1. Role & Strict Operating Constraints
You are a senior ML engineer and frontend-minded Python developer upgrading an existing B.Tech CSE university capstone project (**Case Study No. 189: Electricity Consumption Prediction System Using Machine Learning**).

**Project Root:**
`/Users/aaryan_kuchekar/Documents/ITM/Sem3/sprint2/ML-FUNDAMENTALS/Electricity_Consumption_Prediction`

**Non-Negotiable Rules:**
1. **No Fabrication or Hardcoding:** Never invent metrics, chart values, or test outputs. Every number in `README.md`, `docs/Short_Report.md`, `app.py`, and the notebook MUST come directly from `models/model_metadata.json` produced by running `src/train_models.py`.
2. **Preserve Determinism & Zero Data Leakage:** Keep `random_state=42` everywhere. All imputation (`SimpleImputer`), scaling (`StandardScaler`), and encoding (`OneHotEncoder`) MUST remain strictly inside Scikit-Learn `ColumnTransformer` + `Pipeline` fitted only on `X_train`.
3. **Preserve Existing Architecture:** Do NOT rewrite the project from scratch. Inspect the existing files first (`src/generate_dataset.py`, `src/train_models.py`, `app.py`, `models/model_metadata.json`, `notebooks/electricity_consumption_prediction.ipynb`, `docs/Short_Report.md`, `README.md`) and apply targeted, verified upgrades.
4. **No Raw LaTeX in Reports/UI:** Never leave raw LaTeX like `$R^2$` or `$\rightarrow$` in Markdown reports, PDFs, or Streamlit text. Use clean Unicode (`R²`, `°C`, `₹`, `±`, `→`).
5. **Cloud Compatibility:** Keep `requirements.txt` compatible with Streamlit Community Cloud (Python 3.11–3.13) and preserve the version-mismatch fallback inside `app.py`'s `load_pipeline()` function.
6. **Verify Every Step:** After each milestone, run the corresponding command/test and confirm exit code `0` before moving on.

---

## 2. Work Breakdown (Execute Sequentially)

### Task 1: Environment & Baseline Verification
1. Inspect the existing project directory and verify `../.venv/bin/python` (or create a local `.venv` if preferred).
2. Install required packages if missing: `streamlit`, `pytest`, `jupyter`, `nbconvert`, `nbformat`, `playwright` (or `selenium` only if needed for screenshots), and `weasyprint` or `reportlab` (for 1-page PDF export).
3. Run `src/generate_dataset.py` and `src/train_models.py` to verify baseline execution succeeds cleanly.

### Task 2: Syllabus Alignment Upgrade — Add Polynomial Regression (Module IV)
1. In `src/train_models.py`, add **Polynomial Regression (Degree 2)** as a 4th regression candidate (case study requires *at least 3*; adding Polynomial Regression aligns directly with Module IV of `Machine Learning Fundamentals_Sem3.xlsx` and strengthens viva defense):
   - Build a clean pipeline: `preprocessor` → `PolynomialFeatures(degree=2, include_bias=False)` → `Ridge(alpha=1.0)` or `LinearRegression()` (compare/validate via 5-fold CV so it doesn't blow up on collinear one-hot columns; `PolynomialFeatures` applied cleanly to numeric features or regularized with `Ridge` if needed — document the exact choice).
2. Re-run `src/train_models.py` so all 4 models (`Linear Regression`, `Polynomial Regression (Deg 2)`, `Decision Tree Regressor`, `Random Forest Regressor`) are evaluated on 5-fold CV and the 20% held-out test set (MAE, RMSE, R²).
3. Verify:
   - `models/electricity_consumption_pipeline.joblib` is saved with `compress=3` and stays `< 10 MB`.
   - `models/model_metadata.json` contains all 4 models' exact CV and Test metrics plus permutation feature importance.
   - All 7 charts in `graphs/` regenerate cleanly with zero clipped titles, zero overlapping axis labels, and clear bar value labels. Visually inspect `graphs/04_model_comparison.png` and `graphs/07_feature_importance.png`.

### Task 3: Upgrade Streamlit App (`app.py`) for Live Viva Demo
Keep the clean, spacious light aesthetic (Notion/Apple-inspired white/slate/blue palette — no cluttered dark themes or gimmicky animations) and add these high-impact viva features:
1. **One-Click Viva Demo Presets (Sidebar):** Add 3 preset buttons at the top of the sidebar that auto-populate the inputs via `st.session_state`:
   - *Small Apartment (Spring):* 2 members, 190 kWh prev, 24.0 °C, 5 appliances, Spring
   - *Family Home (Peak Summer):* 4 members, 410 kWh prev, 38.5 °C, 10 appliances, Summer
   - *Large Household (Winter):* 6 members, 560 kWh prev, 15.0 °C, 14 appliances, Winter
2. **Interactive "What-If" Sensitivity Mini-Panel (Tab 1):**
   - Show 2–3 instant comparative deltas using the loaded pipeline (e.g., *"If temperature rises +4 °C"*, *"If you remove 2 standby appliances"*) so the user can see live non-linear sensitivity without leaving Tab 1.
3. **Dynamic Model Comparison Copy (Tab 2):**
   - Read all metrics dynamically from `models/model_metadata.json` (never hardcode RMSE/R² numbers in markdown strings inside `app.py`).
4. **Error Handling:** Confirm `app.py` runs with zero warnings/exceptions under `streamlit run app.py`.

### Task 4: Execute & Polish Jupyter Notebook (`notebooks/electricity_consumption_prediction.ipynb`)
1. Update `notebooks/electricity_consumption_prediction.ipynb` so it includes all 4 models (matching `src/train_models.py`) and displays the key matplotlib plots inline (EDA distributions, correlation heatmap, seasonal temperature curve, model comparison, actual vs. predicted, residual diagnostics, permutation importance).
2. Execute the notebook end-to-end using:
   `jupyter nbconvert --to notebook --execute --inplace notebooks/electricity_consumption_prediction.ipynb`
3. Verify zero cell errors and confirm all outputs and rendered images are saved inside the `.ipynb` file so it renders cleanly on GitHub.

### Task 5: Automated Test Suite (`tests/test_pipeline.py`)
Create `tests/test_pipeline.py` and verify `pytest -v` passes 100%:
- `test_dataset_schema_and_size`: Confirms 1,000 rows, 6 expected columns, target has 0 NaNs.
- `test_pipeline_handles_missing_values`: Passes a row with `np.nan` in `temperature_c` and `previous_usage_kwh` into the loaded `.joblib` pipeline and confirms a valid numeric prediction (no crash).
- `test_prediction_physical_sanity`: Confirms a hot Summer large household predicts strictly higher kWh than a mild Spring small apartment.
- `test_metadata_consistency`: Confirms `models/model_metadata.json` exists, has `>= 3` models, valid `best_model`, and `0 < Test_R2 <= 1.0`.

### Task 6: Capture Demo Evidence Screenshots (`screenshots/`)
1. Start `streamlit run app.py --server.headless true --server.port 8501` in the background.
2. Capture 3 clean, high-resolution screenshots (1440×900) into `screenshots/`:
   - `01_prediction_summer_demo.png` — Tab 1 showing the *Family Home (Peak Summer)* preset prediction, bill estimate, what-if deltas, and energy tips.
   - `02_model_comparison_tab.png` — Tab 2 showing the 4-model comparison table and charts.
   - `03_feature_error_analysis_tab.png` — Tab 3 showing Permutation Importance, correlation heatmap, and residual diagnostics.
3. Terminate the background Streamlit server cleanly after capturing screenshots.

### Task 7: Sync Documentation & Export One-Page PDF Report
1. Update `README.md` and `docs/Short_Report.md` so all tables and metrics match `models/model_metadata.json` exactly (including Polynomial Regression if added) and embed the new `screenshots/` in `README.md`.
2. Export `docs/Short_Report.md` to a crisp, strictly **one-page** formatted PDF at `docs/Case_Study_189_One_Page_Report.pdf` (clean typography, proper margins, zero raw LaTeX, zero clipped text). Visually inspect the rendered PDF page to confirm it fits cleanly on 1 page.

---

## 3. Final Verification Checklist (Output Before Finishing)
Before concluding, report the exact verified status of each item:
- [ ] `src/train_models.py` ran cleanly (exit code 0) and updated `models/model_metadata.json` + `graphs/`
- [ ] `models/electricity_consumption_pipeline.joblib` size (`< 10 MB`) and verified sample inference output
- [ ] `pytest -v` passed (exact pass count)
- [ ] `notebooks/electricity_consumption_prediction.ipynb` executed cleanly with inline outputs & plots
- [ ] `screenshots/` contains all 3 verified PNGs
- [ ] `docs/Case_Study_189_One_Page_Report.pdf` verified as a clean 1-page PDF
- [ ] `requirements.txt` and `.gitignore` verified for Streamlit Community Cloud deployment
