"""Viva companion for Case Study 189 — explanations grounded in project metadata."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "models" / "model_metadata.json"
GRAPHS = ROOT / "graphs"

st.set_page_config(page_title="WattWise | Viva Guide", page_icon="🎓", layout="wide")
if not META_PATH.exists():
    st.error("model_metadata.json was not found.")
    st.stop()

meta = json.loads(META_PATH.read_text(encoding="utf-8"))
dataset = meta["dataset"]
models = meta["model_comparison"]
best_name = meta["best_model"]
best = next(m for m in models if m["Model"] == best_name)

st.title("🎓 Case Study 189 · Viva Guide")
st.caption("Electricity Consumption Prediction System | Plain-language explanations grounded in the actual project.")

st.info(
    "Selected model: **Polynomial Regression (Degree 2, Ridge)**. "
    "It was selected using the lowest mean outer 5-fold cross-validation RMSE. "
    "The held-out test set was not used for model selection."
)

st.header("1. Which model won, and why?")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Selected model", "Polynomial Ridge")
c2.metric("Test MAE", f'{best["Test_MAE"]:.2f} kWh')
c3.metric("Test RMSE", f'{best["Test_RMSE"]:.2f} kWh')
c4.metric("Test R²", f'{best["Test_R2"]:.4f}')

linear = next(m for m in models if m["Model"] == "Linear Regression")
reduction = (linear["CV_RMSE"] - best["CV_RMSE"]) / linear["CV_RMSE"] * 100
st.markdown(
    f"""
**Why it won:** the selected model had the lowest mean outer CV RMSE:
**{best['CV_RMSE']:.2f} ± {best['CV_RMSE_STD']:.2f} kWh**.  
Linear Regression's outer CV RMSE was **{linear['CV_RMSE']:.2f} kWh**; Polynomial Ridge reduced it by **{reduction:.1f}%** on this synthetic dataset.

Polynomial features let the model represent curved effects and interactions. Ridge discourages unnecessarily large coefficients.
"""
)
st.caption("R² is not a percentage of predictions that are correct. These scores describe performance on the held-out synthetic test set.")

st.subheader("All four models — final test metrics")
table = pd.DataFrame([{
    "Model": m["Model"],
    "Outer CV RMSE (kWh)": f'{m["CV_RMSE"]:.2f} ± {m.get("CV_RMSE_STD", 0):.2f}',
    "Test MAE (kWh)": m["Test_MAE"],
    "Test RMSE (kWh)": m["Test_RMSE"],
    "Test R²": m["Test_R2"],
    "Selected": "🏆 YES" if m["Model"] == best_name else ""
} for m in models])
st.dataframe(table, use_container_width=True, hide_index=True)

p = GRAPHS / "04_model_comparison.png"
if p.exists():
    st.image(str(p), caption="Outer cross-validation and held-out test comparison.", use_container_width=True)

st.header("2. How each algorithm actually works")

with st.expander("A. Linear Regression — one straight-line relationship"):
    st.markdown(
        r"""
**Mental picture:** fit a straight line (or, with several features, a flat hyperplane) that makes squared prediction errors small.

For one input:
\[
\hat y=b_0+b_1x
\]
For several inputs:
\[
\hat y=b_0+w_1x_1+w_2x_2+\cdots+w_px_p
\]

- **Weight / coefficient (w):** how much the prediction changes for a one-unit change in a feature, holding other features fixed.
- **Bias / intercept (b₀):** baseline prediction when all input features are zero.
- These are learned from training data; they are not manually chosen rules.

Training chooses coefficients to minimize:
\[
\sum_i (y_i-\hat y_i)^2
\]

A straight-line model can be too restrictive when the real pattern is curved. That is a possible explanation for weaker results, not proof of underfitting without training scores.
"""
    )

with st.expander("B. Polynomial Regression (Degree 2) — create extra mathematical features", expanded=True):
    st.markdown(
        r"""
**What does “generated degree-2 features” mean?**

It does not generate new households or new target answers. It transforms each numerical input row into additional columns.

With two example inputs x₁ and x₂, degree 2 creates:
\[
x_1,\ x_2,\ x_1^2,\ x_1x_2,\ x_2^2
\]

- x₁² lets the model represent a curve in feature 1.
- x₁x₂ lets the effect of one feature depend on the other.
- x₂² lets feature 2 have a curved effect.

Your project has four numerical features. Degree 2 creates:
- 4 original terms
- 4 squared terms
- 6 pairwise interaction terms

Total: **14 numerical terms**. Season is processed separately through One-Hot Encoding.

The model then learns ordinary coefficients on these expanded columns. It is still linear in its learned coefficients, although predictions can be curved in the original inputs.
"""
    )
    st.markdown("**Why Ridge is attached:** extra features can make coefficients unstable or large. Ridge discourages large coefficients.")
    st.latex(r"Objective = \sum_i(y_i-\hat y_i)^2 + \alpha\sum_j w_j^2")
    st.markdown(
        """
**Ridge:** regression with a squared-coefficient penalty (L2 regularization).  
**Alpha (α):** strength of that penalty. It is not accuracy, not a feature and not the learning rate.
- Smaller alpha → weaker penalty.
- Larger alpha → stronger coefficient shrinking.
- Too large an alpha can oversimplify the model.

Your selected value is **alpha = 0.1**, found through inner cross-validation.
"""
    )

with st.expander("C. Decision Tree Regressor — ask questions and split data"):
    st.markdown(
        r"""
**Mental picture:** a sequence of questions such as “Is temperature above 30°C?” Each answer sends a row down a branch.

During training, the tree tests candidate splits and chooses ones that reduce the squared error / variation within the resulting groups.

For regression, a leaf predicts the **average target value of training rows that landed in that leaf**.

Example: a leaf contains target values 200, 220 and 240 kWh:
\[
(200+220+240)/3=220\text{ kWh}
\]
"""
    )
    st.markdown(
        """
**Your tuned parameters**
- **max_depth = 10:** maximum number of split levels from root to leaf. Deeper trees can learn more detail but may overfit.
- **min_samples_split = 5:** a node needs at least 5 training rows before it is allowed to split.
- **min_samples_leaf = 2:** every resulting leaf must contain at least 2 training rows.
- **random_state = 42:** makes randomized aspects reproducible.

A threshold-based tree generally does not need StandardScaler.
"""
    )

with st.expander("D. Random Forest Regressor — many trees, averaged"):
    st.markdown(
        r"""
**Mental picture:** instead of trusting one decision tree, train many trees with randomness in their training samples and feature choices. Each tree predicts a value; the forest averages those predictions.

Example: five trees predict 200, 220, 210, 230 and 240 kWh:
\[
(200+220+210+230+240)/5=220\text{ kWh}
\]

Trees use bootstrap samples (random samples drawn with replacement). Random Forest implementations can also sample candidate features at each split, depending on the max_features setting. Your project does not explicitly override max_features, so it uses the Scikit-Learn default for your installed version. Averaging trees trained on varied samples can reduce prediction variance.
"""
    )
    st.markdown(
        """
**Your tuned parameters**
- **n_estimators = 250:** build 250 decision trees.
- **max_depth = None:** no explicit maximum depth; other stopping rules still apply.
- **min_samples_leaf = 1:** a leaf may contain one training row.
- **n_jobs = 1:** use one worker for parallel jobs. This controls computation, not prediction logic.
- **random_state = 42:** reproducibility.

**Tree vs Forest:** one tree makes one set of split decisions. A forest averages many trees to make predictions more stable. A forest is not guaranteed to win on every dataset.
"""
    )

st.header("3. MAE, RMSE and R² — worked example")
st.markdown("Actual values: **100, 200, 300**. Predictions: **110, 190, 330**.")
errors = pd.DataFrame({"Actual (y)": [100, 200, 300], "Predicted (ŷ)": [110, 190, 330]})
errors["Residual (y − ŷ)"] = errors["Actual (y)"] - errors["Predicted (ŷ)"]
errors["Absolute error"] = errors["Residual (y − ŷ)"].abs()
errors["Squared error"] = errors["Residual (y − ŷ)"] ** 2
st.dataframe(errors, use_container_width=True, hide_index=True)

mae_demo = errors["Absolute error"].mean()
mse_demo = errors["Squared error"].mean()
rmse_demo = mse_demo ** 0.5
sst_demo = ((errors["Actual (y)"] - errors["Actual (y)"].mean()) ** 2).sum()
r2_demo = 1 - errors["Squared error"].sum() / sst_demo
m1, m2, m3, m4 = st.columns(4)
m1.metric("MAE", f"{mae_demo:.2f}")
m2.metric("MSE", f"{mse_demo:.2f}")
m3.metric("RMSE", f"{rmse_demo:.2f}")
m4.metric("R²", f"{r2_demo:.3f}")

with st.expander("What each metric means"):
    st.markdown(
        r"""
- **Residual:** actual minus predicted. Positive means under-prediction; negative means over-prediction.
- **MAE:** average absolute error. Same unit as target; lower is better.
\[
MAE=\frac{1}{n}\sum_i|y_i-\hat y_i|
\]
- **MSE:** average squared error. Large errors count disproportionately; unit is kWh².
\[
MSE=\frac{1}{n}\sum_i(y_i-\hat y_i)^2
\]
- **RMSE:** square root of MSE. Same unit as target; large errors are penalized strongly. Lower is better.
\[
RMSE=\sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2}
\]
- **R²:** compares model squared error with error from predicting the target mean. Higher is generally better; it is not percentage accuracy.
\[
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
\]
"""
    )
st.caption("Worked-example results: MAE = 16.67, RMSE ≈ 19.15 and R² ≈ 0.945. These are illustrative, not project metrics.")

st.header("4. Nested Cross-Validation — why two loops?")
st.markdown(
    """
Your dataset was first split into **800 training + 200 untouched test records**.

Within the 800 training records:
1. **Outer 5-fold CV:** divide into five folds. Each round holds one fold out and estimates performance on it.
2. **Inner 5-fold GridSearchCV:** inside each outer training portion, test hyperparameter combinations using another five-fold CV.
3. Repeat the outer process five times and average its scores.
4. Select the winner by the lowest **mean outer CV RMSE**.
5. Tune and fit the final candidate on all 800 training records, then evaluate once on the untouched 200 test records.
"""
)
st.info("Inner loop = tune hyperparameters. Outer loop = estimate how well that tuning procedure generalizes. Final test set = separate last check.")

st.header("5. Underfitting and overfitting — what can we honestly claim?")
st.markdown(
    f"""
- **Underfitting:** model is too simple and performs poorly even on training data.
- **Overfitting:** model fits training data very well but performs much worse on unseen data.
- **Good generalization:** performance stays strong on unseen data.

Your metadata contains cross-validation and test metrics, but not training-set metrics. Therefore it does **not prove** that any model is underfitted or overfitted. The selected Polynomial Ridge model has outer CV RMSE **{best['CV_RMSE']:.2f} ± {best['CV_RMSE_STD']:.2f} kWh** and test RMSE **{best['Test_RMSE']:.2f} kWh**. These are close, so there is no obvious CV-to-test deterioration. That is encouraging, but not a formal train-versus-test diagnosis.
"""
)
for filename, caption in [
    ("05_actual_vs_predicted.png", "Actual vs predicted: points near the diagonal indicate closer predictions."),
    ("06_residuals_analysis.png", "Residual = actual − predicted. Random scatter around zero is generally preferable to visible patterns."),
]:
    image_path = GRAPHS / filename
    if image_path.exists():
        st.image(str(image_path), caption=caption, use_container_width=True)

st.header("6. Why the features matter")
importance = meta.get("feature_importance", [])
if importance:
    fi = pd.DataFrame([{
        "Feature": r["Feature_Label"],
        "RMSE increase when shuffled (kWh)": r["RMSE_Increase_kWh"],
        "Relative importance (%)": r["Importance_Pct"]
    } for r in importance])
    st.dataframe(fi, use_container_width=True, hide_index=True)
    image_path = GRAPHS / "07_feature_importance.png"
    if image_path.exists():
        st.image(str(image_path), caption="Permutation importance: shuffle one feature and observe how much prediction error increases.", use_container_width=True)
st.markdown("**Permutation importance:** evaluate the model, shuffle one feature, evaluate again, and measure the increase in error. It measures predictive reliance, not causation.")

image_path = GRAPHS / "03_seasonal_consumption.png"
if image_path.exists():
    st.image(str(image_path), caption="Seasonal consumption distributions and temperature patterns in the generated dataset.", use_container_width=True)

st.header("7. Project facts and limitations")
a, b = st.columns(2)
with a:
    st.markdown(
        f"""
**Dataset**
- {dataset.get('total_records', 1000):,} records
- {dataset.get('train_records', 800)} training / {dataset.get('test_records', 200)} test
- 5 inputs and one target
- {dataset.get('missing_values_imputed', 15)} missing input values handled
- Synthetic data generated for this case study
"""
    )
with b:
    st.markdown(
        """
**Limitations**
- Synthetic data is not real meter data.
- Scores do not establish real-world accuracy.
- Performance may change on real households.
- Feature importance is predictive, not causal.
- Real deployment needs monitoring and validation on representative meter data.
"""
    )

with st.expander("60-second project explanation"):
    st.write(
        "My project predicts monthly household electricity consumption in kWh using five inputs: household size, previous usage, temperature, appliance count and season. It is a supervised regression problem because the target is a continuous numerical quantity. I used 1,000 synthetically generated records, split them into 800 training and 200 held-out test records, and built preprocessing pipelines for numerical and categorical inputs. I compared Linear Regression, Polynomial Regression with Ridge, Decision Tree and Random Forest. Nested 5-fold cross-validation was used for model selection and hyperparameter tuning. Polynomial Regression (Degree 2, Ridge) achieved the lowest mean outer CV RMSE, so it was selected. Its held-out test MAE was 16.88 kWh, RMSE 21.57 kWh and R² 0.9839. The selected pipeline was saved with Joblib and used by a Streamlit application. Since the dataset is synthetic, the results do not prove real-world forecasting accuracy."
    )

st.caption("Case Study 189 · Viva reference. Understand and defend the implementation; do not present synthetic-data scores as real-world guarantees.")
