"""Exam-focused viva guide for Case Study 189. Metrics/settings are loaded from project metadata."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "models" / "model_metadata.json"
GRAPHS = ROOT / "graphs"

st.set_page_config(page_title="WattWise | Viva Guide", page_icon="🎓", layout="wide")
if not META_PATH.exists():
    st.error("models/model_metadata.json was not found.")
    st.stop()

meta = json.loads(META_PATH.read_text(encoding="utf-8"))
dataset = meta["dataset"]
config = meta["experiment_config"]
models = meta["model_comparison"]
best_name = meta["best_model"]
best = next(r for r in models if r["Model"] == best_name)
linear = next(r for r in models if r["Model"] == "Linear Regression")
best_params = meta.get("best_model_hyperparameters", {})

st.markdown(
    """
    <style>
    .block-container{max-width:1450px;padding-top:1.35rem;padding-bottom:3rem}
    .hero{background:linear-gradient(115deg,#102F43 0%,#075B59 58%,#0B827A 100%);
      border-radius:22px;padding:1.65rem 2rem;color:white;margin-bottom:1rem}
    .hero-kicker{font-size:.72rem;letter-spacing:.15em;text-transform:uppercase;color:#BCEBE1;font-weight:700}
    .hero h1{color:white!important;font-size:2.1rem;margin:.45rem 0}
    .hero p{color:#E5F4F1;margin:0;max-width:950px;line-height:1.6}
    .viva-note{background:#EFF8F5;border-left:4px solid #087E78;padding:.85rem 1rem;
      border-radius:0 12px 12px 0;margin:.5rem 0 1rem;color:#194A47}
    .step-card{background:#fff;border:1px solid #E1E9EE;border-radius:13px;padding:.9rem 1rem;height:100%}
    .small-muted{color:#667985;font-size:.86rem}
    div[data-testid="stMetric"]{background:white;border:1px solid #E1E9EE;border-radius:14px;padding:.7rem .85rem}
    div[data-testid="stTabs"] button{font-weight:700}
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">WattWise · Case Study 189 · Examination Companion</div>
      <h1>Understand the model. Defend every decision.</h1>
      <p>Formula-based explanations of the actual implementation: why Polynomial Ridge won,
      how each algorithm learns, how the metrics are derived, and what an examiner may challenge.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Project metrics and selected settings below are loaded from models/model_metadata.json.")

st.success(
    "**Selected model: Polynomial Regression (Degree 2, Ridge).** "
    "It was selected using the lowest mean outer 5-fold CV RMSE. "
    "The separate 200-record test set was not used to choose the winner."
)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Selected model", "Polynomial Ridge")
k2.metric("Test MAE", f'{best["Test_MAE"]:.2f} kWh')
k3.metric("Test RMSE", f'{best["Test_RMSE"]:.2f} kWh')
k4.metric("Test R²", f'{best["Test_R2"]:.4f}')

tabs = st.tabs([
    "🏆 Winner & evidence",
    "🧮 Formulas & derivations",
    "🌳 Four algorithms",
    "🔁 Train / CV / Nested CV",
    "⚙️ Pipeline & parameters",
    "🧨 Viva traps & answers",
    "💻 Practical walkthrough",
])

# TAB 1 — WINNER
with tabs[0]:
    st.header("Why was Polynomial Ridge selected?")
    reduction = (linear["CV_RMSE"] - best["CV_RMSE"]) / linear["CV_RMSE"] * 100
    a, b = st.columns([1.2, 0.8])
    with a:
        st.markdown(
            f"""
**Selection rule in the training code:** choose the candidate with the lowest average outer-CV RMSE.

- Polynomial Ridge outer-CV RMSE: **{best['CV_RMSE']:.2f} ± {best['CV_RMSE_STD']:.2f} kWh**
- Linear Regression outer-CV RMSE: **{linear['CV_RMSE']:.2f} ± {linear['CV_RMSE_STD']:.2f} kWh**
- Reduction relative to Linear Regression: **{reduction:.1f}%**
- Selected alpha: **{best_params.get('alpha', 'not available')}**

Degree-2 features let the model represent curved effects and interactions. Ridge discourages excessively large coefficients.
"""
        )
        st.markdown(
            '<div class="viva-note"><b>Viva answer:</b> “Polynomial Ridge was selected using the lowest mean outer-CV RMSE, not the lowest test error. Degree-2 features represent curvature and interactions, while Ridge regularization controls coefficient size.”</div>',
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            """
**What “best” means here**
- Best among these four candidates.
- Best under this synthetic dataset and preprocessing.
- Selected using outer-CV RMSE.
- Not a claim that it is best for every electricity dataset.
"""
        )
        st.warning("The dataset is synthetic. Strong scores on it do not prove real-world accuracy on actual electricity meter readings.")

    st.subheader("All four models — validation and final test")
    table = pd.DataFrame([{
        "Model": r["Model"],
        "Outer CV MAE": r["CV_MAE"],
        "Outer CV RMSE": f'{r["CV_RMSE"]:.2f} ± {r["CV_RMSE_STD"]:.2f}',
        "Outer CV R²": r["CV_R2"],
        "Test MAE": r["Test_MAE"],
        "Test RMSE": r["Test_RMSE"],
        "Test R²": r["Test_R2"],
        "Selected": "🏆 YES" if r["Model"] == best_name else "",
    } for r in models])
    st.dataframe(table, use_container_width=True, hide_index=True)

    image = GRAPHS / "04_model_comparison.png"
    if image.exists():
        st.image(str(image), caption="Outer cross-validation and untouched test-set comparison.", use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        image = GRAPHS / "05_actual_vs_predicted.png"
        if image.exists():
            st.image(str(image), caption="Actual vs predicted. Points near the diagonal indicate closer predictions.", use_container_width=True)
    with c2:
        image = GRAPHS / "06_residuals_analysis.png"
        if image.exists():
            st.image(str(image), caption="Residual = actual − predicted. Random scatter around zero is generally preferable.", use_container_width=True)

    st.subheader("Underfitting or overfitting?")
    st.markdown(
        f"""
**We cannot diagnose either conclusively from the current metadata**, because it does not report training-set scores.

- Underfitting: training error is high and validation/test error is also high.
- Overfitting: training error is very low but validation/test error is substantially worse.
- The winner's outer-CV RMSE is **{best['CV_RMSE']:.2f} kWh** and its test RMSE is **{best['Test_RMSE']:.2f} kWh**. They are close, so there is no obvious CV-to-test deterioration. That is encouraging, but it is not a formal train-versus-test diagnosis.
"""
    )

# TAB 2 — MATHEMATICS
with tabs[1]:
    st.header("The mathematics behind your project")
    st.caption("y = actual target · ŷ = predicted target · n = number of records · x = input feature.")

    with st.expander("1. Linear Regression — from a line to an objective", expanded=True):
        st.markdown("For one input feature:")
        st.latex(r"\hat{y}_i=b_0+b_1x_i")
        st.markdown("For several inputs:")
        st.latex(r"\hat{y}_i=b_0+w_1x_{i1}+w_2x_{i2}+\cdots+w_px_{ip}")
        st.markdown(
            """
- **Weight / coefficient (w):** how much prediction changes for a one-unit input change, holding other inputs fixed.
- **Bias / intercept (b₀):** baseline prediction when all inputs are zero.
- The model learns these values from training data.
"""
        )
        st.markdown("Residual = actual minus predicted:")
        st.latex(r"e_i=y_i-\hat{y}_i")
        st.markdown("Ordinary Least Squares chooses coefficients to minimize the sum of squared residuals:")
        st.latex(r"SSE=\sum_{i=1}^{n}(y_i-\hat{y}_i)^2")
        st.markdown("**Why square errors?** Positive and negative errors cannot cancel; large errors get a larger penalty.")
        st.markdown("For simple one-feature regression, minimizing SSE gives:")
        st.latex(r"b_1=\frac{\sum_i(x_i-\bar{x})(y_i-\bar{y})}{\sum_i(x_i-\bar{x})^2}")
        st.latex(r"b_0=\bar{y}-b_1\bar{x}")
        st.caption("Your real project is multi-feature. Scikit-Learn estimates the coefficients for the complete transformed design matrix.")

    with st.expander("2. Polynomial Regression — what degree 2 creates", expanded=True):
        st.markdown("For one input x, degree 2 allows a curved relationship:")
        st.latex(r"\hat{y}=b_0+b_1x+b_2x^2")
        st.markdown("Your four numeric inputs are household size (h), previous usage (p), temperature (t), and appliance count (a). Degree 2 creates:")
        st.latex(r"h,\ p,\ t,\ a,\ h^2,\ p^2,\ t^2,\ a^2")
        st.latex(r"hp,\ ht,\ ha,\ pt,\ pa,\ ta")
        st.markdown(
            """
**Count:** 4 original terms + 4 squared terms + 6 pairwise interactions = **14 numerical features**.

- A square term such as t² lets the model represent a curve.
- An interaction such as t × a lets the temperature effect depend on appliance count.
- These are new input columns, not new households or target labels.
- Season is processed separately with One-Hot Encoding.
"""
        )
        st.latex(r"\hat{y}=b_0+\sum_{j=1}^{4}b_jx_j+\sum_{j=1}^{4}c_jx_j^2+\sum_{j<k}d_{jk}x_jx_k")
        st.caption("Conceptual formula. The actual pipeline scales transformed numeric columns and adds separately encoded season indicators.")
        st.info("Trap: Polynomial Regression is still linear in its learned coefficients. It is curved in the original inputs because the inputs are transformed first.")

    with st.expander("3. Ridge Regression — penalty and alpha", expanded=True):
        st.markdown("Ridge combines prediction error with a penalty on coefficient sizes:")
        st.latex(r"J(w)=\sum_{i=1}^{n}(y_i-\hat{y}_i)^2+\alpha\sum_{j=1}^{p}w_j^2")
        st.markdown(
            """
- First term: fit the training data.
- Second term: penalize large coefficients.
- **Ridge:** regression using an L2 (squared-coefficient) penalty.
- **Alpha (α):** controls how strong that penalty is.

Small alpha → weaker penalty. Large alpha → stronger shrinking. An excessively large alpha can oversimplify the model.

Your selected alpha is **0.1**, found through inner GridSearchCV.
"""
        )
        st.warning("Alpha is a hyperparameter, not accuracy, a feature, a weight, or a learning rate. Ridge generally shrinks coefficients; unlike Lasso, it does not usually force them exactly to zero.")

    with st.expander("4. Decision Tree Regressor — how a split is chosen"):
        st.markdown("For a group S of training records, squared-error impurity is:")
        st.latex(r"MSE(S)=\frac{1}{|S|}\sum_{i\in S}(y_i-\bar{y}_S)^2")
        st.markdown("For a candidate split into left and right groups, weighted child error is:")
        st.latex(r"\frac{n_L}{n}MSE(L)+\frac{n_R}{n}MSE(R)")
        st.markdown("The tree chooses a split that reduces this error. At a final leaf, a regression tree predicts the mean target value of training rows in that leaf.")
        st.markdown("Example: a leaf contains 200, 220 and 240 kWh:")
        st.latex(r"\hat{y}_{leaf}=\frac{200+220+240}{3}=220\text{ kWh}")

    with st.expander("5. Random Forest — why average trees?"):
        st.markdown("A Random Forest trains many decision trees on bootstrap samples (random samples drawn with replacement) and averages their predictions.")
        st.latex(r"\hat{y}_{RF}(x)=\frac{1}{B}\sum_{b=1}^{B}T_b(x)")
        st.markdown(
            """
B is the number of trees. Tᵦ(x) is the prediction from tree b. Your model uses **250 trees**.

Averaging diverse trees can reduce prediction variance and improve stability compared with relying on one tree.

**Project-specific nuance:** max_features was not set in your code. In your Scikit-Learn version its RandomForestRegressor default is 1.0, meaning all input features are considered at a split. Do not claim your project explicitly tuned random feature subsets.
"""
        )

    with st.expander("6. MAE, MSE, RMSE and R² — full worked derivation", expanded=True):
        st.markdown("Use the same example throughout. Actual values: **100, 200, 300**. Predictions: **110, 190, 330**.")
        demo = pd.DataFrame({"Actual y": [100, 200, 300], "Predicted ŷ": [110, 190, 330]})
        demo["Residual y − ŷ"] = demo["Actual y"] - demo["Predicted ŷ"]
        demo["Absolute error"] = demo["Residual y − ŷ"].abs()
        demo["Squared error"] = demo["Residual y − ŷ"] ** 2
        st.dataframe(demo, use_container_width=True, hide_index=True)

        st.markdown("**A. MAE — absolute each residual, then average.**")
        st.latex(r"MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|")
        st.latex(r"MAE=\frac{10+10+30}{3}=16.67")
        st.caption("Same unit as target (kWh). It answers: on average, how far away were predictions?")
        st.markdown("**B. MSE — square each residual, then average.**")
        st.latex(r"MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2")
        st.latex(r"MSE=\frac{100+100+900}{3}=366.67")
        st.caption("Unit is kWh². A 30 kWh error contributes 900, nine times the contribution of a 10 kWh error.")
        st.markdown("**C. RMSE — square root of MSE.**")
        st.latex(r"RMSE=\sqrt{MSE}=\sqrt{366.67}\approx19.15")
        st.caption("Returns to kWh and penalizes large errors more strongly than MAE.")
        st.markdown("**D. R² — compare model error with a mean-prediction baseline.**")
        st.latex(r"R^2=1-\frac{SSE}{SST}")
        st.latex(r"SSE=\sum_i(y_i-\hat{y}_i)^2=1100")
        st.latex(r"\bar{y}=\frac{100+200+300}{3}=200")
        st.latex(r"SST=\sum_i(y_i-\bar{y})^2=10000+0+10000=20000")
        st.latex(r"R^2=1-\frac{1100}{20000}=0.945")
        st.caption("94.5% lower squared error than the mean baseline on this small example. It does not mean 94.5% of predictions are correct.")
        st.markdown(
            """
**Metric traps**
- MAE and RMSE: lower is better.
- R²: higher is generally better; can be negative.
- RMSE is at least MAE for the same observations.
- MSE is in squared units; RMSE returns to the target's units.
- Positive residual (actual − predicted) = under-prediction; negative residual = over-prediction.
"""
        )

    with st.expander("7. K-Fold average — formula"):
        st.markdown("If the validation RMSEs from K folds are RMSE₁, RMSE₂, ..., RMSEₖ:")
        st.latex(r"\text{Mean CV RMSE}=\frac{1}{K}\sum_{k=1}^{K}RMSE_k")
        st.markdown("Your project uses K = 5 for the outer loop and K = 5 for the inner loop.")

# TAB 3 — ALGORITHMS
with tabs[2]:
    st.header("How each algorithm actually learns")
    st.caption("Focus on what happens to a household row, not just the algorithm's name.")

    with st.expander("A. Linear Regression — learns one best-fitting relationship", expanded=True):
        st.markdown(
            """
1. Start with input features and known consumption targets.
2. Make predictions using current coefficients.
3. Calculate residuals (actual − predicted).
4. Estimate coefficients that minimize squared residuals.
5. For a new household, use the learned equation to predict consumption.

**Strength:** simple, fast baseline, interpretable.  
**Limitation:** a basic linear relationship cannot directly represent curved effects in original inputs.
"""
        )
        st.code(
            "from sklearn.linear_model import LinearRegression\n"
            "model = LinearRegression()\n"
            "model.fit(X_train, y_train)\n"
            "predictions = model.predict(X_test)",
            language="python",
        )
        st.markdown("Learned attributes: **coef_** (weights) and **intercept_** (bias / intercept).")

    with st.expander("B. Polynomial Regression (Degree 2) + Ridge — winner", expanded=True):
        st.markdown(
            """
1. Median-impute the numerical inputs.
2. Generate original, squared and pairwise-interaction columns.
3. Standardize the expanded numerical columns.
4. Impute missing season with the most frequent category and One-Hot Encode it.
5. Ridge learns coefficients while penalizing large values.

**Why it fit this synthetic dataset:** it can represent curved temperature behaviour and interactions such as temperature × appliance count.  
**Why Ridge:** it controls coefficient magnitude and helps manage the complexity created by additional terms.
"""
        )
        st.code(
            "PolynomialFeatures(degree=2, include_bias=False)\n"
            "Ridge(alpha=0.1)",
            language="python",
        )
        st.success("Selected · alpha 0.1 · Test MAE 16.88 kWh · Test RMSE 21.57 kWh · Test R² 0.9839")

    with st.expander("C. Decision Tree Regressor — learned questions / branches", expanded=True):
        st.markdown(
            """
1. Consider a feature and candidate threshold, such as temperature ≤ 30°C.
2. Divide training rows into left and right groups.
3. Calculate the weighted squared-error variation remaining in those groups.
4. Choose a split that reduces this error.
5. Repeat until stopping rules apply.
6. A new household follows the questions to a leaf; the leaf predicts the mean target of training rows in that leaf.

**Strength:** captures non-linear rules and interactions.  
**Limitation:** a deep tree can memorize training examples and become unstable.
"""
        )
        st.code("max_depth=10\nmin_samples_split=5\nmin_samples_leaf=2\nrandom_state=42", language="python")

    with st.expander("D. Random Forest Regressor — many trees averaged", expanded=True):
        st.markdown(
            """
1. Draw a bootstrap sample of training rows for each tree.
2. Train a decision tree on that sample.
3. Each tree predicts consumption for the new household.
4. Average all tree predictions to produce one forest prediction.

**Strength:** averaging diverse trees can reduce variance compared with one tree.  
**Limitation:** more computation and less interpretability than one tree. A forest is not guaranteed to win on every dataset.
"""
        )
        st.code("n_estimators=250\nmax_depth=None\nmin_samples_leaf=1\nn_jobs=1\nrandom_state=42", language="python")
        st.warning("Project nuance: min_samples_split is not tuned in the Random Forest grid, so its default applies. max_features is not explicitly tuned either; its default is 1.0. Bootstrap sampling is enabled by default.")

    st.subheader("Side-by-side comparison")
    st.dataframe(pd.DataFrame([
        {"Model": "Linear Regression", "Mechanism": "Fits linear coefficients", "Trade-off": "Simple; may miss curves"},
        {"Model": "Polynomial Ridge", "Mechanism": "Expands features, then fits penalized linear regression", "Trade-off": "Captures curves; needs regularization"},
        {"Model": "Decision Tree", "Mechanism": "Learns threshold questions and leaves", "Trade-off": "Interpretable; deep trees may overfit"},
        {"Model": "Random Forest", "Mechanism": "Averages many trees", "Trade-off": "Often more stable; more computation"},
    ]), use_container_width=True, hide_index=True)

# TAB 4 — VALIDATION
with tabs[3]:
    st.header("Train/test split, K-Fold and Nested CV")
    st.subheader("First: split all 1,000 records once")
    p1, p2 = st.columns([4, 1])
    with p1:
        st.markdown("**800 records for model development**")
        st.progress(0.8)
    with p2:
        st.metric("Final test set", "200")
        st.caption("20% held out")
    st.markdown("The 200 test records are kept separate. They are not used to fit preprocessing, tune hyperparameters, or select the winner.")

    st.subheader("K-Fold inside the 800 training records")
    st.markdown(
        """
For K = 5, divide 800 records into five folds of 160. Run five rounds:
- Round 1: train on 640; validate on Fold 1 (160).
- Round 2: train on a different 640; validate on Fold 2.
- Continue until every fold has been validation data once.

The model is fitted separately in each round. Average the five validation scores.
"""
    )
    cols = st.columns(5)
    for i, col in enumerate(cols, 1):
        with col:
            st.markdown(
                f'<div class="step-card"><b>Fold {i}</b><h2 style="color:#2563EB">160</h2><span class="small-muted">records</span></div>',
                unsafe_allow_html=True,
            )

    st.subheader("Nested CV — one K-Fold loop inside another")
    st.markdown(
        """
**Outer loop asks:** how well does the model-selection process perform on data not used for tuning?

**Inner loop asks:** which hyperparameter settings work best using only the current outer-training portion?
"""
    )
    c1, c2 = st.columns([4, 1])
    with c1:
        st.markdown(
            """
**One outer round**
- Outer validation fold: 160 records, kept aside.
- Outer training portion: 640 records.
- Inner 5-fold CV divides those 640 records into five folds of 128.
- Each inner round trains on 512 and validates on 128.
- Inner CV tries settings and selects the best by average validation RMSE.
"""
        )
    with c2:
        st.metric("Outer validation", "160")
        st.caption("Untouched during inner tuning.")
    st.markdown(
        """
Once inner CV selects settings, GridSearchCV refits the best estimator on all 640 outer-training records. Outer CV scores it on the 160 records kept aside for that round.

Repeat for all five outer folds. Average the five outer scores. This is done for each candidate model.
"""
    )
    st.info("Inner CV = tune. Outer CV = estimate the performance of that tuning process. Final 200-record test set = one separate final evaluation.")

    st.subheader("Your actual code pattern")
    st.code(
        "outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)\n"
        "inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)\n\n"
        "tuned_model = GridSearchCV(\n"
        "    estimator=pipeline,\n"
        "    param_grid=param_grid,\n"
        "    cv=inner_cv,\n"
        "    scoring='neg_root_mean_squared_error'\n"
        ")\n\n"
        "outer_scores = cross_validate(\n"
        "    tuned_model, X_train, y_train,\n"
        "    cv=outer_cv,\n"
        "    scoring=scoring\n"
        ")",
        language="python",
    )
    st.markdown(
        """
**Why is the score called neg_root_mean_squared_error?** Scikit-Learn follows a higher-is-better scoring convention. It returns negative error values, and the project negates them to report positive MAE and RMSE.
"""
    )

    st.subheader("What happens after Nested CV?")
    st.markdown(
        """
1. Select the candidate with the lowest mean outer-CV RMSE.
2. Tune final candidates on all 800 training records using inner 5-fold CV where a parameter grid exists.
3. Refit each selected configuration on all 800 training records.
4. Evaluate each model once on the untouched 200 test records.
5. Save the selected winning pipeline with Joblib.
"""
    )

# TAB 5 — PIPELINE AND PARAMS
with tabs[4]:
    st.header("Preprocessing and the complete pipeline")
    st.subheader("Your five inputs and one target")
    st.dataframe(pd.DataFrame([
        {"Column": "household_size", "Type": "Numeric", "Meaning": "Number of residents"},
        {"Column": "previous_usage_kwh", "Type": "Numeric", "Meaning": "Previous month's electricity use"},
        {"Column": "temperature_c", "Type": "Numeric", "Meaning": "Average ambient temperature"},
        {"Column": "appliance_count", "Type": "Numeric", "Meaning": "Active major appliances"},
        {"Column": "season", "Type": "Categorical", "Meaning": "Summer / Winter / Monsoon / Spring"},
        {"Column": "electricity_consumption_kwh", "Type": "Target", "Meaning": "Monthly consumption to predict"},
    ]), use_container_width=True, hide_index=True)

    st.subheader("Why two preprocessing branches?")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
<div class="step-card">
<b>Numeric branch</b>
<ol><li>Median imputation</li><li>Polynomial expansion for Polynomial Ridge only</li><li>StandardScaler</li></ol>
</div>
""",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
<div class="step-card">
<b>Categorical branch</b>
<ol><li>Most-frequent imputation</li><li>OneHotEncoder</li><li>Unknown categories ignored safely</li></ol>
</div>
""",
            unsafe_allow_html=True,
        )
    st.markdown(
        """
**ColumnTransformer** routes different columns through their correct branch.  
**Pipeline** chains preprocessing and the final estimator sequentially.

Because these steps are fitted inside each training fold, preprocessing statistics are not learned from that fold's validation data.
"""
    )

    st.subheader("Preprocessing formulas")
    st.markdown("StandardScaler:")
    st.latex(r"z=\frac{x-\mu_{train}}{\sigma_{train}}")
    st.caption("Learn mean and standard deviation from training data, then reuse them for validation, test and new inputs.")
    st.markdown("Median imputation:")
    st.latex(r"x_{missing}\leftarrow \operatorname{median}(x_{observed,\ train})")
    st.markdown("One-Hot Encoding makes one binary indicator per category. Season has no natural order, so arbitrary values 1, 2, 3, 4 would imply a false ranking.")

    st.subheader("Your hyperparameters")
    st.dataframe(pd.DataFrame([
        {"Model": "Polynomial Ridge", "Parameter": "alpha", "Value": best_params.get("alpha", 0.1), "Meaning": "Strength of L2 penalty"},
        {"Model": "Decision Tree", "Parameter": "max_depth", "Value": 10, "Meaning": "Maximum split levels"},
        {"Model": "Decision Tree", "Parameter": "min_samples_split", "Value": 5, "Meaning": "Minimum records in a node before it may split"},
        {"Model": "Decision Tree", "Parameter": "min_samples_leaf", "Value": 2, "Meaning": "Minimum records allowed in each final leaf"},
        {"Model": "Random Forest", "Parameter": "n_estimators", "Value": 250, "Meaning": "Number of trees"},
        {"Model": "Random Forest", "Parameter": "max_depth", "Value": "None", "Meaning": "No explicit maximum depth"},
        {"Model": "Random Forest", "Parameter": "min_samples_leaf", "Value": 1, "Meaning": "A leaf may contain one training record"},
        {"Model": "Random Forest", "Parameter": "n_jobs", "Value": 1, "Meaning": "One worker for forest computations"},
    ]), use_container_width=True, hide_index=True)

    st.markdown(
        """
**Also know the defaults / execution settings**
- Random Forest min_samples_split was not tuned; its estimator default is 2.
- Random Forest max_features was not explicitly tuned; the Scikit-Learn default is 1.0, meaning all features are considered at a split.
- Random Forest bootstrap is enabled by default.
- random_state=42 makes randomized operations reproducible.
- GridSearchCV uses n_jobs=-1 (all available cores); the Random Forest estimator itself uses n_jobs=1.
"""
    )
    st.subheader("Data leakage — an examiner favourite")
    st.error("Wrong: calculate imputation, scaling or encoding information using all 1,000 records before splitting. The final test data then influences model development.")
    st.success("Correct: split first, fit preprocessing only on each training fold inside the Pipeline, and transform that fold's validation data using the fitted transformer.")

# TAB 6 — VIVA TRAPS
with tabs[5]:
    st.header("Examiner traps — know these distinctions")
    traps = [
        ("Does R² = 0.9839 mean 98.39% accuracy?",
         "No. It means the model's squared error is 98.39% lower than the test-set mean-prediction baseline on this test set. It is not the percentage of correct predictions."),
        ("Was the winner selected by test RMSE?",
         "No. It was selected using lowest mean outer-CV RMSE. The 200-record test set was held aside until final evaluation."),
        ("Is the outer fold the final test set?",
         "No. Outer validation folds come from the 800-record training portion. The final 200-record test set is separate."),
        ("Does inner CV use the outer validation fold?",
         "No. Inner CV operates only on the current outer-training portion. Outer validation stays untouched until that round's score is calculated."),
        ("Why does each fold get a turn as validation?",
         "So every record in the training portion is used for validation once, reducing dependence on a single lucky split."),
        ("Why K = 5?",
         "It is a practical balance between training-set size per round and computation. Five is a choice, not a universal law."),
        ("Why shuffle=True and random_state=42?",
         "Shuffling mixes independent observations before folds are formed. random_state makes the split reproducible. For ordered time-series forecasting, random shuffling may be wrong; a chronological split is usually needed."),
        ("Is Polynomial Regression non-linear?",
         "It is non-linear in the original inputs, but linear in its learned coefficients after feature expansion."),
        ("What does degree-2 feature generation mean?",
         "It creates the original numeric columns, their squares and pairwise products. It does not create new rows or target labels."),
        ("Is alpha the weight?",
         "No. Weights are learned coefficients. Alpha is a hyperparameter controlling the strength of Ridge's penalty."),
        ("Is regression intercept/bias the same as bias in bias-variance?",
         "No. In the equation, bias often means intercept. In bias-variance theory, bias refers to error from overly simplistic assumptions."),
        ("Why scale numerical features for Ridge?",
         "The L2 penalty acts on coefficient magnitudes. Scaling puts numeric features on comparable scales so the penalty is more balanced."),
        ("Do Decision Trees need StandardScaler?",
         "Usually not. Trees split using thresholds, so feature scale generally does not change their ordering or split structure. Your project uses a shared preprocessing pipeline that also scales them."),
        ("Does Random Forest always beat a Decision Tree?",
         "No. Averaging can reduce variance, but performance depends on the dataset, feature design and hyperparameters."),
        ("Does n_estimators=250 mean 250 layers?",
         "No. It means 250 separate decision trees."),
        ("What does max_depth=None mean?",
         "No explicit maximum depth is imposed. Other stopping rules and the available data still limit tree growth."),
        ("min_samples_split vs min_samples_leaf?",
         "min_samples_split controls how many records a node needs before it may split. min_samples_leaf controls the minimum records that must remain in each resulting leaf."),
        ("What does n_jobs do?",
         "It controls computational parallelism, not the mathematical learning rule. -1 means all available CPU cores; 1 means one worker."),
        ("Can we prove overfitting from the current metadata?",
         "Not conclusively. Training scores are missing. Similar outer-CV and test errors for the winner are reassuring, but not a full train-versus-test diagnosis."),
        ("Why synthetic data?",
         "It provides a controlled educational dataset. Good scores on it do not establish real-world accuracy on actual meter readings."),
        ("Does feature importance prove temperature causes consumption?",
         "No. Permutation importance measures predictive reliance, not causation."),
        ("Why save the entire Pipeline with Joblib?",
         "It preserves learned preprocessing and the estimator together, so new inputs are handled consistently."),
        ("Does Streamlit retrain for every prediction?",
         "No. The app loads the saved pipeline and performs inference on the user's input."),
        ("Why neg_root_mean_squared_error?",
         "Scikit-Learn uses a higher-is-better scoring convention, so loss metrics are negated. The project negates those scores to report positive RMSE."),
    ]
    for question, answer in traps:
        with st.expander(question):
            st.write(answer)

    st.subheader("Project facts the examiner may ask")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown(
            f"""
**Dataset**
- Records: **{dataset.get('total_records', 1000)}**
- Train / test: **{dataset.get('train_records', 800)} / {dataset.get('test_records', 200)}**
- Missing input values imputed: **{dataset.get('missing_values_imputed', 15)}**
- Missing target values: **{dataset.get('target_missing_values', 0)}**
- Target: monthly electricity consumption in kWh
"""
        )
    with d2:
        st.markdown(
            f"""
**Experiment**
- Test fraction: **{config.get('test_size', 0.2):.0%}**
- Outer folds: **{config.get('outer_cv_folds', 5)}**
- Inner folds: **{config.get('inner_cv_folds', 5)}**
- Random state: **{config.get('random_state', 42)}**
- Selection: **lowest mean outer-CV RMSE**
"""
        )
    st.warning("Limitations to admit: synthetic data; no real-meter accuracy guarantee; feature importance is not causation; performance needs validation on representative real data.")

# TAB 7 — PRACTICAL
with tabs[6]:
    st.header("Practical: the sequence to recognize")
    st.code(
        "import pandas as pd\n"
        "import joblib\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.linear_model import Ridge\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score\n"
        "from src.train_models import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COL, build_preprocessor\n\n"
        "# Load the same project dataset\n"
        "df = pd.read_csv('data/electricity_consumption.csv')\n"
        "X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]\n"
        "y = df[TARGET_COL]\n\n"
        "# Hold out the final 20% before fitting preprocessing\n"
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X, y, test_size=0.20, random_state=42\n"
        ")\n\n"
        "# Rebuild the selected Polynomial Ridge pipeline\n"
        "model = Pipeline([\n"
        "    ('preprocessor', build_preprocessor(poly_degree=2)),\n"
        "    ('model', Ridge(alpha=0.1, random_state=42))\n"
        "])\n"
        "model.fit(X_train, y_train)\n"
        "predictions = model.predict(X_test)\n\n"
        "print('MAE:', mean_absolute_error(y_test, predictions))\n"
        "print('RMSE:', root_mean_squared_error(y_test, predictions))\n"
        "print('R2:', r2_score(y_test, predictions))\n\n"
        "# Save and reload the COMPLETE preprocessing + model pipeline\n"
        "joblib.dump(model, 'demo_pipeline.joblib')\n"
        "loaded_model = joblib.load('demo_pipeline.joblib')\n\n"
        "# Predict one new household\n"
        "new_household = pd.DataFrame([{'household_size': 4,\n"
        "    'previous_usage_kwh': 410.0, 'temperature_c': 38.5,\n"
        "    'appliance_count': 10, 'season': 'Summer'}])\n"
        "print('Predicted kWh:', loaded_model.predict(new_household)[0])",
        language="python",
    )
    st.success("This uses the actual project preprocessing function and selected Polynomial Ridge configuration. Run it from the repository root.")
    st.subheader("60-second project explanation")
    st.info(
        "My project predicts monthly household electricity consumption in kWh using household size, previous usage, "
        "temperature, appliance count and season. It is supervised regression because the target is a continuous "
        "numerical quantity. I used 1,000 synthetic records and split them into 800 training and 200 untouched test records. "
        "I compared Linear Regression, Polynomial Regression with Ridge, Decision Tree and Random Forest. Nested 5-fold "
        "cross-validation tuned hyperparameters in the inner loop and estimated model-selection performance in the outer loop. "
        "Polynomial Ridge had the lowest mean outer-CV RMSE and was selected. On the held-out synthetic test set, it achieved "
        "MAE 16.88 kWh, RMSE 21.57 kWh and R² 0.9839. I saved the selected preprocessing-and-model pipeline with Joblib "
        "and use it in a Streamlit application. Since the dataset is synthetic, these results do not prove real-world accuracy."
    )

# Additional project visual evidence
st.divider()
st.header("Additional project graphs")
c1, c2 = st.columns(2)
for col, filename, caption in [
    (c1, "01_eda_distributions.png", "Feature and target distributions in the generated dataset."),
    (c2, "02_correlation_heatmap.png", "Numerical correlations; correlation is not causation."),
]:
    with col:
        image = GRAPHS / filename
        if image.exists():
            st.image(str(image), caption=caption, use_container_width=True)

image = GRAPHS / "03_seasonal_consumption.png"
if image.exists():
    st.image(str(image), caption="Seasonal consumption and temperature patterns in the synthetic dataset.", use_container_width=True)

importance = meta.get("feature_importance", [])
if importance:
    st.subheader("Permutation feature importance")
    st.dataframe(pd.DataFrame([{
        "Feature": row["Feature_Label"],
        "RMSE increase when shuffled (kWh)": row["RMSE_Increase_kWh"],
        "Relative importance (%)": row["Importance_Pct"],
    } for row in importance]), use_container_width=True, hide_index=True)
    image = GRAPHS / "07_feature_importance.png"
    if image.exists():
        st.image(str(image), caption="A larger increase means the model relied more on that feature in this held-out test set.", use_container_width=True)

st.caption("WattWise · Case Study 189 · The guide is an aid to understanding, not a substitute for explaining the work in your own words.")
