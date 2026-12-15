"""
Electricity Consumption Prediction System
Case Study No. 189 | Machine Learning Fundamentals | B.Tech CSE Semester III

Presentation layer redesign. Model training, saved pipeline, metrics and
prediction methodology remain governed by src/train_models.py and metadata.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.train_models import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    build_preprocessor,
)

st.set_page_config(
    page_title="WattWise | Electricity Forecast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "electricity_consumption_pipeline.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
DATA_PATH = ROOT / "data" / "electricity_consumption.csv"
GRAPHS = ROOT / "graphs"

PRESETS = {
    "small_spring": {
        "label": "Apartment",
        "description": "2 people · Spring",
        "household_size": 2,
        "previous_usage_kwh": 190.0,
        "temperature_c": 24.0,
        "appliance_count": 5,
        "season": "Spring",
    },
    "family_summer": {
        "label": "Family home",
        "description": "4 people · Peak summer",
        "household_size": 4,
        "previous_usage_kwh": 410.0,
        "temperature_c": 38.5,
        "appliance_count": 10,
        "season": "Summer",
    },
    "large_winter": {
        "label": "Large household",
        "description": "6 people · Winter",
        "household_size": 6,
        "previous_usage_kwh": 560.0,
        "temperature_c": 15.0,
        "appliance_count": 14,
        "season": "Winter",
    },
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #142C3B;
        --muted: #627985;
        --line: #E1E9E8;
        --paper: #F5F8F7;
        --card: #FFFFFF;
        --teal: #087E78;
        --teal-dark: #075B59;
        --mint: #DDF4ED;
        --gold: #E5AF50;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        background:
            radial-gradient(circle at 92% 0%, rgba(8,126,120,.07), transparent 26rem),
            var(--paper);
        color: var(--ink);
    }
    .block-container {
        max-width: 1360px;
        padding-top: 1.7rem;
        padding-bottom: 3.5rem;
    }
    #MainMenu, footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(245,248,247,.85);
    }
    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--ink);
        letter-spacing: -.035em;
    }
    h2 { font-size: 1.34rem !important; }
    h3 { font-size: 1.08rem !important; }
    p, li { color: #314D5A; }
    .hero {
        position: relative;
        overflow: hidden;
        border-radius: 24px;
        padding: 2rem 2.15rem 1.9rem;
        color: white;
        background: linear-gradient(112deg, #103B48 0%, #0B6866 58%, #13877D 100%);
        box-shadow: 0 18px 48px rgba(13,65,72,.16);
        margin-bottom: 1.4rem;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 330px; height: 330px;
        right: -65px; top: -150px;
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 50%;
        box-shadow: 0 0 0 38px rgba(255,255,255,.035),
                    0 0 0 78px rgba(255,255,255,.025);
    }
    .hero-kicker {
        color: #BCEBE1;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .75rem;
    }
    .hero-title {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(1.9rem, 4vw, 2.7rem);
        font-weight: 800;
        letter-spacing: -.055em;
        line-height: 1.08;
        margin: 0 0 .65rem 0;
        max-width: 780px;
    }
    .hero-copy {
        color: rgba(242,251,249,.82);
        font-size: .98rem;
        line-height: 1.65;
        max-width: 760px;
        margin: 0;
    }
    .hero-tag {
        display: inline-block;
        margin-top: 1.1rem;
        padding: .38rem .72rem;
        border: 1px solid rgba(255,255,255,.24);
        border-radius: 999px;
        color: #E8FFFA;
        background: rgba(255,255,255,.08);
        font-size: .73rem;
        font-weight: 600;
    }
    .eyebrow {
        color: var(--teal);
        font-size: .69rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
        margin: 0 0 .38rem 0;
    }
    .section-note {
        color: var(--muted);
        font-size: .88rem;
        line-height: 1.55;
        margin-top: -.2rem;
        margin-bottom: .9rem;
    }
    .surface {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 5px 18px rgba(16,50,60,.035);
    }
    .forecast-card {
        background: linear-gradient(145deg, #123F4C 0%, #0C6D68 100%);
        border-radius: 20px;
        min-height: 210px;
        padding: 1.35rem 1.5rem;
        color: #fff;
        box-shadow: 0 12px 30px rgba(9,77,76,.14);
    }
    .forecast-label {
        color: #BDE8DF;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .forecast-value {
        color: #fff;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2.5rem, 4vw, 3.45rem);
        line-height: 1.12;
        font-weight: 800;
        letter-spacing: -.06em;
        margin: .55rem 0 .2rem;
    }
    .forecast-unit { color: #D5F1E9; font-size: .92rem; }
    .forecast-meta {
        color: rgba(239,252,248,.78);
        font-size: .78rem;
        margin-top: 1.15rem;
        border-top: 1px solid rgba(255,255,255,.18);
        padding-top: .75rem;
    }
    .mini-stat {
        min-height: 112px;
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: .95rem 1rem;
    }
    .mini-stat-label {
        color: var(--muted);
        font-size: .72rem;
        font-weight: 600;
        margin-bottom: .45rem;
    }
    .mini-stat-value {
        color: var(--ink);
        font-family: 'Manrope', sans-serif;
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -.04em;
        line-height: 1.2;
    }
    .mini-stat-foot {
        color: var(--muted);
        font-size: .72rem;
        margin-top: .28rem;
    }
    .preset-card {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: .8rem .9rem;
        margin-bottom: .45rem;
    }
    .preset-card-title { color: var(--ink); font-weight: 700; font-size: .88rem; }
    .preset-card-copy { color: var(--muted); font-size: .73rem; margin-top: .15rem; }
    .scenario-card {
        border: 1px solid var(--line);
        border-radius: 16px;
        background: #fff;
        padding: .95rem 1rem;
        min-height: 124px;
    }
    .scenario-title { color: var(--muted); font-size: .74rem; font-weight: 700; }
    .scenario-value {
        color: var(--ink);
        font-family: 'Manrope', sans-serif;
        font-size: 1.42rem;
        font-weight: 800;
        margin-top: .35rem;
    }
    .scenario-delta { color: var(--teal); font-weight: 700; font-size: .78rem; }
    .scenario-detail { color: var(--muted); font-size: .7rem; margin-top: .38rem; }
    .insight {
        border-left: 3px solid var(--teal);
        background: #EFF8F5;
        border-radius: 0 12px 12px 0;
        padding: .85rem 1rem;
        color: #28534E;
        font-size: .84rem;
        line-height: 1.55;
        margin: .45rem 0;
    }
    .disclaimer {
        border: 1px solid #E7DCC1;
        background: #FBF7ED;
        color: #6D5830;
        border-radius: 13px;
        padding: .8rem 1rem;
        font-size: .76rem;
        line-height: 1.55;
        margin-top: 1.25rem;
    }
    .footer-line {
        color: #7C9098;
        font-size: .72rem;
        text-align: center;
        padding-top: 1.6rem;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: .8rem .9rem;
    }
    div[data-testid="stMetricLabel"] { color: var(--muted); }
    div[data-testid="stMetricValue"] {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
        font-size: 1.45rem;
    }
    div[data-testid="stTabs"] button {
        font-weight: 700;
        color: #647985;
        padding-top: .8rem;
        padding-bottom: .8rem;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--teal-dark);
        border-bottom-color: var(--teal);
    }
    .stButton > button {
        border-radius: 11px;
        border: 1px solid #D5E4E0;
        font-weight: 700;
        min-height: 2.65rem;
        transition: all .15s ease;
    }
    .stButton > button:hover {
        border-color: var(--teal);
        color: var(--teal-dark);
        background: #F0F9F6;
    }
    .stButton > button[kind="primary"] {
        background: var(--teal);
        border-color: var(--teal);
        color: white;
    }
    div[data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 14px;
        background: white;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }
    .stCaption { color: var(--muted); }
    @media (max-width: 900px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .hero { padding: 1.5rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError("models/model_metadata.json was not found.")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def build_selected_pipeline(model_name: str, hyperparams: dict):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeRegressor

    if model_name == "Linear Regression":
        return Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", LinearRegression()),
        ])
    if model_name == "Polynomial Regression (Degree 2, Ridge)":
        return Pipeline([
            ("preprocessor", build_preprocessor(poly_degree=2)),
            ("model", Ridge(alpha=float(hyperparams.get("alpha", 0.1)), random_state=RANDOM_STATE)),
        ])
    if model_name == "Decision Tree Regressor":
        return Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", DecisionTreeRegressor(
                max_depth=hyperparams.get("max_depth"),
                min_samples_leaf=int(hyperparams.get("min_samples_leaf", 2)),
                min_samples_split=int(hyperparams.get("min_samples_split", 2)),
                random_state=RANDOM_STATE,
            )),
        ])
    if model_name == "Random Forest Regressor":
        return Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=int(hyperparams.get("n_estimators", 250)),
                max_depth=hyperparams.get("max_depth"),
                min_samples_leaf=int(hyperparams.get("min_samples_leaf", 1)),
                random_state=RANDOM_STATE,
                n_jobs=1,
            )),
        ])
    raise ValueError(f"Unsupported model in metadata: {model_name}")


@st.cache_resource
def load_pipeline(metadata: dict):
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH), "Pre-trained pipeline", False
        except Exception as exc:
            fallback_reason = str(exc)
    else:
        fallback_reason = "Model artifact is missing."

    if not metadata or "best_model" not in metadata:
        raise RuntimeError(
            f"Unable to load model ({fallback_reason}) and metadata is unavailable."
        )

    from sklearn.model_selection import train_test_split

    frame = pd.read_csv(DATA_PATH)
    X = frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = frame[TARGET_COL]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    model = build_selected_pipeline(
        metadata["best_model"],
        metadata.get("best_model_hyperparameters", {}),
    )
    model.fit(X_train, y_train)
    return model, f"Compatibility rebuild: {metadata['best_model']}", True


def estimate_bill_illustrative_inr(units_kwh: float) -> tuple[float, float]:
    remaining = max(0.0, units_kwh)
    bill = 0.0
    slabs = [(100, 4.7), (200, 7.5), (200, 10.2), (float("inf"), 12.0)]
    for limit, rate in slabs:
        used = min(remaining, limit)
        bill += used * rate
        remaining -= used
        if remaining <= 0:
            break
    total = bill + 130.0
    return round(total * 0.94, 0), round(total * 1.06, 0)


def estimate_bill_custom_inr(units_kwh: float, rate: float, fixed: float) -> float:
    return round(max(0.0, units_kwh) * rate + fixed, 0)


def energy_tips(temp_c: float, appliances: int, season: str, predicted: float) -> list[str]:
    tips = []
    if temp_c >= 30 or season == "Summer":
        tips.append("Cooling is likely to be an important load. Use a moderate AC setpoint and keep filters clean.")
    if appliances >= 10:
        tips.append("Review standby loads and switch off devices that remain idle for long periods.")
    if season == "Winter" or temp_c <= 18:
        tips.append("Use water heaters only when needed and avoid leaving them powered continuously.")
    if predicted >= 550:
        tips.append("For a high-use household, review the largest loads first: cooling, water heating and refrigeration.")
    if not tips:
        tips.append("Maintain appliances, use LED lighting and monitor the next billing cycle against this estimate.")
    return tips


def format_params(params: dict | None) -> str:
    if not params:
        return "Default configuration"
    labels = {
        "alpha": "alpha",
        "max_depth": "max depth",
        "min_samples_leaf": "min leaf",
        "min_samples_split": "min split",
        "n_estimators": "trees",
    }
    return " · ".join(f"{labels.get(k, k)}: {v}" for k, v in params.items())


def set_preset(key: str) -> None:
    preset = PRESETS[key]
    for field in [
        "household_size",
        "previous_usage_kwh",
        "temperature_c",
        "appliance_count",
        "season",
    ]:
        st.session_state[field] = preset[field]
    st.session_state["active_preset"] = key


def init_state() -> None:
    defaults = {
        "household_size": 4,
        "previous_usage_kwh": 410.0,
        "temperature_c": 38.5,
        "appliance_count": 10,
        "season": "Summer",
        "active_preset": "family_summer",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def metric_card(label: str, value: str, foot: str = "") -> str:
    return (
        '<div class="mini-stat">'
        f'<div class="mini-stat-label">{label}</div>'
        f'<div class="mini-stat-value">{value}</div>'
        f'<div class="mini-stat-foot">{foot}</div>'
        '</div>'
    )


def dynamic_model_summary(metadata: dict) -> str:
    best_name = metadata["best_model"]
    rows = metadata.get("model_comparison", [])
    best = next((r for r in rows if r["Model"] == best_name), None)
    linear = next((r for r in rows if r["Model"] == "Linear Regression"), None)
    if best is None:
        return "The model comparison metadata is unavailable."

    params = format_params(metadata.get("best_model_hyperparameters", {}))
    summary = [
        f"**Selected model: {best_name}.** It was selected using the lowest mean outer cross-validation RMSE, not the test set.",
        f"Outer CV RMSE: **{best['CV_RMSE']:.2f} ± {best.get('CV_RMSE_STD', 0):.2f} kWh** · "
        f"Test MAE: **{best['Test_MAE']:.2f} kWh** · "
        f"Test RMSE: **{best['Test_RMSE']:.2f} kWh** · "
        f"Test R²: **{best['Test_R2']:.4f}**.",
        f"Final configuration: **{params}**.",
    ]
    if linear:
        reduction = (linear["CV_RMSE"] - best["CV_RMSE"]) / linear["CV_RMSE"] * 100
        summary.append(
            f"Relative to Linear Regression, the selected model reduced mean outer CV RMSE by **{reduction:.1f}%** on this synthetic benchmark."
        )
    return "\n\n".join(summary)


def safe_chart(path: Path, caption: str | None = None) -> None:
    if path.exists():
        st.image(str(path), use_container_width=True)
        if caption:
            st.caption(caption)
    else:
        st.info(f"Chart not found: {path.name}")


# ---------------------------------------------------------------------------
# Load model artifacts
# ---------------------------------------------------------------------------
try:
    metadata = load_metadata()
    pipeline, load_status, used_fallback = load_pipeline(metadata)
except Exception as exc:
    st.error(f"Unable to initialise the prediction system: {exc}")
    st.stop()

init_state()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
dataset_info = metadata.get("dataset", {})
best_name = metadata.get("best_model", "Selected model")
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-kicker">WattWise · Machine Learning Lab · Case Study 189</div>
        <div class="hero-title">Understand your household's energy forecast.</div>
        <p class="hero-copy">
            Explore how household size, recent electricity use, temperature, appliances
            and season shape an estimated monthly consumption.
        </p>
        <span class="hero-tag">Supervised learning · Regression · {dataset_info.get('total_records', 1000):,} synthetic records</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Viva preparation — integrated directly into the main dashboard
# ---------------------------------------------------------------------------
st.divider()
st.markdown('<div class="eyebrow">EXAM PREPARATION · CASE STUDY 189</div>', unsafe_allow_html=True)
st.markdown("## Viva guide — learn the project from the actual implementation")
st.markdown(
    '<p class="section-note">These learning sections are part of this dashboard. '
    'No separate page or sidebar is required. Select a topic below.</p>',
    unsafe_allow_html=True,
)
viva_tabs = st.tabs([
    "Formulas & derivations",
    "Four algorithms",
    "Nested CV",
    "Pipeline & parameters",
    "Viva traps",
    "Practical walkthrough",
])

with viva_tabs[0]:
    st.subheader("1. Linear Regression")
    st.markdown("For one input, the model predicts a straight line. With several inputs, it combines their weighted contributions.")
    st.latex(r"\hat{y}=b_0+b_1x_1+b_2x_2+\cdots+b_px_p")
    st.markdown("It learns coefficients by minimizing the Sum of Squared Errors (SSE):")
    st.latex(r"SSE=\sum_{i=1}^{n}(y_i-\hat{y}_i)^2")
    st.markdown("For simple one-feature regression, the least-squares solution is:")
    st.latex(r"b_1=\frac{\sum_i(x_i-\bar{x})(y_i-\bar{y})}{\sum_i(x_i-\bar{x})^2}")
    st.latex(r"b_0=\bar{y}-b_1\bar{x}")
    st.caption("Weights / coefficients describe feature contributions. The intercept is the baseline term.")

    st.divider()
    st.subheader("2. Polynomial Regression — Degree 2")
    st.markdown("Your four numeric inputs are household size (h), previous usage (p), temperature (t), and appliance count (a). Degree 2 generates:")
    st.latex(r"h,\ p,\ t,\ a,\ h^2,\ p^2,\ t^2,\ a^2")
    st.latex(r"hp,\ ht,\ ha,\ pt,\ pa,\ ta")
    st.markdown("That is **4 original + 4 squared + 6 pairwise interaction = 14 numeric features**. It creates new columns, not new household records.")
    st.latex(r"\hat y=b_0+\sum_{j=1}^{4}b_jx_j+\sum_{j=1}^{4}c_jx_j^2+\sum_{j<k}d_{jk}x_jx_k")
    st.info("Polynomial regression is curved in the original inputs, but it is still linear in the learned coefficients.")

    st.divider()
    st.subheader("3. Ridge Regression — alpha")
    st.latex(r"J(w)=\sum_{i=1}^{n}(y_i-\hat y_i)^2+\alpha\sum_{j=1}^{p}w_j^2")
    st.markdown("""
- First term: fit the observed training data.
- Second term: penalize large coefficients (L2 regularization).
- Small alpha: weaker penalty. Large alpha: stronger coefficient shrinking.
- Your selected **alpha is 0.1**, chosen during inner cross-validation.
""")
    st.warning("Alpha is a hyperparameter, not accuracy, a weight, a feature, or a learning rate. Ridge usually shrinks coefficients; it does not generally force them to zero.")

    st.divider()
    st.subheader("4. Decision Tree split")
    st.latex(r"MSE(S)=\frac{1}{|S|}\sum_{i\in S}(y_i-\bar y_S)^2")
    st.latex(r"\text{Weighted child MSE}=\frac{n_L}{n}MSE(L)+\frac{n_R}{n}MSE(R)")
    st.markdown("The tree chooses a feature and threshold that reduce weighted child error. A leaf predicts the mean target of the training rows in that leaf.")
    st.latex(r"\hat y_{\mathrm{leaf}}=\frac{200+220+240}{3}=220\ \mathrm{kWh}")

    st.divider()
    st.subheader("5. Random Forest")
    st.markdown("It trains multiple decision trees using bootstrap samples (sampling rows with replacement), then averages their outputs.")
    st.latex(r"\hat y_{\mathrm{RF}}(x)=\frac{1}{B}\sum_{b=1}^{B}T_b(x)")
    st.caption("Your Random Forest uses 250 trees. Averaging can reduce variance, but it is not guaranteed to beat every other model.")

    st.divider()
    st.subheader("6. Metrics — full worked example")
    demo = pd.DataFrame({"Actual y":[100,200,300],"Predicted ŷ":[110,190,330]})
    demo["Residual (actual − predicted)"]=demo["Actual y"]-demo["Predicted ŷ"]
    demo["Absolute error"]=demo["Residual (actual − predicted)"].abs()
    demo["Squared error"]=demo["Residual (actual − predicted)"]**2
    st.dataframe(demo,use_container_width=True,hide_index=True)
    st.markdown("**MAE — average absolute error:**")
    st.latex(r"MAE=\frac{10+10+30}{3}=16.67")
    st.markdown("**MSE — average squared error:**")
    st.latex(r"MSE=\frac{100+100+900}{3}=366.67")
    st.markdown("**RMSE — square root of MSE:**")
    st.latex(r"RMSE=\sqrt{366.67}\approx19.15")
    st.markdown("**R² — compare squared error with predicting the mean (200):**")
    st.latex(r"SSE=100+100+900=1100,\quad SST=10000+0+10000=20000")
    st.latex(r"R^2=1-\frac{SSE}{SST}=1-\frac{1100}{20000}=0.945")
    st.caption("MAE and RMSE are in kWh; MSE is in kWh². Lower MAE/RMSE is better. Higher R² is generally better; R² is not percentage accuracy. A positive residual means under-prediction; negative means over-prediction.")

with viva_tabs[1]:
    st.subheader("How each algorithm actually learns")
    with st.expander("A. Linear Regression — a best-fitting relationship",expanded=True):
        st.markdown("""
1. Take the inputs and known consumption targets.
2. Make predictions from current coefficients.
3. Calculate residuals: actual minus predicted.
4. Estimate coefficients that minimize squared residuals.
5. Use the learned equation for a new household.

**Strength:** fast, simple baseline, interpretable. **Limitation:** a basic linear relationship may miss curves.
""")
        st.code("model = LinearRegression()\nmodel.fit(X_train, y_train)\npredictions = model.predict(X_test)",language="python")
    with st.expander("B. Polynomial Regression + Ridge — your winner",expanded=True):
        st.markdown("""
1. Median-impute numeric inputs.
2. Generate original, squared and pairwise interaction columns.
3. Standardize the expanded numeric columns.
4. Impute missing season with the most frequent value and One-Hot Encode it.
5. Ridge learns coefficients while penalizing large values.

**Why it performed best on this synthetic dataset:** it can represent curved temperature behaviour and interactions such as temperature × appliance count.
""")
        st.code("PolynomialFeatures(degree=2, include_bias=False)\nRidge(alpha=0.1)",language="python")
        st.success("Selected model · Test MAE 16.88 kWh · Test RMSE 21.57 kWh · Test R² 0.9839")
    with st.expander("C. Decision Tree — learned questions / branches"):
        st.markdown("""
1. Consider a feature and threshold, for example temperature ≤ 30°C.
2. Divide training rows into left and right groups.
3. Calculate the weighted squared error remaining after the split.
4. Choose a split that reduces error and repeat.
5. A new household follows the questions to a leaf; the leaf predicts the mean target of its training rows.

**Strength:** captures non-linear rules and interactions. **Limitation:** a deep tree can memorize training examples.
""")
        st.code("max_depth=10\nmin_samples_split=5\nmin_samples_leaf=2\nrandom_state=42",language="python")
    with st.expander("D. Random Forest — many trees averaged"):
        st.markdown("""
1. Draw a bootstrap sample of training rows for each tree.
2. Train a decision tree on that sample.
3. Each tree predicts for the new household.
4. Average all tree predictions.

**Strength:** averaging can reduce variance. **Limitation:** more computation and less interpretability than one tree.
""")
        st.code("n_estimators=250\nmax_depth=None\nmin_samples_leaf=1\nn_jobs=1\nrandom_state=42",language="python")
        st.warning("Project nuance: max_features was not tuned; the installed Scikit-Learn default is 1.0 (all features considered at a split). Bootstrap is enabled by default.")
    st.dataframe(pd.DataFrame([
        {"Model":"Linear Regression","Learning mechanism":"Fits linear coefficients","Main trade-off":"Simple; may miss curves"},
        {"Model":"Polynomial Ridge","Learning mechanism":"Expands features, then fits penalized linear regression","Main trade-off":"Captures curves; requires regularization"},
        {"Model":"Decision Tree","Learning mechanism":"Learns threshold questions and leaves","Main trade-off":"Interpretable; deep trees may overfit"},
        {"Model":"Random Forest","Learning mechanism":"Averages many decision trees","Main trade-off":"Can be more stable; more computation"},
    ]),use_container_width=True,hide_index=True)

with viva_tabs[2]:
    st.subheader("Nested cross-validation — exact numbers from your project")
    st.markdown("**First split all 1,000 records:**")
    c1,c2=st.columns(2)
    c1.metric("Training portion · 80%","800 records")
    c2.metric("Final held-out test · 20%","200 records")
    st.markdown("**Outer 5-fold CV on the 800 training records:**")
    st.markdown("""
- Divide 800 into five folds of **160** records.
- In each round, train on **640** and validate on the other **160**.
- Every fold gets one turn as outer validation data.
""")
    folds=st.columns(5)
    for i,col in enumerate(folds,1):
        with col:
            st.metric(f"Outer fold {i}","160")
    st.markdown("**Inside one outer round — inner 5-fold tuning:**")
    st.markdown("""
- Current outer-training portion = **640**.
- Divide those 640 into five inner folds of **128**.
- Each inner round trains on **512** and validates on **128**.
- GridSearchCV compares hyperparameter settings using the inner validation RMSE.
- It then refits the selected setting on all **640** outer-training records.
- The selected estimator is scored on the untouched **160** outer-validation records.
""")
    st.info("**Inner CV = tune. Outer CV = evaluate the tuning process. Final 200-record test set = separate final evaluation.**")
    st.code("outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)\ninner_cv = KFold(n_splits=5, shuffle=True, random_state=42)\n\ntuned = GridSearchCV(pipeline, param_grid, cv=inner_cv,\n                     scoring='neg_root_mean_squared_error')\nouter_scores = cross_validate(tuned, X_train, y_train, cv=outer_cv,\n                              scoring=scoring)",language="python")
    st.markdown("""
**Why neg_root_mean_squared_error?** Scikit-Learn uses a higher-is-better scoring convention, so error scores are returned as negative numbers. The project negates them to report positive RMSE.

**After nested CV:** choose the model with the lowest mean outer-CV RMSE; tune the final configuration on all 800 training records; refit on all 800; evaluate once on the 200 held-out test records.
""")

with viva_tabs[3]:
    st.subheader("Preprocessing: what happens to the five inputs?")
    st.dataframe(pd.DataFrame([
        {"Column":"household_size","Type":"Numeric","Meaning":"Number of residents"},
        {"Column":"previous_usage_kwh","Type":"Numeric","Meaning":"Previous month's electricity use"},
        {"Column":"temperature_c","Type":"Numeric","Meaning":"Average ambient temperature"},
        {"Column":"appliance_count","Type":"Numeric","Meaning":"Active major appliances"},
        {"Column":"season","Type":"Categorical","Meaning":"Summer / Winter / Monsoon / Spring"},
        {"Column":"electricity_consumption_kwh","Type":"Target","Meaning":"Monthly consumption to predict"},
    ]),use_container_width=True,hide_index=True)
    left,right=st.columns(2)
    with left:
        st.markdown("**Numeric branch**")
        st.markdown("1. Median imputation\n2. Degree-2 polynomial expansion for Polynomial Ridge\n3. StandardScaler")
    with right:
        st.markdown("**Categorical branch**")
        st.markdown("1. Most-frequent imputation\n2. OneHotEncoder\n3. handle_unknown='ignore'")
    st.markdown("**ColumnTransformer** routes numeric and categorical columns through different branches. **Pipeline** chains preprocessing and the estimator. During cross-validation, each transformer is fitted only on the training fold.")
    st.latex(r"z=\frac{x-\mu_{\mathrm{train}}}{\sigma_{\mathrm{train}}}")
    st.caption("The mean and standard deviation are learned on training data and reused for validation/test/new records.")
    st.markdown("**Why One-Hot Encode season?** Season has no natural ranking. Encoding Summer=1, Winter=2 etc. would incorrectly imply an order.")
    st.subheader("Actual selected hyperparameters")
    st.dataframe(pd.DataFrame([
        {"Model":"Polynomial Ridge","Parameter":"alpha","Value":metadata.get("best_model_hyperparameters",{}).get("alpha",0.1),"Meaning":"Strength of L2 penalty"},
        {"Model":"Decision Tree","Parameter":"max_depth","Value":10,"Meaning":"Maximum split depth"},
        {"Model":"Decision Tree","Parameter":"min_samples_split","Value":5,"Meaning":"Minimum records in a node before it may split"},
        {"Model":"Decision Tree","Parameter":"min_samples_leaf","Value":2,"Meaning":"Minimum records in each leaf"},
        {"Model":"Random Forest","Parameter":"n_estimators","Value":250,"Meaning":"Number of trees"},
        {"Model":"Random Forest","Parameter":"max_depth","Value":"None","Meaning":"No explicit maximum depth"},
        {"Model":"Random Forest","Parameter":"min_samples_leaf","Value":1,"Meaning":"Minimum records in a leaf"},
        {"Model":"Random Forest","Parameter":"n_jobs","Value":1,"Meaning":"One worker for forest computations"},
    ]),use_container_width=True,hide_index=True)
    st.markdown("**Defaults / execution:** Random Forest min_samples_split was not tuned (default 2); max_features was not tuned (default 1.0); bootstrap is enabled by default. random_state=42 makes randomized operations reproducible. GridSearchCV uses n_jobs=-1; the Random Forest itself uses n_jobs=1.")
    st.subheader("Data leakage — examiner favourite")
    st.error("Wrong: calculate imputation values, scaling statistics or encoding from all 1,000 rows before the split. That leaks information from validation/test data.")
    st.success("Correct: split first. Fit preprocessing inside the Pipeline on each training fold, then transform its validation fold using the fitted transformer.")
    st.subheader("Important model deployment facts")
    st.markdown("""
- Joblib saves the **complete pipeline**: preprocessing + estimator.
- Streamlit loads that pipeline and calls predict for new inputs; it does not retrain for every prediction.
- Permutation feature importance measures how much model error increases when a feature is shuffled. It measures reliance, **not causation**.
- The dataset contains 1,000 synthetic records. Strong scores on synthetic data do not prove real-world meter accuracy.
""")

with viva_tabs[4]:
    st.subheader("24 examiner traps — read the explanation, not just the answer")
    traps = [
        ("Does R² = 0.9839 mean 98.39% accuracy?","No. It means squared error is 98.39% lower than the mean-prediction baseline on this test set. It is not the percentage of correct predictions."),
        ("Was the winner selected by test RMSE?","No. It was selected using the lowest mean outer-CV RMSE. The 200-record test set was held aside for final evaluation."),
        ("Is the outer fold the final test set?","No. Outer validation folds come from the 800 training records. The final 200 test records are separate."),
        ("Does inner CV use the outer validation fold?","No. Inner CV uses only the current outer-training portion. Outer validation stays untouched until scoring."),
        ("Why does each fold get a turn as validation?","Every record in the training portion is used for validation once, reducing dependence on one lucky split."),
        ("Why K = 5?","It balances training-set size per round and computation. Five is a practical choice, not a universal law."),
        ("Why shuffle=True and random_state=42?","Shuffling mixes independent observations before fold creation. random_state makes splits reproducible. Time-series data usually needs chronological splitting instead."),
        ("Is Polynomial Regression non-linear?","It is non-linear in original inputs but linear in the learned coefficients after feature expansion."),
        ("What does degree 2 create?","Original numeric columns, their squares and pairwise products. It does not create new rows or target labels."),
        ("Is alpha the weight?","No. Weights are learned coefficients. Alpha is a hyperparameter controlling Ridge's penalty strength."),
        ("Is regression intercept/bias the same as bias in bias-variance?","No. Equation bias means intercept. Bias in bias-variance refers to error from overly simplistic assumptions."),
        ("Why scale numeric features for Ridge?","The L2 penalty acts on coefficient sizes. Scaling gives numeric features comparable scales so the penalty is more balanced."),
        ("Do Decision Trees need StandardScaler?","Usually not. Threshold-based splits generally do not depend on feature scale. This project uses a shared preprocessor that also scales numeric columns."),
        ("Does Random Forest always beat a Decision Tree?","No. Averaging can reduce variance, but performance depends on the dataset, features and hyperparameters."),
        ("Does n_estimators=250 mean 250 layers?","No. It means 250 separate decision trees."),
        ("What does max_depth=None mean?","No explicit maximum depth is imposed. Other stopping rules and available data still limit growth."),
        ("min_samples_split vs min_samples_leaf?","min_samples_split is the minimum records at a node before it may split. min_samples_leaf is the minimum records allowed in each resulting leaf."),
        ("What does n_jobs do?","It controls computational parallelism, not the learning rule. -1 means all available CPU cores; 1 means one worker."),
        ("Can we prove overfitting from the metadata?","Not conclusively. Training scores are missing. Similar CV and test errors are reassuring, but do not replace train-vs-test scores."),
        ("Why use synthetic data?","It provides a controlled academic dataset. Good scores on it do not establish real-world accuracy on meter readings."),
        ("Does feature importance prove temperature causes consumption?","No. Permutation importance measures predictive reliance, not causation."),
        ("Why save the entire pipeline with Joblib?","It preserves learned preprocessing and the estimator together, so new inputs are transformed consistently."),
        ("Does Streamlit retrain for every prediction?","No. It loads the saved pipeline and performs inference on the user's input."),
        ("Why neg_root_mean_squared_error?","Scikit-Learn follows higher-is-better scoring, so error metrics are negated. The project converts them back to positive RMSE."),
    ]
    for question,answer in traps:
        with st.expander(question):
            st.write(answer)
    st.warning("Admit the limitations honestly: synthetic data; no real-meter accuracy guarantee; feature importance is not causation; validate on representative real data before deployment.")

with viva_tabs[5]:
    st.subheader("Practical sequence — from CSV to a new prediction")
    st.markdown("Recognise this flow: load → split → preprocess inside a Pipeline → fit → evaluate → save the full pipeline → load → predict.")
    st.code("import pandas as pd\nimport joblib\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import Ridge\nfrom sklearn.pipeline import Pipeline\nfrom sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score\nfrom src.train_models import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COL, build_preprocessor\n\ndf = pd.read_csv('data/electricity_consumption.csv')\nX = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]\ny = df[TARGET_COL]\n\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size=0.20, random_state=42\n)\nmodel = Pipeline([\n    ('preprocessor', build_preprocessor(poly_degree=2)),\n    ('model', Ridge(alpha=0.1, random_state=42))\n])\nmodel.fit(X_train, y_train)\npredictions = model.predict(X_test)\nprint('MAE:', mean_absolute_error(y_test, predictions))\nprint('RMSE:', root_mean_squared_error(y_test, predictions))\nprint('R2:', r2_score(y_test, predictions))\n\njoblib.dump(model, 'demo_pipeline.joblib')\nloaded_model = joblib.load('demo_pipeline.joblib')\nnew_household = pd.DataFrame([{\n    'household_size': 4, 'previous_usage_kwh': 410.0,\n    'temperature_c': 38.5, 'appliance_count': 10, 'season': 'Summer'\n}])\nprint('Predicted kWh:', loaded_model.predict(new_household)[0])",language="python")
    st.info("Selected-model results on the held-out synthetic test set: **MAE 16.88 kWh · RMSE 21.57 kWh · R² 0.9839**. This does not establish real-world meter accuracy.")
    st.subheader("60-second explanation")
    st.write("My project predicts monthly household electricity consumption in kWh using household size, previous usage, temperature, appliance count and season. It is supervised regression because the target is continuous. I used 1,000 synthetic records, with 800 for training and 200 held out for final testing. I compared Linear Regression, Polynomial Regression with Ridge, Decision Tree and Random Forest. Nested 5-fold cross-validation tuned settings in the inner loop and evaluated model selection in the outer loop. Polynomial Ridge had the lowest mean outer-CV RMSE. On the held-out synthetic test set, it achieved MAE 16.88 kWh, RMSE 21.57 kWh and R² 0.9839. I saved the full preprocessing-and-model pipeline with Joblib and use it in Streamlit. Since the data is synthetic, these results do not prove real-world accuracy.")

# ---------------------------------------------------------------------------
# Household scenario selection
# ---------------------------------------------------------------------------
st.markdown('<div class="eyebrow">01 / HOUSEHOLD PROFILE</div>', unsafe_allow_html=True)
st.markdown("## Start with a household scenario")
st.markdown(
    '<p class="section-note">Choose a ready-made example or adjust the inputs below. '
    'The forecast updates using the saved machine-learning pipeline.</p>',
    unsafe_allow_html=True,
)

preset_cols = st.columns(3)
for col, key in zip(preset_cols, PRESETS):
    preset = PRESETS[key]
    with col:
        st.markdown(
            f'<div class="preset-card"><div class="preset-card-title">{preset["label"]}</div>'
            f'<div class="preset-card-copy">{preset["description"]}</div></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Use this profile",
            key=f"use_{key}",
            type="primary" if st.session_state["active_preset"] == key else "secondary",
            use_container_width=True,
            on_click=set_preset,
            args=(key,),
        )

with st.container(border=True):
    controls = st.columns([0.85, 1.15, 0.9, 1.0, 0.9])
    with controls[0]:
        household_size = st.slider(
            "People", 1, 8, step=1, key="household_size",
            help="Number of people living in the household.",
        )
    with controls[1]:
        previous_usage = st.number_input(
            "Previous use (kWh)", min_value=60.0, max_value=1000.0,
            step=10.0, key="previous_usage_kwh",
        )
    with controls[2]:
        temperature = st.slider(
            "Temperature (°C)", 10.0, 45.0, step=0.5, key="temperature_c",
        )
    with controls[3]:
        appliances = st.slider(
            "Active appliances", 2, 18, step=1, key="appliance_count",
        )
    with controls[4]:
        season = st.selectbox(
            "Season", ["Summer", "Monsoon", "Winter", "Spring"], key="season",
        )

    with st.expander("Optional electricity tariff estimate"):
        tariff_mode = st.radio(
            "Estimate type",
            ["Illustrative example", "Enter my tariff"],
            horizontal=True,
        )
        custom_rate = 8.0
        custom_fixed = 130.0
        if tariff_mode == "Enter my tariff":
            t1, t2 = st.columns(2)
            with t1:
                custom_rate = st.number_input(
                    "Your unit rate (₹/kWh)", min_value=0.1,
                    max_value=50.0, value=8.0, step=0.25,
                )
            with t2:
                custom_fixed = st.number_input(
                    "Fixed monthly charge (₹)", min_value=0.0,
                    max_value=5000.0, value=130.0, step=10.0,
                )

input_frame = pd.DataFrame([{
    "household_size": int(household_size),
    "previous_usage_kwh": float(previous_usage),
    "temperature_c": float(temperature),
    "appliance_count": int(appliances),
    "season": season,
}])
predicted = float(pipeline.predict(input_frame)[0])
change = predicted - float(previous_usage)
change_pct = change / max(float(previous_usage), 1.0) * 100
daily_avg = predicted / 30.0

if tariff_mode == "Enter my tariff":
    bill_text = f"₹{estimate_bill_custom_inr(predicted, custom_rate, custom_fixed):,.0f}"
    bill_note = "Calculated from the tariff values you entered."
else:
    low, high = estimate_bill_illustrative_inr(predicted)
    bill_text = f"₹{low:,.0f}–{high:,.0f}"
    bill_note = "Illustrative only; not an official utility bill."

# ---------------------------------------------------------------------------
# Forecast overview and navigation
# ---------------------------------------------------------------------------
st.markdown('<div class="eyebrow">02 / FORECAST</div>', unsafe_allow_html=True)
st.markdown("## Your estimated monthly consumption")
forecast_cols = st.columns([1.35, 1, 1, 1])
with forecast_cols[0]:
    st.markdown(
        f"""
        <div class="forecast-card">
            <div class="forecast-label">Estimated monthly consumption</div>
            <div class="forecast-value">{predicted:,.1f}</div>
            <div class="forecast-unit">kilowatt-hours · kWh</div>
            <div class="forecast-meta">Powered by {best_name}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with forecast_cols[1]:
    st.markdown(metric_card("CHANGE VS. PREVIOUS MONTH", f"{change:+,.1f} kWh", f"{change_pct:+.1f}% relative to previous use"), unsafe_allow_html=True)
with forecast_cols[2]:
    st.markdown(metric_card("AVERAGE PER DAY", f"{daily_avg:,.1f} kWh", "Based on a 30-day month"), unsafe_allow_html=True)
with forecast_cols[3]:
    st.markdown(metric_card("ESTIMATED BILL", bill_text, bill_note), unsafe_allow_html=True)

st.markdown(
    f'<div class="disclaimer"><strong>Dataset transparency.</strong> This model was trained on '
    f'{dataset_info.get("total_records", 1000):,} synthetically generated records for an academic case study. '
    f'Its scores describe performance on this generated dataset and do not establish accuracy on real household meter data. '
    f'Bill values are illustrative unless you provide a verified local tariff.</div>',
    unsafe_allow_html=True,
)

tab_overview, tab_models, tab_insights = st.tabs(
    ["Forecast details", "Model evaluation", "Consumption drivers"]
)

with tab_overview:
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown("### What is shaping this estimate?")
        st.markdown(
            '<p class="section-note">The forecast uses five household inputs. '
            'These are the values currently being passed to the fitted model.</p>',
            unsafe_allow_html=True,
        )
        profile = pd.DataFrame([
            ("People in household", f"{household_size}"),
            ("Previous monthly use", f"{previous_usage:,.1f} kWh"),
            ("Average temperature", f"{temperature:.1f} °C"),
            ("Active appliances", f"{appliances}"),
            ("Season", season),
        ], columns=["Input", "Current value"])
        st.dataframe(profile, use_container_width=True, hide_index=True)
    with right:
        st.markdown("### Practical energy observations")
        for tip in energy_tips(temperature, appliances, season, predicted):
            st.markdown(f'<div class="insight">{tip}</div>', unsafe_allow_html=True)
        st.caption("These are general observations, not personalised engineering or tariff advice.")

    st.divider()
    st.markdown("### What-if analysis")
    st.markdown(
        '<p class="section-note">Change one input at a time. All other household details stay fixed, '
        'and each scenario is evaluated by the same selected model.</p>',
        unsafe_allow_html=True,
    )
    app_reduction = min(2, max(0, appliances - 2))
    prev_reduction = min(50.0, max(0.0, previous_usage - 60.0))
    scenarios = [
        (
            "Warmer conditions",
            {**input_frame.iloc[0].to_dict(), "temperature_c": float(min(45.0, temperature + 4.0))},
            f"Temperature +{min(4.0, 45.0 - temperature):.1f} °C",
        ),
        (
            "Fewer appliances",
            {**input_frame.iloc[0].to_dict(), "appliance_count": int(appliances - app_reduction)},
            f"{app_reduction} fewer appliances",
        ),
        (
            "Lower previous usage",
            {**input_frame.iloc[0].to_dict(), "previous_usage_kwh": float(previous_usage - prev_reduction)},
            f"Previous use −{prev_reduction:.0f} kWh",
        ),
    ]
    scenario_frame = pd.DataFrame([item[1] for item in scenarios])
    scenario_predictions = pipeline.predict(scenario_frame)
    scenario_cols = st.columns(3)
    for col, (title, _, detail), value in zip(scenario_cols, scenarios, scenario_predictions):
        delta = float(value) - predicted
        with col:
            st.markdown(
                f"""
                <div class="scenario-card">
                    <div class="scenario-title">{title}</div>
                    <div class="scenario-value">{float(value):,.1f} kWh</div>
                    <div class="scenario-delta">{delta:+,.1f} kWh vs. current estimate</div>
                    <div class="scenario-detail">{detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab_models:
    st.markdown('<div class="eyebrow">MODEL BENCHMARK</div>', unsafe_allow_html=True)
    st.markdown("### Comparing the four regression approaches")
    cfg = metadata.get("experiment_config", {})
    st.markdown(
        f'<p class="section-note">Nested validation: {cfg.get("outer_cv_folds", 5)} outer folds × '
        f'{cfg.get("inner_cv_folds", 5)} inner tuning folds on the training split. '
        f'Model selection uses outer CV RMSE; the held-out test set is reserved for final evaluation.</p>',
        unsafe_allow_html=True,
    )
    comparison = metadata.get("model_comparison", [])
    table_rows = []
    for row in comparison:
        table_rows.append({
            "Regression model": row["Model"],
            "CV MAE (kWh)": row["CV_MAE"],
            "CV RMSE (kWh)": f'{row["CV_RMSE"]:.2f} ± {row.get("CV_RMSE_STD", 0):.2f}',
            "CV R²": row["CV_R2"],
            "Test MAE (kWh)": row["Test_MAE"],
            "Test RMSE (kWh)": row["Test_RMSE"],
            "Test R²": row["Test_R2"],
        })
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
    # Render model-selection prose as Markdown so emphasis and metrics remain readable.
    st.markdown(dynamic_model_summary(metadata))
    st.markdown("### Visual model comparison")
    safe_chart(GRAPHS / "04_model_comparison.png")
    safe_chart(GRAPHS / "05_actual_vs_predicted.png", "Points closer to the diagonal indicate predictions closer to observed test values.")
    with st.expander("View selected model configuration"):
        st.json(metadata.get("best_model_hyperparameters", {}))

with tab_insights:
    st.markdown('<div class="eyebrow">MODEL INTERPRETATION</div>', unsafe_allow_html=True)
    st.markdown("### Which inputs matter most?")
    st.markdown(
        '<p class="section-note">Permutation importance measures how much the model error increases '
        'when one feature is shuffled. A larger increase means the model relied more on that feature '
        'for this held-out dataset.</p>',
        unsafe_allow_html=True,
    )
    importance = metadata.get("feature_importance", [])
    if importance:
        top = importance[0]
        second = importance[1] if len(importance) > 1 else None
        st.markdown(
            f'<div class="insight"><strong>{top["Feature_Label"]}</strong> is the largest measured driver '
            f'({top["Importance_Pct"]:.2f}%). '
            + (f'{second["Feature_Label"]} follows at {second["Importance_Pct"]:.2f}%.' if second else '')
            + '</div>',
            unsafe_allow_html=True,
        )
    safe_chart(GRAPHS / "07_feature_importance.png")
    st.divider()
    st.markdown("### Relationships and prediction errors")
    chart_cols = st.columns(2)
    with chart_cols[0]:
        safe_chart(GRAPHS / "02_correlation_heatmap.png", "Correlation is association, not proof of causation.")
    with chart_cols[1]:
        safe_chart(GRAPHS / "03_seasonal_consumption.png", "Seasonal distributions and the temperature-consumption pattern in the generated data.")
    safe_chart(GRAPHS / "06_residuals_analysis.png", "Residual = actual consumption − predicted consumption. Patterns may indicate systematic model error.")
    with st.expander("How to read MAE, RMSE and R²"):
        st.markdown(
            """
            - **MAE:** Average absolute prediction error, expressed in kWh. Lower is better.
            - **RMSE:** Square-root of average squared error. It penalises larger errors more strongly. Lower is better.
            - **R²:** Proportion of target variation explained by the model relative to a mean baseline. Higher is generally better; it is not a percentage of predictions that are correct.
            """
        )

# ---------------------------------------------------------------------------
# Project information and model status
# ---------------------------------------------------------------------------
with st.expander("About this academic project"):
    d1, d2 = st.columns(2)
    with d1:
        st.markdown(
            f"""
            **Case Study 189 — Electricity Consumption Prediction**

            - Dataset records: {dataset_info.get('total_records', 1000):,}
            - Training / test split: {dataset_info.get('train_records', 800)} / {dataset_info.get('test_records', 200)}
            - Selected model: {best_name}
            - Pipeline status: {load_status}
            """
        )
    with d2:
        st.markdown(
            """
            **How the application works**

            1. Household inputs are collected.
            2. The saved Scikit-Learn pipeline performs preprocessing.
            3. The selected regression model estimates monthly kWh.
            4. The interface displays the estimate and model diagnostics.
            """
        )
    if used_fallback:
        st.warning("The saved model could not be loaded. The app rebuilt the selected estimator from the training split.")

st.markdown(
    '<div class="footer-line">WattWise · Academic machine-learning demonstration · Case Study 189</div>',
    unsafe_allow_html=True,
)
