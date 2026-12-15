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
# Direct navigation to the separate viva guide page
# ---------------------------------------------------------------------------
st.page_link(
    "pages/2_Viva_Guide.py",
    label="Open Viva Guide — formulas, algorithms, nested CV and examiner questions",
    icon="🎓",
    use_container_width=True,
)
st.caption("The Viva Guide is a separate page; use this link to open it without needing the sidebar.")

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
