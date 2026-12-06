"""
Electricity Consumption Prediction System — Streamlit Web Application
Case Study No. 189 | Machine Learning Fundamentals (B.Tech CSE, Sem III)

Loads the saved Scikit-Learn regression pipeline (Joblib) and predicts monthly
residential electricity consumption (kWh) with demo presets, live what-if
sensitivity analysis, illustrative or custom tariff bill estimates, and dynamic
four-model / feature-importance analytics synchronized with model_metadata.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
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

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Electricity Consumption Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "electricity_consumption_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
DATA_PATH = PROJECT_ROOT / "data" / "electricity_consumption.csv"
GRAPHS_DIR = PROJECT_ROOT / "graphs"

DEMO_PRESETS = {
    "small_spring": {
        "label": "Small Apartment — Spring",
        "household_size": 2,
        "previous_usage_kwh": 190.0,
        "temperature_c": 24.0,
        "appliance_count": 5,
        "season": "Spring",
    },
    "family_summer": {
        "label": "Family Home — Peak Summer",
        "household_size": 4,
        "previous_usage_kwh": 410.0,
        "temperature_c": 38.5,
        "appliance_count": 10,
        "season": "Summer",
    },
    "large_winter": {
        "label": "Large Household — Winter",
        "household_size": 6,
        "previous_usage_kwh": 560.0,
        "temperature_c": 15.0,
        "appliance_count": 14,
        "season": "Winter",
    },
}

# ---------------------------------------------------------------------------
# Clean, Editorial Light-Theme CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1160px;
        }
        .hero-box {
            background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.4rem 1.75rem;
            margin-bottom: 1.4rem;
        }
        .hero-title {
            font-size: 1.8rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.35rem 0;
        }
        .hero-sub {
            font-size: 0.96rem;
            color: #475569;
            margin: 0;
        }
        .result-card {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-left: 5px solid #2563EB;
            border-radius: 12px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .result-label {
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .result-value {
            font-size: 2.35rem;
            font-weight: 800;
            color: #1E3A8A;
            line-height: 1.15;
        }
        .badge {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 0.45rem;
        }
        .badge-low { background: #D1FAE5; color: #065F46; }
        .badge-med { background: #FEF3C7; color: #92400E; }
        .badge-high { background: #FEE2E2; color: #991B1B; }
        .whatif-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.9rem 1rem;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.45rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Metadata & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_metadata() -> dict:
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def build_selected_pipeline(model_name: str, hyperparams: dict):
    """
    Reconstruct the exact selected Scikit-Learn Pipeline architecture and
    tuned hyperparameters recorded in model_metadata.json.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeRegressor

    if model_name == "Linear Regression":
        return Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", LinearRegression()),
            ]
        )
    if model_name == "Polynomial Regression (Degree 2, Ridge)":
        alpha = float(hyperparams.get("alpha", 0.1))
        return Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(poly_degree=2)),
                ("model", Ridge(alpha=alpha, random_state=RANDOM_STATE)),
            ]
        )
    if model_name == "Decision Tree Regressor":
        return Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "model",
                    DecisionTreeRegressor(
                        max_depth=hyperparams.get("max_depth"),
                        min_samples_leaf=int(hyperparams.get("min_samples_leaf", 2)),
                        min_samples_split=int(hyperparams.get("min_samples_split", 2)),
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
    if model_name == "Random Forest Regressor":
        return Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=int(hyperparams.get("n_estimators", 250)),
                        max_depth=hyperparams.get("max_depth"),
                        min_samples_leaf=int(hyperparams.get("min_samples_leaf", 1)),
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported selected model in metadata: {model_name}")


@st.cache_resource
def load_pipeline(metadata: dict):
    """
    Load the serialized Joblib pipeline. If incompatible with the runtime
    environment, retrain the EXACT same selected model architecture and
    hyperparameters from the training split rather than substituting another model.
    """
    if MODEL_PATH.exists():
        try:
            loaded = joblib.load(MODEL_PATH)
            return loaded, "Loaded pre-trained Joblib pipeline", False
        except Exception as exc:
            fallback_reason = str(exc)
    else:
        fallback_reason = "Serialized model file not found"

    if not metadata or "best_model" not in metadata:
        raise RuntimeError(
            f"Could not load model ({fallback_reason}) and model_metadata.json is missing."
        )

    from sklearn.model_selection import train_test_split

    best_model_name = metadata["best_model"]
    hyperparams = metadata.get("best_model_hyperparameters", {})
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    rebuilt_pipe = build_selected_pipeline(best_model_name, hyperparams)
    rebuilt_pipe.fit(X_train, y_train)
    return (
        rebuilt_pipe,
        f"Rebuilt exact {best_model_name} from training split (compatibility fallback)",
        True,
    )


def estimate_bill_illustrative_inr(units_kwh: float) -> tuple[float, float]:
    """
    Illustrative tiered slab estimate in INR for educational demonstration only.
    Does not represent an official electricity-provider tariff.
    """
    remaining = max(0.0, units_kwh)
    bill = 0.0
    slabs = [(100, 4.7), (200, 7.5), (200, 10.2), (float("inf"), 12.0)]
    for limit, rate in slabs:
        used = min(remaining, limit)
        bill += used * rate
        remaining -= used
        if remaining <= 0:
            break
    fixed_charge = 130.0
    total = bill + fixed_charge
    return round(total * 0.94, 0), round(total * 1.06, 0)


def estimate_bill_custom_inr(
    units_kwh: float, rate_per_kwh: float, fixed_charge_inr: float
) -> float:
    """Compute a monthly bill estimate from a user-supplied local tariff."""
    return round(max(0.0, units_kwh) * rate_per_kwh + fixed_charge_inr, 0)


def get_energy_tips(
    temp_c: float, appliances: int, season: str, predicted_kwh: float
) -> list[str]:
    tips = []
    if temp_c >= 30.0 or season == "Summer":
        tips.append(
            "Set AC temperature to 24–26 °C instead of 18–20 °C — each degree higher typically reduces cooling power draw."
        )
    if appliances >= 10:
        tips.append(
            "Use smart power strips or switch off idle appliances at the wall socket to cut phantom standby consumption."
        )
    if season == "Winter" or temp_c <= 18.0:
        tips.append(
            "Run water heaters (geysers) for 10–15 minutes only before use and keep the thermostat around 50–55 °C."
        )
    if predicted_kwh >= 550:
        tips.append(
            "High monthly load detected: prioritize 5-star BEE-rated inverter ACs, BLDC ceiling fans, and LED lighting."
        )
    if not tips:
        tips.append(
            "Predicted usage is well balanced — maintain clean AC filters and run heavy appliances during off-peak hours."
        )
    return tips


def init_session_state() -> None:
    defaults = {
        "household_size": 4,
        "previous_usage_kwh": 410.0,
        "temperature_c": 38.5,
        "appliance_count": 10,
        "season": "Summer",
        "active_preset": "Family Home — Peak Summer",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_key: str) -> None:
    preset = DEMO_PRESETS[preset_key]
    st.session_state["household_size"] = preset["household_size"]
    st.session_state["previous_usage_kwh"] = preset["previous_usage_kwh"]
    st.session_state["temperature_c"] = preset["temperature_c"]
    st.session_state["appliance_count"] = preset["appliance_count"]
    st.session_state["season"] = preset["season"]
    st.session_state["active_preset"] = preset["label"]


def format_hyperparams(params: dict | None) -> str:
    if not params:
        return "Default"
    short_keys = {
        "alpha": "alpha",
        "max_depth": "max_depth",
        "min_samples_leaf": "min_leaf",
        "min_samples_split": "min_split",
        "n_estimators": "n_trees",
    }
    return ", ".join(f"{short_keys.get(k, k)}={v}" for k, v in params.items())


def build_dynamic_selection_summary(metadata: dict) -> str:
    """Generate model-selection explanation dynamically from model_metadata.json."""
    best_name = metadata.get("best_model", "Selected Model")
    rows = metadata.get("model_comparison", [])
    best_row = next((r for r in rows if r["Model"] == best_name), None)
    lr_row = next((r for r in rows if r["Model"] == "Linear Regression"), None)
    dt_row = next((r for r in rows if r["Model"] == "Decision Tree Regressor"), None)
    rf_row = next((r for r in rows if r["Model"] == "Random Forest Regressor"), None)
    poly_row = next(
        (r for r in rows if r["Model"] == "Polynomial Regression (Degree 2, Ridge)"), None
    )

    if not best_row:
        return "Model comparison metadata unavailable."

    hyper_str = format_hyperparams(metadata.get("best_model_hyperparameters", {}))
    lines = [
        f"**Why `{best_name}` was selected (by lowest Outer 5-Fold CV RMSE):**",
        f"- **Selection Criterion (Leakage-Free):** Using Nested Cross-Validation (`5` outer folds × `5` inner tuning folds on the 800-row training split), **{best_name}** achieved the lowest mean outer CV RMSE of **{best_row['CV_RMSE']:.2f} ± {best_row.get('CV_RMSE_STD', 0):.2f} kWh** (CV R² = **{best_row['CV_R2']:.4f}**).",
        f"- **Untouched Test Performance:** On the held-out 20% test set (`200` households), it achieved Test MAE = **{best_row['Test_MAE']:.2f} kWh**, Test RMSE = **{best_row['Test_RMSE']:.2f} kWh**, and Test R² = **{best_row['Test_R2']:.4f}** with tuned configuration `{hyper_str}`.",
    ]

    if lr_row and lr_row["Model"] != best_name:
        cv_drop = ((lr_row["CV_RMSE"] - best_row["CV_RMSE"]) / lr_row["CV_RMSE"]) * 100.0
        test_drop = ((lr_row["Test_RMSE"] - best_row["Test_RMSE"]) / lr_row["Test_RMSE"]) * 100.0
        lines.append(
            f"- **vs. Linear Regression:** Plain Linear Regression (Outer CV RMSE `{lr_row['CV_RMSE']:.2f} kWh`, Test RMSE `{lr_row['Test_RMSE']:.2f} kWh`) underfits non-linear cooling/heating curves and temperature × appliance interactions. The selected model reduces Outer CV RMSE by **{cv_drop:.1f}%** and Test RMSE by **{test_drop:.1f}%**."
        )

    if poly_row and best_name == "Polynomial Regression (Degree 2, Ridge)":
        lines.append(
            "- **Why Degree-2 Polynomial + Ridge Excels Here:** Applying `PolynomialFeatures(degree=2)` to standardized numeric inputs directly models smooth quadratic thermal surges (`temperature_c²`) and cross-terms (`temperature_c × appliance_count`, `temperature_c × household_size`), while `Ridge` regularization controls multicollinearity."
        )

    if dt_row and rf_row:
        lines.append(
            f"- **vs. Tree Ensembles:** A single Decision Tree Regressor (Outer CV RMSE `{dt_row['CV_RMSE']:.2f} kWh`, Test RMSE `{dt_row['Test_RMSE']:.2f} kWh`) has higher variance across folds, while Random Forest Regressor (Outer CV RMSE `{rf_row['CV_RMSE']:.2f} kWh`, Test RMSE `{rf_row['Test_RMSE']:.2f} kWh`) reduces tree variance via bagging but still approximates smooth continuous curves with step functions."
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Initialize State & Load Artifacts
# ---------------------------------------------------------------------------
init_session_state()
metadata = load_metadata()
pipeline, load_status, used_fallback = load_pipeline(metadata)

# ---------------------------------------------------------------------------
# Sidebar — Demo Presets, Household Inputs & Tariff Settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Demo Presets")
    st.caption("Load a representative household profile in one click:")
    for key, preset in DEMO_PRESETS.items():
        st.button(
            preset["label"],
            key=f"preset_{key}",
            on_click=apply_preset,
            args=(key,),
            width="stretch",
        )

    st.divider()
    st.header("Household Details")
    st.caption(f"Current profile: **{st.session_state['active_preset']}**")

    household_size = st.slider(
        "Household Size (Members)",
        min_value=1,
        max_value=8,
        step=1,
        key="household_size",
        help="Total number of people living in the household.",
    )
    previous_usage = st.number_input(
        "Previous Month Usage (kWh)",
        min_value=60.0,
        max_value=1000.0,
        step=10.0,
        key="previous_usage_kwh",
        help="Electricity units consumed in the previous billing cycle.",
    )
    season = st.selectbox(
        "Season",
        options=["Summer", "Monsoon", "Winter", "Spring"],
        key="season",
        help="Current seasonal condition affecting cooling or heating demand.",
    )
    temperature_c = st.slider(
        "Average Ambient Temperature (°C)",
        min_value=10.0,
        max_value=45.0,
        step=0.5,
        key="temperature_c",
        help="Average monthly ambient temperature in your city.",
    )
    appliance_count = st.slider(
        "Major Appliances Count",
        min_value=2,
        max_value=18,
        step=1,
        key="appliance_count",
        help="Number of active major appliances (AC, fridge, geyser, TV, washer, etc.).",
    )

    with st.expander("Bill Tariff Settings (Optional)", expanded=False):
        tariff_mode = st.radio(
            "Tariff Mode",
            options=["Illustrative Slab Estimate", "Custom Local Tariff"],
            index=0,
            help="Use the illustrative slab estimate or supply a verified local utility tariff.",
        )
        custom_rate_inr = 8.0
        custom_fixed_inr = 130.0
        if tariff_mode == "Custom Local Tariff":
            custom_rate_inr = st.number_input(
                "Verified Unit Rate (₹/kWh)",
                min_value=1.0,
                max_value=25.0,
                value=8.0,
                step=0.25,
            )
            custom_fixed_inr = st.number_input(
                "Monthly Fixed Charge (₹)",
                min_value=0.0,
                max_value=1000.0,
                value=130.0,
                step=10.0,
            )

    st.divider()
    if used_fallback:
        st.warning(f"Model Status: {load_status}")
    else:
        st.caption(f"Model Status: {load_status}")
    if metadata:
        st.caption(f"Active Model: **{metadata.get('best_model', 'N/A')}**")
        st.caption(f"Params: `{format_hyperparams(metadata.get('best_model_hyperparameters'))}`")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">⚡ Residential Electricity Consumption Predictor</p>
        <p class="hero-sub">
            Machine Learning Regression System (Case Study No. 189) — Predict monthly household energy
            usage (kWh) from previous consumption, ambient temperature, household size, appliance count, and season.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_models, tab_insights = st.tabs(
    ["🔮 Predict & What-If Analysis", "📊 Four-Model Comparison", "🔍 Feature & Error Analysis"]
)

# --- TAB 1: PREDICTION & WHAT-IF ---
with tab_predict:
    base_input = {
        "household_size": int(household_size),
        "previous_usage_kwh": float(previous_usage),
        "temperature_c": float(temperature_c),
        "appliance_count": int(appliance_count),
        "season": season,
    }
    input_df = pd.DataFrame([base_input])

    predicted_kwh = float(pipeline.predict(input_df)[0])
    delta_kwh = predicted_kwh - float(previous_usage)
    delta_pct = (delta_kwh / max(float(previous_usage), 1.0)) * 100.0

    if predicted_kwh < 330:
        tier_label, tier_cls = "Low Consumption Tier", "badge-low"
    elif predicted_kwh < 540:
        tier_label, tier_cls = "Moderate Consumption Tier", "badge-med"
    else:
        tier_label, tier_cls = "High Consumption Tier", "badge-high"

    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Estimated Monthly Consumption</div>
                <div class="result-value">{predicted_kwh:.1f} kWh</div>
                <span class="badge {tier_cls}">{tier_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("vs. Last Month", f"{delta_kwh:+.1f} kWh", f"{delta_pct:+.1f}%")
        m2.metric("Daily Average", f"{predicted_kwh / 30.0:.1f} kWh/day")
        if tariff_mode == "Custom Local Tariff":
            custom_bill = estimate_bill_custom_inr(
                predicted_kwh, custom_rate_inr, custom_fixed_inr
            )
            m3.metric("Bill (Custom Tariff)", f"₹{custom_bill:,.0f}")
        else:
            bill_low, bill_high = estimate_bill_illustrative_inr(predicted_kwh)
            m3.metric("Illustrative Bill*", f"₹{bill_low:,.0f}–{bill_high:,.0f}")

        if tariff_mode == "Custom Local Tariff":
            st.caption(
                f"Calculated using supplied local tariff: ₹{custom_rate_inr:.2f}/kWh + ₹{custom_fixed_inr:.0f} fixed charge."
            )
        else:
            st.caption(
                "*Illustrative estimate only (sample tiered slab ₹4.70–₹12.00/kWh + ₹130 fixed charge); "
                "switch to Custom Local Tariff in the sidebar to enter a verified utility rate."
            )

        st.subheader("Tailored Energy-Saving Recommendations")
        for tip in get_energy_tips(temperature_c, appliance_count, season, predicted_kwh):
            st.markdown(f"- {tip}")

    with col_right:
        st.subheader("Input Profile Summary")
        summary_df = pd.DataFrame(
            {
                "Parameter": [
                    "Household Size",
                    "Previous Month Usage",
                    "Ambient Temperature",
                    "Major Appliances",
                    "Season",
                ],
                "Value": [
                    f"{household_size} members",
                    f"{previous_usage:.1f} kWh",
                    f"{temperature_c:.1f} °C",
                    f"{appliance_count} appliances",
                    season,
                ],
            }
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)

        if metadata:
            best_row = next(
                (r for r in metadata["model_comparison"] if r["Model"] == metadata["best_model"]),
                None,
            )
            if best_row:
                st.info(
                    f"**Model Accuracy (Synthetic Benchmark):** The selected "
                    f"**{metadata['best_model']}** achieved Outer 5-Fold CV RMSE of **±{best_row['CV_RMSE']:.2f} kWh** "
                    f"and untouched Test MAE of **±{best_row['Test_MAE']:.2f} kWh** "
                    f"(Test R² = **{best_row['Test_R2']:.4f}**)."
                )

    st.divider()
    st.subheader("Live What-If Sensitivity Analysis (Using Selected Model)")
    st.caption(
        "Evaluates single-factor changes directly through the active Scikit-Learn pipeline while holding all other household inputs constant."
    )

    temp_shift = 4.0
    app_drop = 2 if appliance_count > 2 else 1
    prev_shift = 50.0 if previous_usage >= 110.0 else max(10.0, previous_usage - 60.0)

    whatif_scenarios = [
        (
            f"Temperature +{temp_shift:.0f} °C",
            {**base_input, "temperature_c": float(temperature_c + temp_shift)},
            f"{temperature_c:.1f} → {temperature_c + temp_shift:.1f} °C",
        ),
        (
            f"Reduce Appliances (-{app_drop})",
            {**base_input, "appliance_count": int(appliance_count - app_drop)},
            f"{appliance_count} → {appliance_count - app_drop} appliances",
        ),
        (
            f"Lower Previous Usage (-{prev_shift:.0f} kWh)",
            {**base_input, "previous_usage_kwh": float(previous_usage - prev_shift)},
            f"{previous_usage:.0f} → {previous_usage - prev_shift:.0f} kWh",
        ),
        (
            f"Higher Previous Usage (+50 kWh)",
            {**base_input, "previous_usage_kwh": float(previous_usage + 50.0)},
            f"{previous_usage:.0f} → {previous_usage + 50.0:.0f} kWh",
        ),
    ]

    scenario_df = pd.DataFrame([row for _, row, _ in whatif_scenarios])
    scenario_preds = pipeline.predict(scenario_df)

    w_cols = st.columns(4)
    whatif_table_rows = []
    for col, (label, _, detail), new_pred in zip(w_cols, whatif_scenarios, scenario_preds):
        diff = float(new_pred) - predicted_kwh
        col.metric(label, f"{float(new_pred):.1f} kWh", f"{diff:+.1f} kWh", delta_color="inverse")
        col.caption(detail)
        whatif_table_rows.append(
            {
                "Scenario": label,
                "Input Change": detail,
                "New Prediction (kWh)": round(float(new_pred), 1),
                "Change vs. Baseline (kWh)": f"{diff:+.1f}",
            }
        )

    with st.expander("View What-If Comparison Table"):
        st.dataframe(pd.DataFrame(whatif_table_rows), width="stretch", hide_index=True)

    st.caption(
        "Note: Predictions are generated from a model trained on a 1,000-record synthetic dataset "
        "(seed=42) for academic demonstration and do not establish real-world utility meter accuracy."
    )

# --- TAB 2: FOUR-MODEL COMPARISON ---
with tab_models:
    st.subheader("Nested Cross-Validation & Held-Out Test Comparison (4 Models)")
    if metadata and "model_comparison" in metadata:
        exp_cfg = metadata.get("experiment_config", {})
        st.caption(
            f"Methodology: {exp_cfg.get('outer_cv_folds', 5)}-Fold Outer CV × "
            f"{exp_cfg.get('inner_cv_folds', 5)}-Fold Inner CV tuning strictly on the 80% training split "
            f"({metadata['dataset']['train_records']} rows). Winning model selected by lowest mean Outer CV RMSE "
            f"before evaluating once on the untouched 20% test set ({metadata['dataset']['test_records']} rows)."
        )

        comp_rows = []
        for r in metadata["model_comparison"]:
            comp_rows.append(
                {
                    "Model": r["Model"],
                    "Outer CV MAE": f"{r['CV_MAE']:.2f}",
                    "Outer CV RMSE": f"{r['CV_RMSE']:.2f} ± {r.get('CV_RMSE_STD', 0):.2f}",
                    "Outer CV R²": f"{r['CV_R2']:.4f}",
                    "Test MAE (kWh)": f"{r['Test_MAE']:.2f}",
                    "Test RMSE (kWh)": f"{r['Test_RMSE']:.2f}",
                    "Test R²": f"{r['Test_R2']:.4f}",
                    "Tuned Hyperparameters": format_hyperparams(r.get("Hyperparameters")),
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
        st.markdown(build_dynamic_selection_summary(metadata))

    chart_comp = GRAPHS_DIR / "04_model_comparison.png"
    chart_avp = GRAPHS_DIR / "05_actual_vs_predicted.png"
    if chart_comp.exists():
        st.image(str(chart_comp), width="stretch")
    if chart_avp.exists():
        st.image(str(chart_avp), width="stretch")

# --- TAB 3: FEATURE & ERROR ANALYSIS ---
with tab_insights:
    st.subheader("Major Factors Driving Electricity Consumption")
    if metadata and "feature_importance" in metadata:
        fi_df = pd.DataFrame(metadata["feature_importance"])[
            ["Feature_Label", "RMSE_Increase_kWh", "Importance_Pct"]
        ]
        fi_df.columns = [
            "Factor",
            "Test RMSE Increase When Shuffled (kWh)",
            "Relative Importance (%)",
        ]
        st.dataframe(fi_df, width="stretch", hide_index=True)

        top_feat = metadata["feature_importance"][0]
        second_feat = metadata["feature_importance"][1]
        st.caption(
            f"Permutation importance measures how much Test RMSE increases when a feature is shuffled "
            f"while holding the others fixed. **{top_feat['Feature_Label']}** ({top_feat['Importance_Pct']:.2f}%) "
            f"and **{second_feat['Feature_Label']}** ({second_feat['Importance_Pct']:.2f}%) cause the largest accuracy drops."
        )

    c1, c2 = st.columns(2)
    with c1:
        if (GRAPHS_DIR / "07_feature_importance.png").exists():
            st.image(str(GRAPHS_DIR / "07_feature_importance.png"), width="stretch")
    with c2:
        if (GRAPHS_DIR / "02_correlation_heatmap.png").exists():
            st.image(str(GRAPHS_DIR / "02_correlation_heatmap.png"), width="stretch")

    if (GRAPHS_DIR / "06_residuals_analysis.png").exists():
        st.subheader("Residual & Prediction Error Diagnostics")
        st.image(str(GRAPHS_DIR / "06_residuals_analysis.png"), width="stretch")
        st.markdown(
            """
            **Why Prediction Error Matters in Energy Forecasting:**
            - **Under-prediction** leaves households with unexpected electricity bills and causes utility planners to underestimate peak grid demand (risking load-shedding or costly spot-market power purchases).
            - **Over-prediction** inflates household monthly budgets and leads to unnecessary energy reserve allocation.
            - **RMSE vs. MAE:** Because RMSE squares errors before averaging, it penalizes large summer heatwave outliers more heavily than MAE, ensuring reliable performance during extreme weather.
            """
        )
