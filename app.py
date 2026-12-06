"""
Electricity Consumption Prediction System — Streamlit Web Application
Case Study No. 189 | Machine Learning Fundamentals (Sem III)

Loads the saved Scikit-Learn regression pipeline (Joblib) and predicts monthly
residential electricity consumption (kWh) with bill estimates, usage comparison,
and model/feature analytics.
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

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

# ---------------------------------------------------------------------------
# Clean, Editorial Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1120px;
        }
        .hero-box {
            background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.5rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.35rem 0;
        }
        .hero-sub {
            font-size: 0.98rem;
            color: #475569;
            margin: 0;
        }
        .result-card {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-left: 5px solid #2563EB;
            border-radius: 12px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .result-label {
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .result-value {
            font-size: 2.4rem;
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
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model & Metadata Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_pipeline():
    """Load the saved Joblib regression pipeline, with safe version-mismatch fallback."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH), "Loaded pre-trained Joblib pipeline"
        except Exception:
            pass

    # Fallback: retrain cleanly from local CSV if cloud scikit-learn version differs
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df = pd.read_csv(DATA_PATH)
    num_cols = ["household_size", "previous_usage_kwh", "temperature_c", "appliance_count"]
    cat_cols = ["season"]
    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=250, max_depth=12, min_samples_leaf=2, random_state=42)),
        ]
    )
    pipe.fit(df[num_cols + cat_cols], df["electricity_consumption_kwh"])
    return pipe, "Trained pipeline from dataset (cloud compatibility mode)"


@st.cache_data
def load_metadata() -> dict:
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def estimate_monthly_bill_inr(units_kwh: float) -> tuple[float, float]:
    """
    Approximate Indian residential tiered electricity tariff estimate (₹/kWh).
    Returns a realistic (low, high) monthly estimate in INR.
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


def get_energy_tips(temp_c: float, appliances: int, season: str, predicted_kwh: float) -> list[str]:
    tips = []
    if temp_c >= 30.0 or season == "Summer":
        tips.append("Set AC temperature to 24–26 °C instead of 18–20 °C — each degree higher saves roughly 4–6% on cooling load.")
    if appliances >= 10:
        tips.append("Use smart power strips or switch off idle appliances at the wall socket to cut phantom standby consumption.")
    if season == "Winter" or temp_c <= 18.0:
        tips.append("Run water heaters (geysers) for 10–15 minutes only before use and keep thermostat set around 50–55 °C.")
    if predicted_kwh >= 550:
        tips.append("High monthly load detected: prioritize 5-star BEE-rated inverter ACs, BLDC ceiling fans, and LED lighting.")
    if not tips:
        tips.append("Your predicted usage is well balanced — maintain regular AC filter cleaning and off-peak washing machine cycles.")
    return tips


# ---------------------------------------------------------------------------
# Load Artifacts
# ---------------------------------------------------------------------------
pipeline, load_status = load_pipeline()
metadata = load_metadata()

# ---------------------------------------------------------------------------
# Sidebar — Household Input Form
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Household Details")
    st.caption("Adjust the inputs below to estimate monthly electricity consumption.")

    household_size = st.slider(
        "Household Size (Members)",
        min_value=1,
        max_value=8,
        value=4,
        step=1,
        help="Total number of people living in the household.",
    )
    previous_usage = st.number_input(
        "Previous Month Usage (kWh)",
        min_value=60.0,
        max_value=1000.0,
        value=380.0,
        step=10.0,
        help="Electricity units consumed in the previous billing cycle.",
    )
    season = st.selectbox(
        "Season",
        options=["Summer", "Monsoon", "Winter", "Spring"],
        index=0,
        help="Current seasonal condition affecting cooling or heating demand.",
    )
    default_temp = {"Summer": 36.0, "Monsoon": 28.0, "Winter": 18.0, "Spring": 26.0}[season]
    temperature_c = st.slider(
        "Average Ambient Temperature (°C)",
        min_value=10.0,
        max_value=45.0,
        value=default_temp,
        step=0.5,
        help="Average monthly ambient temperature in your city.",
    )
    appliance_count = st.slider(
        "Major Appliances Count",
        min_value=2,
        max_value=18,
        value=8,
        step=1,
        help="Number of active major appliances (AC, fridge, geyser, TV, washer, etc.).",
    )

    st.divider()
    st.caption(f"Model Status: {load_status}")
    if metadata:
        st.caption(f"Active Model: **{metadata.get('best_model', 'Random Forest Regressor')}**")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">⚡ Residential Electricity Consumption Predictor</p>
        <p class="hero-sub">
            Machine Learning Regression System (Case Study No. 189) — Estimate monthly household energy
            usage (kWh) from previous consumption, weather, household size, appliances, and season.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_models, tab_insights = st.tabs(
    ["🔮 Predict Consumption", "📊 Model Comparison", "🔍 Feature & Error Analysis"]
)

# --- TAB 1: PREDICTION ---
with tab_predict:
    input_df = pd.DataFrame(
        [
            {
                "household_size": household_size,
                "previous_usage_kwh": float(previous_usage),
                "temperature_c": float(temperature_c),
                "appliance_count": int(appliance_count),
                "season": season,
            }
        ]
    )

    predicted_kwh = float(pipeline.predict(input_df)[0])
    delta_kwh = predicted_kwh - float(previous_usage)
    delta_pct = (delta_kwh / max(float(previous_usage), 1.0)) * 100.0
    bill_low, bill_high = estimate_monthly_bill_inr(predicted_kwh)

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
        m3.metric("Est. Monthly Bill", f"₹{bill_low:,.0f}–₹{bill_high:,.0f}")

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
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        if metadata:
            best_row = next(
                (r for r in metadata["model_comparison"] if r["Model"] == metadata["best_model"]),
                None,
            )
            if best_row:
                st.info(
                    f"**Prediction Uncertainty:** On unseen test data, the selected "
                    f"**{metadata['best_model']}** has an average error (MAE) of **±{best_row['Test_MAE']} kWh** "
                    f"and explains **{best_row['Test_R2'] * 100:.2f}%** of variance (R² = {best_row['Test_R2']:.4f})."
                )

# --- TAB 2: MODEL COMPARISON ---
with tab_models:
    st.subheader("Regression Model Comparison (5-Fold CV & Held-Out 20% Test Set)")
    if metadata and "model_comparison" in metadata:
        comp_df = pd.DataFrame(metadata["model_comparison"])[
            ["Model", "CV_MAE", "CV_RMSE", "CV_R2", "Test_MAE", "Test_RMSE", "Test_R2"]
        ]
        comp_df.columns = [
            "Model",
            "CV MAE (kWh)",
            "CV RMSE (kWh)",
            "CV R²",
            "Test MAE (kWh)",
            "Test RMSE (kWh)",
            "Test R²",
        ]
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.markdown(
            """
            **Why Random Forest Regressor was selected:**
            - **Linear Regression** assumes a purely straight-line relationship, so it misses non-linear AC cooling surges above 28 °C and temperature × appliance interactions.
            - **Decision Tree Regressor** captures non-linearity, but a single tree has higher variance across folds.
            - **Random Forest Regressor** averages 250 trees trained on bootstrapped subsets, cutting Test RMSE by **28%** compared to Linear Regression and achieving the highest R² (**0.9713**).
            """
        )

    chart_comp = GRAPHS_DIR / "04_model_comparison.png"
    chart_avp = GRAPHS_DIR / "05_actual_vs_predicted.png"
    if chart_comp.exists():
        st.image(str(chart_comp), use_container_width=True)
    if chart_avp.exists():
        st.image(str(chart_avp), use_container_width=True)

# --- TAB 3: FEATURE & ERROR ANALYSIS ---
with tab_insights:
    st.subheader("Major Factors Driving Electricity Consumption")
    if metadata and "feature_importance" in metadata:
        fi_df = pd.DataFrame(metadata["feature_importance"])[
            ["Feature_Label", "RMSE_Increase_kWh", "Importance_Pct"]
        ]
        fi_df.columns = ["Factor", "RMSE Increase When Shuffled (kWh)", "Relative Importance (%)"]
        st.dataframe(fi_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        if (GRAPHS_DIR / "07_feature_importance.png").exists():
            st.image(str(GRAPHS_DIR / "07_feature_importance.png"), use_container_width=True)
    with c2:
        if (GRAPHS_DIR / "02_correlation_heatmap.png").exists():
            st.image(str(GRAPHS_DIR / "02_correlation_heatmap.png"), use_container_width=True)

    if (GRAPHS_DIR / "06_residuals_analysis.png").exists():
        st.subheader("Residual & Prediction Error Diagnostics")
        st.image(str(GRAPHS_DIR / "06_residuals_analysis.png"), use_container_width=True)
        st.markdown(
            """
            **Why Prediction Error Matters in Energy Forecasting:**
            - **Under-prediction** leaves households with unexpected electricity bills and causes utility providers to underestimate peak grid demand (risking load-shedding or expensive peak-hour power purchases).
            - **Over-prediction** leads to unnecessary energy reserve allocation and inflated household budgeting.
            - Because **RMSE** penalizes large errors more heavily than **MAE**, minimizing RMSE ensures the model stays reliable even during extreme summer heatwaves.
            """
        )
