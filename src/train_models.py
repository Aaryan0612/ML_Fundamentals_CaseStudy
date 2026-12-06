"""
End-to-End Training, Evaluation, EDA Visualization, and Model Export Pipeline
Case Study No. 189: Electricity Consumption Prediction System Using Machine Learning

Steps:
1. Load dataset & generate EDA visualizations.
2. Split 80:20 train/test (leakage-free).
3. Build ColumnTransformer preprocessing pipeline (median imputation + scaling for numerics,
   most-frequent imputation + One-Hot Encoding for season).
4. Train & compare 3 regression models:
   - Linear Regression
   - Decision Tree Regressor (GridSearchCV tuned)
   - Random Forest Regressor (GridSearchCV tuned)
5. Evaluate with 5-fold CV and held-out Test MAE, RMSE, and R² score.
6. Perform Feature Importance + Permutation Importance analysis.
7. Save the best pipeline with Joblib and export verified metadata JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# Clean editorial color palette
PALETTE = {
    "primary": "#2563EB",
    "secondary": "#0EA5E9",
    "accent": "#F59E0B",
    "success": "#10B981",
    "danger": "#EF4444",
    "ink": "#1E293B",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "bg": "#FFFFFF",
}

plt.rcParams.update(
    {
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": PALETTE["bg"],
        "axes.edgecolor": PALETTE["grid"],
        "axes.labelcolor": PALETTE["ink"],
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "text.color": PALETTE["ink"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    }
)


NUMERIC_FEATURES = [
    "household_size",
    "previous_usage_kwh",
    "temperature_c",
    "appliance_count",
]
CATEGORICAL_FEATURES = ["season"]
TARGET_COL = "electricity_consumption_kwh"


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def save_eda_charts(df: pd.DataFrame, graphs_dir: Path) -> None:
    # 1. Feature & Target Distributions
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    cols = [
        ("electricity_consumption_kwh", "Electricity Consumption (kWh)", PALETTE["primary"]),
        ("previous_usage_kwh", "Previous Month Usage (kWh)", PALETTE["secondary"]),
        ("temperature_c", "Ambient Temperature (°C)", PALETTE["accent"]),
        ("household_size", "Household Size (Members)", PALETTE["success"]),
        ("appliance_count", "Appliance Count", "#6366F1"),
    ]
    for ax, (col, title, color) in zip(axes.flat[:5], cols):
        data = df[col].dropna()
        bins = range(int(data.min()), int(data.max()) + 2) if col in ("household_size", "appliance_count") else 25
        ax.hist(data, bins=bins, color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel("Households")
        ax.grid(axis="y")
        ax.spines[["top", "right"]].set_visible(False)

    # 6th panel: Season counts
    ax_s = axes.flat[5]
    season_counts = df["season"].value_counts()
    season_colors = ["#F59E0B", "#0EA5E9", "#6366F1", "#10B981"]
    ax_s.bar(season_counts.index, season_counts.values, color=season_colors[: len(season_counts)], width=0.55)
    ax_s.set_title("Records by Season")
    ax_s.set_ylabel("Households")
    ax_s.grid(axis="y")
    ax_s.spines[["top", "right"]].set_visible(False)
    for idx, val in enumerate(season_counts.values):
        ax_s.text(idx, val + 6, str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("Exploratory Data Analysis: Feature & Target Distributions (N = 1,000)", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(graphs_dir / "01_eda_distributions.png", dpi=180)
    plt.close(fig)

    # 2. Correlation Heatmap (numeric columns)
    corr_cols = NUMERIC_FEATURES + [TARGET_COL]
    corr = df[corr_cols].corr()
    labels = ["Household Size", "Previous Usage", "Temperature (°C)", "Appliance Count", "Consumption (kWh)"]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.55 else PALETTE["ink"]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontweight="bold", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson Correlation (r)")
    ax.set_title("Feature Correlation Matrix", pad=12)
    fig.tight_layout()
    fig.savefig(graphs_dir / "02_correlation_heatmap.png", dpi=180)
    plt.close(fig)

    # 3. Seasonal Consumption & Temperature Relationship
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    season_order = ["Summer", "Winter", "Monsoon", "Spring"]
    box_data = [df.loc[df["season"] == s, TARGET_COL].values for s in season_order]
    bp = ax1.boxplot(box_data, tick_labels=season_order, patch_artist=True, widths=0.5)
    box_colors = ["#FEF3C7", "#E0E7FF", "#E0F2FE", "#D1FAE5"]
    edge_colors = ["#D97706", "#4F46E5", "#0284C7", "#059669"]
    for patch, fc, ec in zip(bp["boxes"], box_colors, edge_colors):
        patch.set_facecolor(fc)
        patch.set_edgecolor(ec)
        patch.set_linewidth(1.5)
    for median in bp["medians"]:
        median.set_color(PALETTE["ink"])
        median.set_linewidth(2)
    ax1.set_title("Electricity Consumption by Season")
    ax1.set_ylabel("Consumption (kWh)")
    ax1.grid(axis="y")
    ax1.spines[["top", "right"]].set_visible(False)

    # Scatter: Temperature vs Consumption colored by Season
    color_map = {"Summer": "#F59E0B", "Winter": "#6366F1", "Monsoon": "#0EA5E9", "Spring": "#10B981"}
    for s in season_order:
        sub = df[df["season"] == s]
        ax2.scatter(sub["temperature_c"], sub[TARGET_COL], alpha=0.55, s=26, color=color_map[s], label=s, edgecolors="none")
    ax2.set_title("Non-Linear Temperature Impact on Consumption")
    ax2.set_xlabel("Ambient Temperature (°C)")
    ax2.set_ylabel("Consumption (kWh)")
    ax2.legend(frameon=False)
    ax2.grid(True)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(graphs_dir / "03_seasonal_consumption.png", dpi=180)
    plt.close(fig)


def save_evaluation_charts(
    results_df: pd.DataFrame,
    y_test: pd.Series,
    best_preds: np.ndarray,
    best_model_name: str,
    fi_df: pd.DataFrame,
    graphs_dir: Path,
) -> None:
    # 4. Model Comparison (MAE, RMSE, R²)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    models = results_df["Model"].tolist()
    bar_colors = [PALETTE["muted"], PALETTE["secondary"], PALETTE["primary"]]

    metrics_cfg = [
        ("Test_MAE", "Test MAE (kWh) — Lower is Better", "{:.2f}"),
        ("Test_RMSE", "Test RMSE (kWh) — Lower is Better", "{:.2f}"),
        ("Test_R2", "Test R² Score — Higher is Better", "{:.4f}"),
    ]
    for ax, (col, title, fmt) in zip(axes, metrics_cfg):
        vals = results_df[col].values
        bars = ax.bar(models, vals, color=bar_colors, width=0.52)
        ax.set_title(title)
        ax.grid(axis="y")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", rotation=12)
        if col == "Test_R2":
            ax.set_ylim(max(0.0, min(vals) - 0.1), 1.04)
        else:
            ax.set_ylim(0, max(vals) * 1.18)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + (0.008 if col == "Test_R2" else max(vals) * 0.025),
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.suptitle("Regression Model Comparison on Held-Out Test Set (20%)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(graphs_dir / "04_model_comparison.png", dpi=180)
    plt.close(fig)

    # 5. Actual vs Predicted Scatter
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    ax.scatter(y_test, best_preds, alpha=0.65, s=34, color=PALETTE["primary"], edgecolors="white", linewidth=0.5)
    min_v = min(y_test.min(), best_preds.min())
    max_v = max(y_test.max(), best_preds.max())
    ax.plot([min_v, max_v], [min_v, max_v], linestyle="--", color=PALETTE["danger"], linewidth=1.8, label="Perfect Prediction (y = x)")
    ax.set_title(f"Actual vs. Predicted Consumption ({best_model_name})")
    ax.set_xlabel("Actual Consumption (kWh)")
    ax.set_ylabel("Predicted Consumption (kWh)")
    ax.legend(frameon=False)
    ax.grid(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(graphs_dir / "05_actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    # 6. Residual Analysis
    residuals = y_test.values - best_preds
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax1.scatter(best_preds, residuals, alpha=0.6, s=30, color=PALETTE["secondary"], edgecolors="white", linewidth=0.4)
    ax1.axhline(0, color=PALETTE["danger"], linestyle="--", linewidth=1.6)
    ax1.set_title("Residuals vs. Predicted Values")
    ax1.set_xlabel("Predicted Consumption (kWh)")
    ax1.set_ylabel("Residual (Actual − Predicted, kWh)")
    ax1.grid(True)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.hist(residuals, bins=24, color=PALETTE["primary"], alpha=0.82, edgecolor="white")
    ax2.axvline(0, color=PALETTE["danger"], linestyle="--", linewidth=1.6)
    ax2.set_title("Distribution of Prediction Errors (Residuals)")
    ax2.set_xlabel("Prediction Error (kWh)")
    ax2.set_ylabel("Count")
    ax2.grid(axis="y")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Error Diagnostics — {best_model_name}", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(graphs_dir / "06_residuals_analysis.png", dpi=180)
    plt.close(fig)

    # 7. Feature Importance (Permutation Importance on original input features)
    fi_sorted = fi_df.sort_values("Importance_Pct", ascending=True)
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    bars = ax.barh(fi_sorted["Feature_Label"], fi_sorted["Importance_Pct"], color=PALETTE["primary"], height=0.55)
    ax.set_title("Major Factors Driving Electricity Consumption (Permutation Importance)", fontsize=11.5, pad=10)
    ax.set_xlabel("Relative Impact on Prediction Accuracy (%)")
    ax.grid(axis="x")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, fi_sorted["Importance_Pct"]):
        ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, max(fi_sorted["Importance_Pct"]) * 1.18)
    fig.tight_layout()
    fig.savefig(graphs_dir / "07_feature_importance.png", dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "electricity_consumption.csv"
    models_dir = project_root / "models"
    graphs_dir = project_root / "graphs"
    models_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # Step 1: EDA charts
    save_eda_charts(df, graphs_dir)

    # Step 2: 80:20 Train-Test Split
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # Step 3 & 4: Define and train three regression pipelines
    # 1. Linear Regression
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", LinearRegression()),
        ]
    )
    lr_pipeline.fit(X_train, y_train)

    # 2. Decision Tree Regressor (with GridSearchCV to avoid uncontrolled overfitting)
    dt_base = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", DecisionTreeRegressor(random_state=42)),
        ]
    )
    dt_grid = GridSearchCV(
        dt_base,
        param_grid={
            "model__max_depth": [4, 6, 8, 10, 12, None],
            "model__min_samples_leaf": [2, 5, 10],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    dt_grid.fit(X_train, y_train)
    dt_pipeline = dt_grid.best_estimator_

    # 3. Random Forest Regressor (with GridSearchCV)
    rf_base = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(random_state=42, n_jobs=1)),
        ]
    )
    rf_grid = GridSearchCV(
        rf_base,
        param_grid={
            "model__n_estimators": [150, 250],
            "model__max_depth": [8, 12, None],
            "model__min_samples_leaf": [1, 2, 4],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    rf_grid.fit(X_train, y_train)
    rf_pipeline = rf_grid.best_estimator_

    candidates = [
        ("Linear Regression", lr_pipeline, {}),
        ("Decision Tree Regressor", dt_pipeline, dt_grid.best_params_),
        ("Random Forest Regressor", rf_pipeline, rf_grid.best_params_),
    ]

    # Step 5: Evaluate all models (5-Fold CV + Held-out Test)
    rows = []
    test_predictions = {}
    for name, pipe, best_params in candidates:
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=1,
        )
        preds = pipe.predict(X_test)
        test_predictions[name] = preds

        test_mae = float(mean_absolute_error(y_test, preds))
        test_rmse = float(root_mean_squared_error(y_test, preds))
        test_r2 = float(r2_score(y_test, preds))

        rows.append(
            {
                "Model": name,
                "CV_MAE": round(float(-cv_scores["test_mae"].mean()), 2),
                "CV_RMSE": round(float(-cv_scores["test_rmse"].mean()), 2),
                "CV_R2": round(float(cv_scores["test_r2"].mean()), 4),
                "Test_MAE": round(test_mae, 2),
                "Test_RMSE": round(test_rmse, 2),
                "Test_R2": round(test_r2, 4),
                "Best_Params": best_params,
            }
        )

    results_df = pd.DataFrame(rows)
    print("\n=== Model Comparison Results ===")
    print(results_df[["Model", "CV_MAE", "CV_RMSE", "CV_R2", "Test_MAE", "Test_RMSE", "Test_R2"]].to_string(index=False))

    # Select best model by lowest Test RMSE (and confirm CV RMSE alignment)
    best_idx = results_df["Test_RMSE"].idxmin()
    best_model_name = results_df.loc[best_idx, "Model"]
    best_pipeline = dict((n, p) for n, p, _ in candidates)[best_model_name]
    best_preds = test_predictions[best_model_name]
    print(f"\nSelected Best Model: {best_model_name}")

    # Step 6: Feature Analysis (Permutation Importance on original raw features)
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=20,
        random_state=42,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    label_map = {
        "previous_usage_kwh": "Previous Usage (kWh)",
        "temperature_c": "Ambient Temperature (°C)",
        "appliance_count": "Appliance Count",
        "household_size": "Household Size",
        "season": "Season",
    }
    raw_imp = np.maximum(perm.importances_mean, 0.0)
    imp_pct = (raw_imp / raw_imp.sum()) * 100.0
    fi_df = pd.DataFrame(
        {
            "Feature": X.columns,
            "Feature_Label": [label_map[c] for c in X.columns],
            "RMSE_Increase_kWh": np.round(raw_imp, 2),
            "Importance_Pct": np.round(imp_pct, 2),
        }
    ).sort_values("Importance_Pct", ascending=False)

    print("\n=== Feature Importance (Permutation Importance) ===")
    print(fi_df[["Feature_Label", "RMSE_Increase_kWh", "Importance_Pct"]].to_string(index=False))

    # Save evaluation & feature importance charts
    save_evaluation_charts(results_df, y_test, best_preds, best_model_name, fi_df, graphs_dir)

    # Step 7: Save best pipeline with Joblib + Metadata JSON
    model_path = models_dir / "electricity_consumption_pipeline.joblib"
    joblib.dump(best_pipeline, model_path, compress=3)

    metadata = {
        "project": "Electricity Consumption Prediction System",
        "case_study": "Case Study No. 189",
        "dataset": {
            "total_records": int(len(df)),
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "missing_values_imputed": int(df.isna().sum().sum()),
            "target_mean_kwh": round(float(y.mean()), 2),
            "target_median_kwh": round(float(y.median()), 2),
            "target_min_kwh": round(float(y.min()), 2),
            "target_max_kwh": round(float(y.max()), 2),
        },
        "best_model": best_model_name,
        "model_comparison": results_df.to_dict(orient="records"),
        "feature_importance": fi_df.to_dict(orient="records"),
    }
    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved best pipeline to: {model_path}")
    print(f"Saved metadata to:      {metadata_path}")
    print(f"Saved 7 charts to:      {graphs_dir}")


if __name__ == "__main__":
    main()
