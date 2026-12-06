"""
End-to-End Training, Nested Cross-Validation, Evaluation, EDA Visualization,
and Model Export Pipeline.
Case Study No. 189: Electricity Consumption Prediction System Using Machine Learning

Methodology:
1. Load the 1,000-record synthetic dataset and validate schema / missing values.
2. Generate exploratory data analysis (EDA) visualizations.
3. Perform an 80:20 train/test split (random_state=42) BEFORE any fitting.
4. Define four regression candidates with leakage-free ColumnTransformer pipelines:
   - Linear Regression
   - Polynomial Regression (Degree 2, Ridge) [PolynomialFeatures on numeric features]
   - Decision Tree Regressor
   - Random Forest Regressor
5. Run proper Nested Cross-Validation on the training set ONLY:
   - Outer 5-fold CV estimates generalization performance (MAE, RMSE, R²).
   - Inner 5-fold CV (GridSearchCV) tunes hyperparameters inside each outer fold.
   - Select the winning model strictly by lowest mean outer CV RMSE (never Test RMSE).
6. Tune and fit final candidate models on the full training set (using inner CV),
   then evaluate once on the untouched 20% test set.
7. Compute permutation feature importance, generate evaluation plots, serialize the
   selected pipeline with Joblib compression, and export model_metadata.json.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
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
    "slate": "#94A3B8",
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
RANDOM_STATE = 42
TEST_SIZE = 0.20
OUTER_FOLDS = 5
INNER_FOLDS = 5


def build_preprocessor(poly_degree: int | None = None) -> ColumnTransformer:
    """
    Build a leakage-free ColumnTransformer.

    When poly_degree > 1, PolynomialFeatures is applied exclusively to the numeric
    branch before StandardScaler so quadratic/interaction terms are standardized
    for Ridge regularization while categorical one-hot columns stay clean.
    """
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if poly_degree is not None and poly_degree > 1:
        numeric_steps.append(
            ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False))
        )
    numeric_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=numeric_steps)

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


def build_candidate_specs() -> list[dict]:
    """Return the four regression model specifications and inner-CV grids."""
    return [
        {
            "name": "Linear Regression",
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("model", LinearRegression()),
                ]
            ),
            "param_grid": None,
        },
        {
            "name": "Polynomial Regression (Degree 2, Ridge)",
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(poly_degree=2)),
                    ("model", Ridge(random_state=RANDOM_STATE)),
                ]
            ),
            "param_grid": {
                "model__alpha": [0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0],
            },
        },
        {
            "name": "Decision Tree Regressor",
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("model", DecisionTreeRegressor(random_state=RANDOM_STATE)),
                ]
            ),
            "param_grid": {
                "model__max_depth": [4, 6, 8, 10, 12, None],
                "model__min_samples_leaf": [2, 5, 10],
                "model__min_samples_split": [2, 5, 10],
            },
        },
        {
            "name": "Random Forest Regressor",
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1)),
                ]
            ),
            "param_grid": {
                "model__n_estimators": [150, 250],
                "model__max_depth": [8, 12, None],
                "model__min_samples_leaf": [1, 2, 4],
            },
        },
    ]


def clean_param_names(params: dict) -> dict:
    """Strip 'model__' prefix from GridSearchCV parameter dictionaries."""
    return {k.replace("model__", ""): v for k, v in params.items()}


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
        bins = (
            range(int(data.min()), int(data.max()) + 2)
            if col in ("household_size", "appliance_count")
            else 25
        )
        ax.hist(data, bins=bins, color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel("Households")
        ax.grid(axis="y")
        ax.spines[["top", "right"]].set_visible(False)

    ax_s = axes.flat[5]
    season_counts = df["season"].value_counts()
    season_colors = ["#F59E0B", "#0EA5E9", "#6366F1", "#10B981"]
    ax_s.bar(
        season_counts.index,
        season_counts.values,
        color=season_colors[: len(season_counts)],
        width=0.55,
    )
    ax_s.set_title("Records by Season")
    ax_s.set_ylabel("Households")
    ax_s.grid(axis="y")
    ax_s.spines[["top", "right"]].set_visible(False)
    for idx, val in enumerate(season_counts.values):
        ax_s.text(idx, val + 6, str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle(
        "Exploratory Data Analysis: Feature & Target Distributions (Synthetic N = 1,000)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(graphs_dir / "01_eda_distributions.png", dpi=180)
    plt.close(fig)

    # 2. Correlation Heatmap (numeric columns)
    corr_cols = NUMERIC_FEATURES + [TARGET_COL]
    corr = df[corr_cols].corr()
    labels = [
        "Household Size",
        "Previous Usage",
        "Temperature (°C)",
        "Appliance Count",
        "Consumption (kWh)",
    ]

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
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontweight="bold",
                fontsize=10,
            )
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

    color_map = {
        "Summer": "#F59E0B",
        "Winter": "#6366F1",
        "Monsoon": "#0EA5E9",
        "Spring": "#10B981",
    }
    for s in season_order:
        sub = df[df["season"] == s]
        ax2.scatter(
            sub["temperature_c"],
            sub[TARGET_COL],
            alpha=0.55,
            s=26,
            color=color_map[s],
            label=s,
            edgecolors="none",
        )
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
    # 4. Four-Model Comparison (Outer 5-Fold CV vs Held-Out Test)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    short_label_map = {
        "Linear Regression": "Linear\nReg.",
        "Polynomial Regression (Degree 2, Ridge)": "Poly Deg-2\n(Ridge)",
        "Decision Tree Regressor": "Decision\nTree",
        "Random Forest Regressor": "Random\nForest",
    }
    models = [short_label_map.get(m, m) for m in results_df["Model"].tolist()]
    x = np.arange(len(models))
    width = 0.36

    metrics_cfg = [
        ("CV_MAE", "Test_MAE", "MAE (kWh) — Lower is Better", "{:.2f}", False),
        ("CV_RMSE", "Test_RMSE", "RMSE (kWh) — Lower is Better", "{:.2f}", False),
        ("CV_R2", "Test_R2", "R² Score — Higher is Better", "{:.4f}", True),
    ]
    for ax, (cv_col, test_col, title, fmt, is_r2) in zip(axes, metrics_cfg):
        cv_vals = results_df[cv_col].values
        test_vals = results_df[test_col].values

        bars_cv = ax.bar(
            x - width / 2,
            cv_vals,
            width,
            label="Outer 5-Fold CV",
            color=PALETTE["secondary"],
            alpha=0.88,
        )
        bars_test = ax.bar(
            x + width / 2,
            test_vals,
            width,
            label="Held-Out Test (20%)",
            color=PALETTE["primary"],
            alpha=0.95,
        )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9)
        ax.grid(axis="y")
        ax.spines[["top", "right"]].set_visible(False)

        all_vals = np.concatenate([cv_vals, test_vals])
        if is_r2:
            ax.set_ylim(max(0.0, float(all_vals.min()) - 0.06), 1.03)
        else:
            ax.set_ylim(0, float(all_vals.max()) * 1.22)

        for bar, v in list(zip(bars_cv, cv_vals)) + list(zip(bars_test, test_vals)):
            offset = 0.004 if is_r2 else float(all_vals.max()) * 0.02
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + offset,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                rotation=0,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, frameon=False)
    fig.suptitle(
        "Four-Model Comparison: Nested Outer 5-Fold CV vs. Untouched Held-Out Test Set",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(graphs_dir / "04_model_comparison.png", dpi=180)
    plt.close(fig)

    # 5. Actual vs Predicted Scatter
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    ax.scatter(
        y_test,
        best_preds,
        alpha=0.65,
        s=34,
        color=PALETTE["primary"],
        edgecolors="white",
        linewidth=0.5,
    )
    min_v = min(float(y_test.min()), float(best_preds.min()))
    max_v = max(float(y_test.max()), float(best_preds.max()))
    ax.plot(
        [min_v, max_v],
        [min_v, max_v],
        linestyle="--",
        color=PALETTE["danger"],
        linewidth=1.8,
        label="Perfect Prediction (y = x)",
    )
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
    ax1.scatter(
        best_preds,
        residuals,
        alpha=0.6,
        s=30,
        color=PALETTE["secondary"],
        edgecolors="white",
        linewidth=0.4,
    )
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
    bars = ax.barh(
        fi_sorted["Feature_Label"],
        fi_sorted["Importance_Pct"],
        color=PALETTE["primary"],
        height=0.55,
    )
    ax.set_title(
        "Major Factors Driving Electricity Consumption (Permutation Importance)",
        fontsize=11.5,
        pad=10,
    )
    ax.set_xlabel("Relative Impact on Prediction Accuracy (%)")
    ax.grid(axis="x")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, fi_sorted["Importance_Pct"]):
        ax.text(
            val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_xlim(0, max(fi_sorted["Importance_Pct"]) * 1.18)
    fig.tight_layout()
    fig.savefig(graphs_dir / "07_feature_importance.png", dpi=180)
    plt.close(fig)


def collect_library_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }
    try:
        import streamlit

        versions["streamlit"] = streamlit.__version__
    except Exception:
        pass
    return versions


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "electricity_consumption.csv"
    models_dir = project_root / "models"
    graphs_dir = project_root / "graphs"
    models_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    missing_by_col = {col: int(count) for col, count in df.isna().sum().items()}
    if missing_by_col.get(TARGET_COL, 0) != 0:
        raise ValueError(f"Target column {TARGET_COL} contains missing values!")

    print(f"Loaded synthetic dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Missing values detected: {sum(missing_by_col.values())} ({missing_by_col})")

    # Step 1: EDA charts
    save_eda_charts(df, graphs_dir)

    # Step 2: 80:20 Train-Test Split BEFORE any preprocessing or tuning
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    outer_cv = KFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    # Step 3: Proper Nested Cross-Validation strictly on X_train, y_train
    specs = build_candidate_specs()
    cv_rows = []
    for spec in specs:
        name = spec["name"]
        base_pipe = spec["pipeline"]
        param_grid = spec["param_grid"]

        if param_grid:
            cv_estimator = GridSearchCV(
                estimator=base_pipe,
                param_grid=param_grid,
                cv=inner_cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
                refit=True,
            )
        else:
            cv_estimator = base_pipe

        outer_scores = cross_validate(
            cv_estimator,
            X_train,
            y_train,
            cv=outer_cv,
            scoring=scoring,
            n_jobs=1,
        )

        cv_mae_folds = -outer_scores["test_mae"]
        cv_rmse_folds = -outer_scores["test_rmse"]
        cv_r2_folds = outer_scores["test_r2"]

        cv_rows.append(
            {
                "Model": name,
                "CV_MAE": round(float(cv_mae_folds.mean()), 2),
                "CV_MAE_STD": round(float(cv_mae_folds.std()), 2),
                "CV_RMSE": round(float(cv_rmse_folds.mean()), 2),
                "CV_RMSE_STD": round(float(cv_rmse_folds.std()), 2),
                "CV_R2": round(float(cv_r2_folds.mean()), 4),
                "CV_R2_STD": round(float(cv_r2_folds.std()), 4),
            }
        )

    cv_df = pd.DataFrame(cv_rows)

    # Step 4: Model Selection strictly via lowest mean Outer CV RMSE (before touching X_test)
    best_cv_idx = int(cv_df["CV_RMSE"].idxmin())
    best_model_name = str(cv_df.loc[best_cv_idx, "Model"])
    print("\n=== Nested Outer 5-Fold CV Results (Model Selection Stage) ===")
    print(cv_df[["Model", "CV_MAE", "CV_RMSE", "CV_RMSE_STD", "CV_R2"]].to_string(index=False))
    print(f"\nSelected Winning Model (Lowest Mean Outer CV RMSE): {best_model_name}")

    # Step 5: Tune & Fit final candidate models on full X_train, then evaluate on untouched X_test
    final_rows = []
    fitted_pipelines: dict[str, Pipeline] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for spec, cv_row in zip(specs, cv_rows):
        name = spec["name"]
        base_pipe = spec["pipeline"]
        param_grid = spec["param_grid"]

        if param_grid:
            final_tuner = GridSearchCV(
                estimator=base_pipe,
                param_grid=param_grid,
                cv=inner_cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
                refit=True,
            )
            final_tuner.fit(X_train, y_train)
            final_pipe = final_tuner.best_estimator_
            best_params = final_tuner.best_params_
        else:
            final_pipe = base_pipe
            final_pipe.fit(X_train, y_train)
            best_params = {}

        fitted_pipelines[name] = final_pipe
        preds = final_pipe.predict(X_test)
        test_predictions[name] = preds

        test_mae = float(mean_absolute_error(y_test, preds))
        test_rmse = float(root_mean_squared_error(y_test, preds))
        test_r2 = float(r2_score(y_test, preds))

        final_rows.append(
            {
                **cv_row,
                "Test_MAE": round(test_mae, 2),
                "Test_RMSE": round(test_rmse, 2),
                "Test_R2": round(test_r2, 4),
                "Hyperparameters": clean_param_names(best_params),
                "Best_Params": best_params,
            }
        )

    results_df = pd.DataFrame(final_rows)
    print("\n=== Final Four-Model Comparison (Outer CV vs. Untouched Held-Out Test Set) ===")
    print(
        results_df[
            ["Model", "CV_MAE", "CV_RMSE", "CV_R2", "Test_MAE", "Test_RMSE", "Test_R2"]
        ].to_string(index=False)
    )

    best_pipeline = fitted_pipelines[best_model_name]
    best_preds = test_predictions[best_model_name]
    best_hyperparams = next(
        r["Hyperparameters"] for r in final_rows if r["Model"] == best_model_name
    )
    print(f"\nFinal Tuned Hyperparameters for {best_model_name}: {best_hyperparams}")

    # Step 6: Permutation Feature Importance on held-out test set
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=20,
        random_state=RANDOM_STATE,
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
    imp_pct = (raw_imp / raw_imp.sum()) * 100.0 if raw_imp.sum() > 0 else np.zeros_like(raw_imp)
    fi_df = pd.DataFrame(
        {
            "Feature": X.columns,
            "Feature_Label": [label_map[c] for c in X.columns],
            "RMSE_Increase_kWh": np.round(raw_imp, 2),
            "Importance_Pct": np.round(imp_pct, 2),
        }
    ).sort_values("Importance_Pct", ascending=False)

    print("\n=== Feature Importance (Permutation Importance on Held-Out Test Set) ===")
    print(fi_df[["Feature_Label", "RMSE_Increase_kWh", "Importance_Pct"]].to_string(index=False))

    # Save evaluation & feature importance charts
    save_evaluation_charts(results_df, y_test, best_preds, best_model_name, fi_df, graphs_dir)

    # Step 7: Save compressed Joblib pipeline + synchronized metadata JSON
    model_path = models_dir / "electricity_consumption_pipeline.joblib"
    joblib.dump(best_pipeline, model_path, compress=3)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)

    feature_summary = {
        col: {
            "mean": round(float(df[col].mean()), 2),
            "median": round(float(df[col].median()), 2),
            "std": round(float(df[col].std()), 2),
            "min": round(float(df[col].min()), 2),
            "max": round(float(df[col].max()), 2),
        }
        for col in NUMERIC_FEATURES
    }
    season_distribution = {str(k): int(v) for k, v in df["season"].value_counts().items()}

    metadata = {
        "project": "Electricity Consumption Prediction System",
        "case_study": "Case Study No. 189",
        "dataset": {
            "is_synthetic": True,
            "source_generator": "src/generate_dataset.py",
            "random_state": RANDOM_STATE,
            "total_records": int(len(df)),
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "missing_values_imputed": int(sum(missing_by_col.values())),
            "missing_values_by_column": missing_by_col,
            "target_missing_values": int(missing_by_col[TARGET_COL]),
            "target_mean_kwh": round(float(y.mean()), 2),
            "target_median_kwh": round(float(y.median()), 2),
            "target_std_kwh": round(float(y.std()), 2),
            "target_min_kwh": round(float(y.min()), 2),
            "target_max_kwh": round(float(y.max()), 2),
            "feature_summary": feature_summary,
            "season_distribution": season_distribution,
            "disclaimer": (
                "This dataset is synthetically generated using physical and seasonal rules "
                "for educational ML evaluation. Model scores reflect performance on this "
                "synthetic distribution and do not establish real-world utility forecasting accuracy."
            ),
        },
        "experiment_config": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "outer_cv_folds": OUTER_FOLDS,
            "inner_cv_folds": INNER_FOLDS,
            "selection_criterion": "Lowest mean Outer 5-Fold CV RMSE (test set excluded from selection and tuning)",
            "scoring_metrics": ["MAE", "RMSE", "R2"],
        },
        "library_versions": collect_library_versions(),
        "best_model": best_model_name,
        "best_model_hyperparameters": best_hyperparams,
        "model_artifact": {
            "path": "models/electricity_consumption_pipeline.joblib",
            "compression": "compress=3",
            "size_mb": model_size_mb,
        },
        "model_comparison": results_df.to_dict(orient="records"),
        "feature_importance": fi_df.to_dict(orient="records"),
    }

    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved best pipeline to: {model_path} ({model_size_mb:.3f} MB)")
    print(f"Saved metadata to:      {metadata_path}")
    print(f"Saved 7 charts to:      {graphs_dir}")


if __name__ == "__main__":
    main()
