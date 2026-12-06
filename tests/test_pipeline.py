"""
Automated Test Suite for Case Study No. 189:
Electricity Consumption Prediction System Using Machine Learning.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import build_selected_pipeline
from src.generate_dataset import generate_electricity_dataset
from src.train_models import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE, TARGET_COL, TEST_SIZE
DATA_PATH = PROJECT_ROOT / "data" / "electricity_consumption.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "electricity_consumption_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

EXPECTED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL]
EXPECTED_MODELS = {
    "Linear Regression",
    "Polynomial Regression (Degree 2, Ridge)",
    "Decision Tree Regressor",
    "Random Forest Regressor",
}


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    assert DATA_PATH.exists(), f"Dataset file missing: {DATA_PATH}"
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="module")
def loaded_pipeline():
    assert MODEL_PATH.exists(), f"Model artifact missing: {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def metadata() -> dict:
    assert METADATA_PATH.exists(), f"Metadata file missing: {METADATA_PATH}"
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def test_dataset_schema_and_size(dataset: pd.DataFrame) -> None:
    assert dataset.shape == (1000, 6)
    assert list(dataset.columns) == EXPECTED_COLUMNS
    assert set(dataset["season"].dropna().unique()) == {"Summer", "Monsoon", "Winter", "Spring"}


def test_no_missing_target_values(dataset: pd.DataFrame) -> None:
    assert dataset[TARGET_COL].isna().sum() == 0
    assert (dataset[TARGET_COL] > 0).all()


def test_deterministic_dataset_generation(dataset: pd.DataFrame) -> None:
    df_a = generate_electricity_dataset(n_samples=1000, random_state=42)
    df_b = generate_electricity_dataset(n_samples=1000, random_state=42)
    pd.testing.assert_frame_equal(df_a, df_b)
    pd.testing.assert_frame_equal(dataset, df_a)


def test_model_artifact_loading(loaded_pipeline) -> None:
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    assert size_mb < 10.0
    assert "preprocessor" in loaded_pipeline.named_steps
    assert "model" in loaded_pipeline.named_steps


def test_pipeline_handles_missing_values(loaded_pipeline) -> None:
    missing_row = pd.DataFrame(
        [
            {
                "household_size": 4,
                "previous_usage_kwh": np.nan,
                "temperature_c": np.nan,
                "appliance_count": 8,
                "season": np.nan,
            }
        ]
    )
    preds = loaded_pipeline.predict(missing_row)
    assert len(preds) == 1
    assert np.isfinite(preds[0])
    assert 50.0 <= float(preds[0]) <= 1500.0


def test_valid_numeric_predictions(loaded_pipeline) -> None:
    batch = pd.DataFrame(
        [
            {"household_size": 2, "previous_usage_kwh": 190.0, "temperature_c": 24.0, "appliance_count": 5, "season": "Spring"},
            {"household_size": 4, "previous_usage_kwh": 410.0, "temperature_c": 38.5, "appliance_count": 10, "season": "Summer"},
            {"household_size": 6, "previous_usage_kwh": 560.0, "temperature_c": 15.0, "appliance_count": 14, "season": "Winter"},
        ]
    )
    preds = loaded_pipeline.predict(batch)
    assert preds.shape == (3,)
    assert np.all(np.isfinite(preds))
    assert np.all((preds > 50.0) & (preds < 1500.0))


def test_prediction_physical_sanity(loaded_pipeline) -> None:
    small_spring = pd.DataFrame(
        [{"household_size": 2, "previous_usage_kwh": 190.0, "temperature_c": 24.0, "appliance_count": 5, "season": "Spring"}]
    )
    family_summer = pd.DataFrame(
        [{"household_size": 4, "previous_usage_kwh": 410.0, "temperature_c": 38.5, "appliance_count": 10, "season": "Summer"}]
    )
    hotter_summer = pd.DataFrame(
        [{"household_size": 4, "previous_usage_kwh": 410.0, "temperature_c": 42.5, "appliance_count": 10, "season": "Summer"}]
    )
    fewer_appliances = pd.DataFrame(
        [{"household_size": 4, "previous_usage_kwh": 410.0, "temperature_c": 38.5, "appliance_count": 7, "season": "Summer"}]
    )

    pred_small = float(loaded_pipeline.predict(small_spring)[0])
    pred_summer = float(loaded_pipeline.predict(family_summer)[0])
    pred_hotter = float(loaded_pipeline.predict(hotter_summer)[0])
    pred_fewer_app = float(loaded_pipeline.predict(fewer_appliances)[0])

    assert pred_summer > pred_small
    assert pred_hotter > pred_summer
    assert pred_fewer_app < pred_summer


def test_four_models_and_metrics_present(metadata: dict) -> None:
    comparison = metadata.get("model_comparison", [])
    assert len(comparison) == 4
    model_names = {entry["Model"] for entry in comparison}
    assert model_names == EXPECTED_MODELS

    required_metric_keys = {
        "CV_MAE",
        "CV_RMSE",
        "CV_R2",
        "Test_MAE",
        "Test_RMSE",
        "Test_R2",
        "Hyperparameters",
    }
    for entry in comparison:
        assert required_metric_keys.issubset(entry.keys())
        assert entry["CV_MAE"] > 0
        assert entry["CV_RMSE"] >= entry["CV_MAE"]
        assert 0.0 < entry["CV_R2"] <= 1.0
        assert entry["Test_MAE"] > 0
        assert entry["Test_RMSE"] >= entry["Test_MAE"]
        assert 0.0 < entry["Test_R2"] <= 1.0

    # Confirm model selection used lowest mean outer CV RMSE
    lowest_cv_rmse_model = min(comparison, key=lambda r: r["CV_RMSE"])["Model"]
    assert metadata["best_model"] == lowest_cv_rmse_model


def test_metadata_and_model_agreement(loaded_pipeline, metadata: dict) -> None:
    best_model = metadata["best_model"]
    estimator = loaded_pipeline.named_steps["model"]
    preprocessor = loaded_pipeline.named_steps["preprocessor"]
    num_pipe = preprocessor.named_transformers_["num"]

    expected_class_map = {
        "Linear Regression": "LinearRegression",
        "Polynomial Regression (Degree 2, Ridge)": "Ridge",
        "Decision Tree Regressor": "DecisionTreeRegressor",
        "Random Forest Regressor": "RandomForestRegressor",
    }
    assert type(estimator).__name__ == expected_class_map[best_model]

    hyperparams = metadata.get("best_model_hyperparameters", {})
    for param, value in hyperparams.items():
        assert getattr(estimator, param) == value

    if best_model == "Polynomial Regression (Degree 2, Ridge)":
        assert "poly" in num_pipe.named_steps
        assert num_pipe.named_steps["poly"].degree == 2

    # Confirm dataset counts and feature importance metadata exist
    assert metadata["dataset"]["total_records"] == 1000
    assert metadata["dataset"]["train_records"] == 800
    assert metadata["dataset"]["test_records"] == 200
    assert metadata["dataset"]["target_missing_values"] == 0
    assert len(metadata.get("feature_importance", [])) == 5


def test_fallback_rebuilds_exact_selected_model(
    dataset: pd.DataFrame, loaded_pipeline, metadata: dict
) -> None:
    from sklearn.model_selection import train_test_split

    X = dataset[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = dataset[TARGET_COL]
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    rebuilt = build_selected_pipeline(
        metadata["best_model"], metadata.get("best_model_hyperparameters", {})
    )
    rebuilt.fit(X_train, y_train)

    assert type(rebuilt.named_steps["model"]) is type(loaded_pipeline.named_steps["model"])
    np.testing.assert_allclose(rebuilt.predict(X_test), loaded_pipeline.predict(X_test), rtol=1e-6)
