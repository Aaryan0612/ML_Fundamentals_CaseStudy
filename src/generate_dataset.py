"""
Synthetic Residential Electricity Consumption Dataset Generator
Case Study No. 189: Electricity Consumption Prediction System Using Machine Learning

Generates 1,000 realistic residential electricity records with physical, seasonal,
and non-linear thermal interactions (e.g., AC cooling surges in summer).
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_electricity_dataset(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    seasons = np.array(["Summer", "Monsoon", "Winter", "Spring"])
    season_probs = [0.30, 0.25, 0.25, 0.20]
    season = rng.choice(seasons, size=n_samples, p=season_probs)

    # Ambient temperature (°C) conditioned on season (Indian residential climate)
    temp_params = {
        "Summer": (35.5, 3.2, 28.0, 44.0),
        "Monsoon": (28.0, 2.4, 22.0, 34.0),
        "Winter": (18.5, 3.0, 10.0, 25.0),
        "Spring": (26.5, 2.8, 20.0, 33.0),
    }
    temperature_c = np.empty(n_samples, dtype=float)
    for s, (mean, std, low, high) in temp_params.items():
        mask = season == s
        temperature_c[mask] = np.clip(rng.normal(mean, std, mask.sum()), low, high)
    temperature_c = np.round(temperature_c, 1)

    # Household size (1 to 8 members, peaking at 3-5)
    size_probs = [0.05, 0.14, 0.22, 0.25, 0.16, 0.10, 0.05, 0.03]
    household_size = rng.choice(np.arange(1, 9), size=n_samples, p=size_probs)

    # Major appliance count (correlated with household size)
    appliance_count = np.clip(
        np.round(2.5 + 1.45 * household_size + rng.normal(0, 2.1, n_samples)),
        2,
        18,
    ).astype(int)

    # Previous month's electricity usage (kWh)
    household_habit = rng.normal(0, 32, n_samples)
    previous_usage_kwh = np.clip(
        55.0
        + 38.0 * household_size
        + 21.0 * appliance_count
        + 2.8 * np.maximum(0.0, temperature_c - 24.0)
        + household_habit,
        65.0,
        920.0,
    )
    previous_usage_kwh = np.round(previous_usage_kwh, 1)

    # Non-linear thermal load (AC cooling surge above 28°C, water-heater load below 18°C)
    cooling_excess = np.maximum(0.0, temperature_c - 28.0)
    heating_excess = np.maximum(0.0, 18.0 - temperature_c)

    cooling_load = 4.6 * (cooling_excess ** 1.45) + 0.65 * cooling_excess * appliance_count
    heating_load = 3.2 * (heating_excess ** 1.35) + 0.35 * heating_excess * household_size

    season_offset_map = {
        "Summer": 32.0,
        "Monsoon": 8.0,
        "Winter": 14.0,
        "Spring": -12.0,
    }
    season_offset = np.array([season_offset_map[s] for s in season])

    # Target: current month's electricity consumption (kWh)
    noise = rng.normal(0, 18.0, n_samples)
    electricity_consumption_kwh = (
        20.0
        + 0.48 * previous_usage_kwh
        + 17.5 * household_size
        + 12.5 * appliance_count
        + cooling_load
        + heating_load
        + season_offset
        + noise
    )
    electricity_consumption_kwh = np.round(np.clip(electricity_consumption_kwh, 75.0, 1300.0), 1)

    df = pd.DataFrame(
        {
            "household_size": household_size,
            "previous_usage_kwh": previous_usage_kwh,
            "temperature_c": temperature_c,
            "appliance_count": appliance_count,
            "season": season,
            "electricity_consumption_kwh": electricity_consumption_kwh,
        }
    )

    # Introduce ~1.5% realistic missing values in two input features (never in target)
    # so the preprocessing Pipeline demonstrates leakage-free imputation.
    missing_temp_idx = rng.choice(n_samples, size=8, replace=False)
    missing_prev_idx = rng.choice(n_samples, size=7, replace=False)
    df.loc[missing_temp_idx, "temperature_c"] = np.nan
    df.loc[missing_prev_idx, "previous_usage_kwh"] = np.nan

    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    output_path = data_dir / "electricity_consumption.csv"
    df = generate_electricity_dataset(n_samples=1000, random_state=42)
    df.to_csv(output_path, index=False)
    print(f"Saved dataset to {output_path} with shape {df.shape}")
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nSummary statistics:")
    print(df.describe().round(2))


if __name__ == "__main__":
    main()
