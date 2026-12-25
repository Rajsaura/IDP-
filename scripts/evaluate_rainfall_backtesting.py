import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from tensorflow.keras.models import load_model


# --------------------------------------------------
# 1. LOAD EXISTING MODEL AND SEQUENCE DATA
# --------------------------------------------------

raw = np.load(
    "data/processed/weather_sequences.npz",
    allow_pickle=True
)

scaled = np.load(
    "data/processed/weather_sequences_scaled.npz",
    allow_pickle=True
)

model = load_model("models/weather_bilstm.keras")
scaler = joblib.load("data/processed/weather_scaler.pkl")

X_raw = raw["X"]
y_raw = raw["y"]
X_scaled = scaled["X"]

raw_dates = pd.to_datetime(raw["target_start_dates"])
scaled_dates = pd.to_datetime(scaled["target_start_dates"])

district_labels = raw["district_labels"]

unique_districts = np.unique(district_labels)

assert len(X_raw) == len(X_scaled)
assert np.array_equal(raw_dates, scaled_dates)

print("========== DATA LOADED ==========")
print("Districts:", len(unique_districts))
print("Raw X:", X_raw.shape)
print("Scaled X:", X_scaled.shape)


# --------------------------------------------------
# 2. FORECAST ORIGINS
# --------------------------------------------------

forecast_origins = [
    "2020-01-01",
    "2021-01-01",
    "2022-01-01"
]


# --------------------------------------------------
# 3. BUILD RAINFALL CLIMATOLOGY
# --------------------------------------------------

daily = pd.read_csv(
    "data/raw/tamil_nadu_daily_weather.csv"
)

daily["date"] = pd.to_datetime(daily["date"])

daily["district"] = (
    daily["district"]
    .astype(str)
    .str.strip()
    .str.lower()
)

daily["year"] = daily["date"].dt.year
daily["month"] = daily["date"].dt.month

# Aggregate daily rainfall into monthly totals.
monthly = (
    daily.groupby(
        ["district", "year", "month"],
        as_index=False
    )["rainfall"]
    .sum()
)

# Use only 2011-2019 to calculate climatology.
training_rainfall = monthly[
    monthly["year"].between(2011, 2019)
].copy()

climatology = (
    training_rainfall.groupby(
        ["district", "month"]
    )["rainfall"]
    .agg(["mean", "median"])
    .reset_index()
)

climatology_lookup = climatology.set_index(
    ["district", "month"]
)

print("\n========== CLIMATOLOGY ==========")
print("Climatology records:", len(climatology))


# --------------------------------------------------
# 4. GENERATE FORECASTS
# --------------------------------------------------

all_results = []

for origin in forecast_origins:

    print(f"\nProcessing forecast origin: {origin}")

    indices = np.where(
        raw_dates == pd.Timestamp(origin)
    )[0]

    if len(indices) != len(unique_districts):
        raise ValueError(
            f"Expected {len(unique_districts)} districts "
            f"but found {len(indices)} for {origin}"
        )

    # BiLSTM predictions
    predictions_scaled = model.predict(
        X_scaled[indices],
        verbose=0
    )

    predictions = scaler.inverse_transform(
        predictions_scaled.reshape(-1, 5)
    ).reshape(predictions_scaled.shape)

    # Reverse rainfall log1p transformation.
    predictions[:, :, 3] = np.expm1(
        np.maximum(predictions[:, :, 3], 0)
    )

    # Actual rainfall for the next six months.
    actual = y_raw[indices, :, 3]

    # Seasonal-naive: previous year's same months.
    seasonal_naive = X_raw[indices, :6, 3]

    for position, sample_index in enumerate(indices):

        district = str(
            district_labels[sample_index]
        ).strip().lower()

        for horizon in range(6):

            target_date = (
                pd.Timestamp(origin)
                + pd.DateOffset(months=horizon)
            )

            target_month = target_date.month

            key = (district, target_month)

            if key not in climatology_lookup.index:
                raise ValueError(
                    f"Missing climatology for {key}"
                )

            climate_mean = climatology_lookup.loc[
                key, "mean"
            ]

            climate_median = climatology_lookup.loc[
                key, "median"
            ]

            all_results.append({

                "forecast_origin": origin,
                "district": district,
                "target_month": target_date.strftime("%Y-%m"),
                "month_ahead": horizon + 1,

                "actual": actual[position, horizon],

                "bilstm_prediction":
                    predictions[position, horizon, 3],

                "seasonal_naive_prediction":
                    seasonal_naive[position, horizon],

                "climatology_mean_prediction":
                    climate_mean,

                "climatology_median_prediction":
                    climate_median

            })


# --------------------------------------------------
# 5. CALCULATE ERRORS
# --------------------------------------------------

results = pd.DataFrame(all_results)

methods = {
    "bilstm": "bilstm_prediction",
    "seasonal_naive": "seasonal_naive_prediction",
    "climatology_mean": "climatology_mean_prediction",
    "climatology_median": "climatology_median_prediction"
}

for method, prediction_column in methods.items():

    results[f"{method}_error"] = (
        results["actual"] - results[prediction_column]
    ).abs()

    results[f"{method}_squared_error"] = (
        results["actual"] - results[prediction_column]
    ) ** 2


# --------------------------------------------------
# 6. OVERALL METRICS BY FORECAST ORIGIN
# --------------------------------------------------

print("\n========== OVERALL RAINFALL METRICS ==========")

overall_results = []

for origin in forecast_origins:

    subset = results[
        results["forecast_origin"] == origin
    ]

    print(f"\nForecast origin: {origin}")

    for method in methods:

        mae = subset[f"{method}_error"].mean()

        rmse = np.sqrt(
            subset[f"{method}_squared_error"].mean()
        )

        overall_results.append({
            "forecast_origin": origin,
            "method": method,
            "MAE": mae,
            "RMSE": rmse
        })

        print(
            f"{method:20s} "
            f"MAE: {mae:.4f} "
            f"RMSE: {rmse:.4f}"
        )


overall_df = pd.DataFrame(overall_results)


# --------------------------------------------------
# 7. HORIZON-WISE METRICS
# --------------------------------------------------

horizon_results = []

for origin in forecast_origins:

    for horizon in range(1, 7):

        subset = results[
            (results["forecast_origin"] == origin) &
            (results["month_ahead"] == horizon)
        ]

        for method in methods:

            mae = subset[f"{method}_error"].mean()

            rmse = np.sqrt(
                subset[f"{method}_squared_error"].mean()
            )

            horizon_results.append({
                "forecast_origin": origin,
                "month_ahead": horizon,
                "method": method,
                "MAE": mae,
                "RMSE": rmse
            })


horizon_df = pd.DataFrame(horizon_results)


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

results.to_csv(
    output_dir / "rainfall_backtesting_predictions.csv",
    index=False
)

overall_df.to_csv(
    output_dir / "rainfall_backtesting_overall_metrics.csv",
    index=False
)

horizon_df.to_csv(
    output_dir / "rainfall_backtesting_horizon_metrics.csv",
    index=False
)

print("\n========== BACKTESTING COMPLETE ==========")

print("Total prediction records:", len(results))
print("Expected records:", 3 * 38 * 6)

print("\nFiles saved:")
print("1. rainfall_backtesting_predictions.csv")
print("2. rainfall_backtesting_overall_metrics.csv")
print("3. rainfall_backtesting_horizon_metrics.csv")