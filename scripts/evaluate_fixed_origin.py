import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# 1. LOAD EXISTING DATA, MODEL AND SCALER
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

print("Unique districts:", len(unique_districts))
print("District names:", unique_districts)

weather_features = [
    "avg_temperature",
    "max_temperature",
    "min_temperature",
    "rainfall",
    "humidity"
]

# Confirm that the two files have matching samples.
assert len(X_raw) == len(X_scaled)
assert np.array_equal(raw_dates, scaled_dates)

print("========== DATA LOADED ==========")
print("Raw X:", X_raw.shape)
print("Scaled X:", X_scaled.shape)
print("Raw y:", y_raw.shape)
print("Districts:", len(district_labels))


# --------------------------------------------------
# 2. DEFINE FIXED FORECAST ORIGINS
# --------------------------------------------------

forecast_origins = [
    "2023-01-01",
    "2024-01-01"
]

all_results = []


# --------------------------------------------------
# 3. GENERATE FIXED-ORIGIN FORECASTS
# --------------------------------------------------

for origin in forecast_origins:

    print(f"\n========== FORECAST ORIGIN: {origin} ==========")

    indices = np.where(
        raw_dates == pd.Timestamp(origin)
    )[0]

    if len(indices) != len(unique_districts):
        raise ValueError(
            f"Expected {len(unique_districts)} districts "
            f"for {origin}, but found {len(indices)} samples."
        )

    # One 12-month input window per district.
    X_test = X_scaled[indices]

    # Actual next six months, in original units.
    y_actual = y_raw[indices].copy()

    # Predict six months.
    predictions_scaled = model.predict(
        X_test,
        verbose=0
    )

    # Reverse standardization.
    predictions = scaler.inverse_transform(
        predictions_scaled.reshape(-1, 5)
    ).reshape(predictions_scaled.shape)

    # Reverse log1p transformation for rainfall.
    predictions[:, :, 3] = np.expm1(
        np.maximum(predictions[:, :, 3], 0)
    )

    # Seasonal-naive baseline:
    # Same six months from the previous year.
    baseline = X_raw[indices, :6, :5].copy()

    # Identify district for each sample using its one-hot features.
    for position, sample_index in enumerate(indices):

        district = str(district_labels[sample_index])

        for horizon in range(6):

            target_month = (
                pd.Timestamp(origin)
                + pd.DateOffset(months=horizon)
            ).strftime("%Y-%m")

            for feature_index, feature in enumerate(weather_features):

                actual_value = y_actual[position, horizon, feature_index]
                predicted_value = predictions[position, horizon, feature_index]
                baseline_value = baseline[position, horizon, feature_index]

                all_results.append({
                    "forecast_origin": origin,
                    "district": district,
                    "target_month": target_month,
                    "month_ahead": horizon + 1,
                    "weather_variable": feature,
                    "actual": actual_value,
                    "bilstm_prediction": predicted_value,
                    "baseline_prediction": baseline_value
                })


# --------------------------------------------------
# 4. CREATE RESULTS DATAFRAME
# --------------------------------------------------

results = pd.DataFrame(all_results)

results["bilstm_error"] = (
    results["actual"] - results["bilstm_prediction"]
).abs()

results["baseline_error"] = (
    results["actual"] - results["baseline_prediction"]
).abs()

results["bilstm_squared_error"] = (
    results["actual"] - results["bilstm_prediction"]
) ** 2

results["baseline_squared_error"] = (
    results["actual"] - results["baseline_prediction"]
) ** 2


# --------------------------------------------------
# 5. OVERALL METRICS FOR EACH FORECAST ORIGIN
# --------------------------------------------------

print("\n========== FIXED-ORIGIN EVALUATION ==========")

for origin in forecast_origins:

    print(f"\nForecast origin: {origin}")

    subset = results[
        results["forecast_origin"] == origin
    ]

    for feature in weather_features:

        variable_data = subset[
            subset["weather_variable"] == feature
        ]

        bilstm_mae = variable_data["bilstm_error"].mean()
        baseline_mae = variable_data["baseline_error"].mean()

        bilstm_rmse = np.sqrt(
            variable_data["bilstm_squared_error"].mean()
        )

        baseline_rmse = np.sqrt(
            variable_data["baseline_squared_error"].mean()
        )

        print(f"\n{feature}")
        print(f"BiLSTM MAE:   {bilstm_mae:.4f}")
        print(f"Baseline MAE: {baseline_mae:.4f}")
        print(f"BiLSTM RMSE:  {bilstm_rmse:.4f}")
        print(f"Baseline RMSE:{baseline_rmse:.4f}")

# --------------------------------------------------
# 6. VARIABLE-WISE AND HORIZON-WISE EVALUATION
# --------------------------------------------------

print("\n========== VARIABLE-WISE, HORIZON-WISE EVALUATION ==========")

horizon_results = []

for origin in forecast_origins:

    print(f"\n{'=' * 65}")
    print(f"FORECAST ORIGIN: {origin}")
    print(f"{'=' * 65}")

    for feature in weather_features:

        print(f"\nWeather variable: {feature}")

        variable_data = results[
            (results["forecast_origin"] == origin) &
            (results["weather_variable"] == feature)
        ]

        for horizon in range(1, 7):

            horizon_data = variable_data[
                variable_data["month_ahead"] == horizon
            ]

            # BiLSTM metrics
            bilstm_mae = horizon_data["bilstm_error"].mean()

            bilstm_rmse = np.sqrt(
                horizon_data["bilstm_squared_error"].mean()
            )

            # Seasonal-naive baseline metrics
            baseline_mae = horizon_data["baseline_error"].mean()

            baseline_rmse = np.sqrt(
                horizon_data["baseline_squared_error"].mean()
            )

            horizon_results.append({
                "forecast_origin": origin,
                "weather_variable": feature,
                "month_ahead": horizon,
                "bilstm_mae": bilstm_mae,
                "baseline_mae": baseline_mae,
                "bilstm_rmse": bilstm_rmse,
                "baseline_rmse": baseline_rmse
            })

            print(
                f"Month {horizon}: "
                f"BiLSTM MAE = {bilstm_mae:.4f}, "
                f"Baseline MAE = {baseline_mae:.4f}, "
                f"BiLSTM RMSE = {bilstm_rmse:.4f}, "
                f"Baseline RMSE = {baseline_rmse:.4f}"
            )

# Convert results into a DataFrame
horizon_df = pd.DataFrame(horizon_results)

# Save detailed horizon-wise metrics
horizon_output = Path(
    "data/processed/horizon_wise_evaluation.csv"
)

horizon_df.to_csv(horizon_output, index=False)

print("\nHorizon-wise evaluation saved:", horizon_output)

# --------------------------------------------------
# 7. PHYSICAL PLAUSIBILITY
# --------------------------------------------------

print("\n========== PHYSICAL PLAUSIBILITY ==========")

rainfall_predictions = results[
    results["weather_variable"] == "rainfall"
]["bilstm_prediction"]

humidity_predictions = results[
    results["weather_variable"] == "humidity"
]["bilstm_prediction"]

temperature_predictions = results[
    results["weather_variable"].isin([
        "max_temperature",
        "min_temperature"
    ])
]

temperature_wide = temperature_predictions.pivot_table(
    index=["forecast_origin", "district", "target_month"],
    columns="weather_variable",
    values="bilstm_prediction"
)

print(
    "Negative rainfall predictions:",
    (rainfall_predictions < 0).sum()
)

print(
    "Humidity below 0:",
    (humidity_predictions < 0).sum()
)

print(
    "Humidity above 100:",
    (humidity_predictions > 100).sum()
)

print(
    "Minimum temperature above maximum:",
    (
        temperature_wide["min_temperature"]
        > temperature_wide["max_temperature"]
    ).sum()
)

# --------------------------------------------------
# 8. INVESTIGATE HIGH RAINFALL ERRORS
# --------------------------------------------------

print("\n========== RAINFALL ERROR INVESTIGATION ==========")

rainfall_month5 = results[
    (results["forecast_origin"] == "2024-01-01") &
    (results["weather_variable"] == "rainfall") &
    (results["month_ahead"] == 5)
].copy()

rainfall_month5["absolute_error"] = (
    rainfall_month5["actual"] -
    rainfall_month5["bilstm_prediction"]
).abs()

rainfall_month5 = rainfall_month5.sort_values(
    "absolute_error",
    ascending=False
)

print("\nTop 10 districts with highest rainfall errors:")

print(
    rainfall_month5[
        [
            "district",
            "actual",
            "bilstm_prediction",
            "baseline_prediction",
            "absolute_error"
        ]
    ].head(10).to_string(index=False)
)

print("\nAverage actual rainfall:",
      rainfall_month5["actual"].mean())

print("Average BiLSTM rainfall:",
      rainfall_month5["bilstm_prediction"].mean())

print("Average baseline rainfall:",
      rainfall_month5["baseline_prediction"].mean())

# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

output_path = Path(
    "data/processed/fixed_origin_evaluation.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

results.to_csv(output_path, index=False)

print("\n========== EVALUATION COMPLETE ==========")
print("Total forecast records:", len(results))
print("Saved:", output_path)