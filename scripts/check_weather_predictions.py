import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

# Load data
data = np.load(
    "data/processed/weather_sequences_scaled.npz",
    allow_pickle=True
)

X = data["X"]
y = data["y"]

test_mask = data["test_mask"]
districts = data["district_labels"][test_mask]

X_test = X[test_mask]
y_test = y[test_mask]

dates = pd.to_datetime(
    data["target_start_dates"][test_mask]
)

features = data["weather_features"].tolist()

# Load model and scaler
model = tf.keras.models.load_model(
    "models/weather_bilstm.keras"
)

scaler = joblib.load(
    "data/processed/weather_scaler.pkl"
)

# Predict
pred_scaled = model.predict(X_test, verbose=0)

# Convert back to original units
def inverse_transform_weather(values):
    original_shape = values.shape

    restored = scaler.inverse_transform(
        values.reshape(-1, 5)
    )

    # Convert log1p rainfall back to millimetres.
    # Enforce the physical lower bound of zero.
    restored[:, 3] = np.expm1(
        np.maximum(restored[:, 3], 0)
    )

    return restored.reshape(original_shape)

actual = inverse_transform_weather(y_test)
predicted = inverse_transform_weather(pred_scaled)

# 1. Evaluate each forecast horizon
print("\n========== HORIZON-WISE MAE ==========")

horizon_results = []

for month in range(6):

    print(f"\nForecast Month {month + 1}")

    for i, feature in enumerate(features):

        mae = np.mean(
            np.abs(actual[:, month, i] -
                   predicted[:, month, i])
        )

        horizon_results.append({
            "forecast_month": month + 1,
            "variable": feature,
            "mae": mae
        })

        print(f"{feature}: {mae:.4f}")

pd.DataFrame(horizon_results).to_csv(
    "data/processed/horizon_wise_mae.csv",
    index=False
)

# 2. Check physical plausibility
print("\n========== PHYSICAL PLAUSIBILITY ==========")

rainfall = predicted[:, :, 3]
humidity = predicted[:, :, 4]
max_temp = predicted[:, :, 1]
min_temp = predicted[:, :, 2]

print("Negative rainfall predictions:",
      np.sum(rainfall < 0))

print("Humidity below 0:",
      np.sum(humidity < 0))

print("Humidity above 100:",
      np.sum(humidity > 100))

print("Minimum temperature above maximum:",
      np.sum(min_temp > max_temp))

# 3. District-wise average temperature MAE
print("\n========== DISTRICT-WISE TEMPERATURE MAE ==========")

district_results = []

for district in np.unique(districts):

    mask = districts == district

    mae = np.mean(
        np.abs(
            actual[mask, :, 0] -
            predicted[mask, :, 0]
        )
    )

    district_results.append({
        "district": district,
        "avg_temperature_mae": mae
    })

district_df = pd.DataFrame(district_results)

district_df = district_df.sort_values(
    "avg_temperature_mae"
)

print(district_df.to_string(index=False))

district_df.to_csv(
    "data/processed/district_wise_mae.csv",
    index=False
)

print("\n========== DIAGNOSTICS COMPLETE ==========")