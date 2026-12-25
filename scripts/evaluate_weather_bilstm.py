import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load scaled sequences
data = np.load(
    "data/processed/weather_sequences_scaled.npz",
    allow_pickle=True
)

X = data["X"]
y = data["y"]

test_mask = data["test_mask"]

X_test = X[test_mask]
y_test = y[test_mask]

weather_features = data["weather_features"].tolist()

# 2. Load trained model and scaler
model = tf.keras.models.load_model(
    "models/weather_bilstm.keras"
)

scaler = joblib.load(
    "data/processed/weather_scaler.pkl"
)

# 3. Generate BiLSTM predictions
print("\n========== GENERATING PREDICTIONS ==========")

bilstm_scaled = model.predict(
    X_test,
    verbose=1
)

# 4. Seasonal-naive predictions
# Input positions 0-5 correspond to the same
# calendar months in the previous year.
baseline_scaled = X_test[:, :6, :5]

# 5. Convert predictions and actual values
# back to their original weather units.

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
bilstm_predictions = inverse_transform_weather(bilstm_scaled)
baseline_predictions = inverse_transform_weather(baseline_scaled)

# 6. Calculate overall and per-variable metrics
results = []

print("\n========== TEST SET EVALUATION ==========")
print("Test samples:", len(X_test))

for i, feature in enumerate(weather_features):

    actual_values = actual[:, :, i].flatten()
    bilstm_values = bilstm_predictions[:, :, i].flatten()
    baseline_values = baseline_predictions[:, :, i].flatten()

    bilstm_mae = mean_absolute_error(
        actual_values, bilstm_values
    )

    bilstm_rmse = np.sqrt(
        mean_squared_error(actual_values, bilstm_values)
    )

    baseline_mae = mean_absolute_error(
        actual_values, baseline_values
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(actual_values, baseline_values)
    )

    results.append({
        "weather_variable": feature,
        "bilstm_mae": bilstm_mae,
        "bilstm_rmse": bilstm_rmse,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse
    })

    print(f"\n{feature}")
    print(f"BiLSTM MAE:       {bilstm_mae:.4f}")
    print(f"BiLSTM RMSE:      {bilstm_rmse:.4f}")
    print(f"Baseline MAE:     {baseline_mae:.4f}")
    print(f"Baseline RMSE:    {baseline_rmse:.4f}")

# 7. Save evaluation results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/processed/weather_model_evaluation.csv",
    index=False
)

print("\n========== EVALUATION RESULTS ==========")
print(results_df.to_string(index=False))

print("\nSaved: data/processed/weather_model_evaluation.csv")
print("\n========== EVALUATION COMPLETE ==========")