import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# 1. Load original sequences
data = np.load(
    "data/processed/weather_sequences.npz",
    allow_pickle=True
)

X = data["X"].copy()
y = data["y"].copy()

train_mask = data["train_mask"]
val_mask = data["val_mask"]
test_mask = data["test_mask"]

# 2. Apply log1p to rainfall only
# Weather feature index 3 = rainfall

X[:, :, 3] = np.log1p(X[:, :, 3])
y[:, :, 3] = np.log1p(y[:, :, 3])

# 3. Fit scaler using training data only
X_train_weather = X[train_mask, :, :5]
y_train_weather = y[train_mask]

training_weather = np.concatenate([
    X_train_weather.reshape(-1, 5),
    y_train_weather.reshape(-1, 5)
])

scaler = StandardScaler()
scaler.fit(training_weather)

# 4. Scale input weather features
X_scaled = X.copy()

X_scaled[:, :, :5] = scaler.transform(
    X[:, :, :5].reshape(-1, 5)
).reshape(X[:, :, :5].shape)

# 5. Scale target weather features
y_scaled = scaler.transform(
    y.reshape(-1, 5)
).reshape(y.shape)

# 6. Save scaled sequences
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    output_dir / "weather_sequences_scaled.npz",
    X=X_scaled,
    y=y_scaled,
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask,
    district_labels=data["district_labels"],
    target_start_dates=data["target_start_dates"],
    input_features=data["input_features"],
    weather_features=data["weather_features"]
)

joblib.dump(
    scaler,
    output_dir / "weather_scaler.pkl"
)

print("\n========== UPDATED SCALING ==========")
print("X shape:", X_scaled.shape)
print("y shape:", y_scaled.shape)
print("Rainfall transformation: log1p")
print("Scaler fitted on training data only")
print("Saved updated sequences and scaler")
print("\n========== COMPLETE ==========")