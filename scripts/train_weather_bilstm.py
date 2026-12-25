import numpy as np
import tensorflow as tf
from pathlib import Path

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    Reshape
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

# 1. Set reproducibility seeds
np.random.seed(42)
tf.random.set_seed(42)

# 2. Load scaled sequences
data = np.load(
    "data/processed/weather_sequences_scaled.npz",
    allow_pickle=True
)

X = data["X"]
y = data["y"]

train_mask = data["train_mask"]
val_mask = data["val_mask"]

# 3. Separate training and validation data
X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

print("\n========== TRAINING DATA ==========")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

# 4. Build the BiLSTM model
model = Sequential([
    Input(shape=(12, 45)),

    Bidirectional(
        LSTM(64, return_sequences=False)
    ),

    Dropout(0.2),

    Dense(64, activation="relu"),

    Dense(30),

    Reshape((6, 5))
])

# 5. Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae"]
)

print("\n========== MODEL SUMMARY ==========")
model.summary()

# 6. Callbacks
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=12,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=0.00001
)

# 7. Train the model
print("\n========== TRAINING STARTED ==========")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[
        early_stopping,
        reduce_lr
    ],
    shuffle=True,
    verbose=1
)

# 8. Save the trained model
output_dir = Path("models")
output_dir.mkdir(parents=True, exist_ok=True)

model.save(
    output_dir / "weather_bilstm.keras"
)

# 9. Save training history
np.savez(
    "data/processed/bilstm_training_history.npz",
    loss=history.history["loss"],
    val_loss=history.history["val_loss"],
    mae=history.history["mae"],
    val_mae=history.history["val_mae"]
)

print("\n========== TRAINING COMPLETE ==========")
print("Epochs completed:", len(history.history["loss"]))
print("Best validation loss:", min(history.history["val_loss"]))
print("Best validation MAE:", min(history.history["val_mae"]))
print("Model saved: models/weather_bilstm.keras")