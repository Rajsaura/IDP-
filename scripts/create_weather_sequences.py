import numpy as np
import pandas as pd
from pathlib import Path

# 1. Load the monthly weather dataset
file_path = "data/processed/tamil_nadu_monthly_weather_cleaned.csv"
df = pd.read_csv(file_path)

# 2. Create date column and sort the records
df["date"] = pd.to_datetime(
    df[["year", "month"]].assign(day=1)
)

df = df.sort_values(
    ["district", "date"]
).reset_index(drop=True)

# 3. Weather variables used by the model
weather_features = [
    "avg_temperature",
    "max_temperature",
    "min_temperature",
    "rainfall",
    "humidity"
]

# 4. Add month seasonality features
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# 5. Create a consistent district one-hot encoding
district_dummies = pd.get_dummies(
    df["district_clean"],
    prefix="district",
    dtype=float
)

df = pd.concat([df, district_dummies], axis=1)

district_features = district_dummies.columns.tolist()

input_features = (
    weather_features
    + ["month_sin", "month_cos"]
    + district_features
)

# 6. Create input and target sequences
X = []
y = []
district_labels = []
target_start_dates = []

INPUT_MONTHS = 12
FORECAST_MONTHS = 6

for district, group in df.groupby("district_clean"):

    group = group.sort_values("date").reset_index(drop=True)

    # Check monthly continuity
    expected_dates = pd.date_range(
        start=group["date"].min(),
        periods=len(group),
        freq="MS"
    )

    assert group["date"].tolist() == expected_dates.tolist(), (
        f"Missing or irregular months in {district}"
    )

    input_data = group[input_features].to_numpy(dtype=np.float32)
    target_data = group[weather_features].to_numpy(dtype=np.float32)
    dates = group["date"].to_numpy()

    for end_index in range(
        INPUT_MONTHS - 1,
        len(group) - FORECAST_MONTHS
    ):

        input_sequence = input_data[
            end_index - INPUT_MONTHS + 1 : end_index + 1
        ]

        target_sequence = target_data[
            end_index + 1 : end_index + 1 + FORECAST_MONTHS
        ]

        X.append(input_sequence)
        y.append(target_sequence)

        district_labels.append(district)
        target_start_dates.append(dates[end_index + 1])

# 7. Convert sequences into NumPy arrays
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

target_start_dates = pd.to_datetime(target_start_dates)

# 8. Split chronologically using target start dates.
# Each six-month target must stay completely within its split.

train_mask = (
    (target_start_dates >= "2011-01-01") &
    (target_start_dates <= "2019-07-01")
)

val_mask = (
    (target_start_dates >= "2020-01-01") &
    (target_start_dates <= "2022-07-01")
)

test_mask = (
    (target_start_dates >= "2023-01-01") &
    (target_start_dates <= "2024-07-01")
)

# 9. Display sequence information
print("\n========== SEQUENCE CREATION ==========")

print("Total input sequences:", X.shape)
print("Total target sequences:", y.shape)

print("\nInput shape:")
print("(samples, 12 months, input features)")

print("\nTarget shape:")
print("(samples, 6 months, 5 weather variables)")

print("\n========== CHRONOLOGICAL SPLIT ==========")

print("Training samples:", train_mask.sum())
print("Validation samples:", val_mask.sum())
print("Testing samples:", test_mask.sum())

print("\n========== SPLIT DATE RANGES ==========")

for name, mask in [
    ("Training", train_mask),
    ("Validation", val_mask),
    ("Testing", test_mask)
]:
    print(
        name,
        ":",
        target_start_dates[mask].min(),
        "to",
        target_start_dates[mask].max()
    )

# 10. Save sequences
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    output_dir / "weather_sequences.npz",
    X=X,
    y=y,
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask,
    district_labels=np.array(district_labels),
    target_start_dates=target_start_dates.to_numpy(),
    input_features=np.array(input_features),
    weather_features=np.array(weather_features)
)

print("\nSaved: data/processed/weather_sequences.npz")
print("\n========== SEQUENCE CREATION COMPLETE ==========")