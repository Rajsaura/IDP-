import pandas as pd

df = pd.read_csv("data/raw/tamil_nadu_daily_weather.csv")

df["date"] = pd.to_datetime(df["date"])
df["district"] = df["district"].str.strip().str.lower()

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# Aggregate daily rainfall into monthly totals
monthly = (
    df[df["month"] == 5]
    .groupby(["district", "year"])["rainfall"]
    .sum()
    .reset_index(name="rainfall")
)

# Actual model training period
training = monthly[
    (monthly["year"] >= 2011) &
    (monthly["year"] <= 2019)
]

# May 2024
test_2024 = monthly[monthly["year"] == 2024]

# Training-period statistics
training_stats = (
    training.groupby("district")["rainfall"]
    .agg(
        training_mean="mean",
        training_max="max",
        training_median="median"
    )
    .reset_index()
)

comparison = test_2024.merge(
    training_stats,
    on="district"
)

comparison["above_training_max"] = (
    comparison["rainfall"] > comparison["training_max"]
)

comparison["ratio_to_training_max"] = (
    comparison["rainfall"] / comparison["training_max"]
)

comparison = comparison.sort_values(
    "ratio_to_training_max",
    ascending=False
)

print("\n========== MAY 2024 VS TRAINING PERIOD ==========")

print(comparison.to_string(index=False))

print("\n========== SUMMARY ==========")

print(
    "Districts exceeding training maximum:",
    comparison["above_training_max"].sum()
)

print("Total districts:", len(comparison))