import pandas as pd

df = pd.read_csv("data/raw/tamil_nadu_daily_weather.csv")

df["date"] = pd.to_datetime(df["date"])
df["district"] = df["district"].str.strip().str.lower()

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# Calculate total May rainfall for every district and year
may_data = df[df["month"] == 5]

monthly = (
    may_data.groupby(["district", "year"])["rainfall"]
    .sum()
    .reset_index(name="rainfall")
)

# Historical May rainfall: 2010-2023
historical = monthly[
    (monthly["year"] >= 2010) &
    (monthly["year"] <= 2023)
]

historical_stats = (
    historical.groupby("district")["rainfall"]
    .agg(
        historical_mean="mean",
        historical_max="max"
    )
    .reset_index()
)

# May 2024 rainfall
actual_2024 = monthly[monthly["year"] == 2024]

comparison = actual_2024.merge(
    historical_stats,
    on="district",
    how="left"
)

comparison["ratio_to_historical_max"] = (
    comparison["rainfall"] / comparison["historical_max"]
)

comparison["ratio_to_historical_mean"] = (
    comparison["rainfall"] / comparison["historical_mean"]
)

comparison = comparison.sort_values(
    "ratio_to_historical_max",
    ascending=False
)

print("\n========== MAY 2024: ALL DISTRICT COMPARISON ==========")

print(comparison.to_string(index=False))

print("\n========== SUMMARY ==========")

print(
    "Districts exceeding historical May maximum:",
    (comparison["rainfall"] > comparison["historical_max"]).sum()
)

print(
    "Total districts:",
    len(comparison)
)