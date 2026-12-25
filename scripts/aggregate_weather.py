
import pandas as pd

INPUT_FILE = "data/raw/tamil_nadu_daily_weather.csv"
OUTPUT_FILE = "data/processed/tamil_nadu_monthly_weather.csv"

# Load daily weather data
df = pd.read_csv(INPUT_FILE)

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Extract year and month
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# Aggregate daily weather into monthly values
monthly = (
    df.groupby(["district", "year", "month"])
    .agg({
        "avg_temperature": "mean",
        "max_temperature": "mean",
        "min_temperature": "mean",
        "rainfall": "sum",
        "humidity": "mean"
    })
    .reset_index()
)

# Round numerical values
weather_columns = [
    "avg_temperature",
    "max_temperature",
    "min_temperature",
    "rainfall",
    "humidity"
]

monthly[weather_columns] = monthly[weather_columns].round(2)

# Save dataset
import os
os.makedirs("data/processed", exist_ok=True)

monthly.to_csv(OUTPUT_FILE, index=False)

print("========== MONTHLY WEATHER SUMMARY ==========")
print("Shape:", monthly.shape)
print("Districts:", monthly["district"].nunique())
print("Years:", monthly["year"].min(), "-", monthly["year"].max())

print("\nMissing values:")
print(monthly.isnull().sum())

print("\nSample records:")
print(monthly.head(10))

print("\nSaved at:", OUTPUT_FILE)