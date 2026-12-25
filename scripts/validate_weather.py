import pandas as pd

FILE = "data/raw/tamil_nadu_daily_weather.csv"

df = pd.read_csv(FILE)

print("========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate district-date pairs:",
      df.duplicated(subset=["district", "date"]).sum())

print("\n========== DISTRICT SUMMARY ==========")
print(df.groupby("district").size().describe())

print("\n========== WEATHER VALUE RANGES ==========")
print(df[[
    "avg_temperature",
    "max_temperature",
    "min_temperature",
    "rainfall",
    "humidity"
]].describe())

print("\n========== DATE RANGE ==========")
print("Start:", df["date"].min())
print("End:", df["date"].max())

print("\n========== VALIDATION COMPLETED ==========")