import pandas as pd

yield_data = pd.read_csv(
    "data/processed/crop_yield_cleaned.csv"
)

weather = pd.read_csv(
    "data/processed/tamil_nadu_monthly_weather_cleaned.csv"
)

yield_districts = sorted(
    yield_data["District_Name_clean"].dropna().unique()
)

weather_districts = sorted(
    weather["district_clean"].dropna().unique()
)

print("========== YIELD DISTRICT NAMES ==========")
for name in yield_districts:
    if "kanni" in name or "nilgiri" in name:
        print(repr(name))

print("\n========== WEATHER DISTRICT NAMES ==========")
for name in weather_districts:
    if "kanni" in name or "nilgiri" in name:
        print(repr(name))

print("\n========== ALL WEATHER DISTRICTS ==========")
print(weather_districts)