import os
import pandas as pd

os.makedirs("data/processed", exist_ok=True)

# Load datasets
recommendation = pd.read_csv("Crop recommendation dataset.csv")
yield_data = pd.read_csv("crop_yield.csv")
weather = pd.read_csv(
    "data/processed/tamil_nadu_monthly_weather.csv"
)

# Standardize text without changing original columns
def normalize_text(series):
    return (
        series.astype("string")
        .str.replace("\u00a0", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.lower()
    )

# Recommendation dataset
for col in [
    "CROPS", "TYPE_OF_CROP", "SOIL", "SEASON",
    "SOWN", "HARVESTED", "WATER_SOURCE"
]:
    recommendation[col + "_clean"] = normalize_text(
        recommendation[col]
    )

# Yield dataset
for col in ["State_Name", "District_Name", "Season", "Crop"]:
    yield_data[col + "_clean"] = normalize_text(
        yield_data[col]
    )

# Weather dataset
weather["district_clean"] = normalize_text(weather["district"])

# Save cleaned datasets
recommendation.to_csv(
    "data/processed/crop_recommendation_cleaned.csv",
    index=False
)

yield_data.to_csv(
    "data/processed/crop_yield_cleaned.csv",
    index=False
)

weather.to_csv(
    "data/processed/tamil_nadu_monthly_weather_cleaned.csv",
    index=False
)

# Compare district names
weather_districts = set(weather["district_clean"].unique())
yield_districts = set(yield_data["District_Name_clean"].unique())

# Compare crop names
recommendation_crops = set(recommendation["CROPS_clean"].unique())
yield_crops = set(yield_data["Crop_clean"].unique())

print("========== CLEANING SUMMARY ==========")

print("\nRecommendation dataset:", recommendation.shape)
print("Yield dataset:", yield_data.shape)
print("Weather dataset:", weather.shape)

print("\n========== DISTRICT COMPARISON ==========")
print("Common districts:",
      len(weather_districts & yield_districts))
print("Yield-only districts:")
print(sorted(yield_districts - weather_districts))

print("\n========== CROP COMPARISON ==========")
print("Common crop names:",
      len(recommendation_crops & yield_crops))

print("\n========== MISSING PRODUCTION ==========")
print("Missing:", yield_data["Production"].isnull().sum())
print("Available:", yield_data["Production"].notnull().sum())

print("\n========== SAVED FILES ==========")
print("crop_recommendation_cleaned.csv")
print("crop_yield_cleaned.csv")
print("tamil_nadu_monthly_weather_cleaned.csv")
