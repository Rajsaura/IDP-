
import pandas as pd

recommendation = pd.read_csv("Crop recommendation dataset.csv")
yield_data = pd.read_csv("crop_yield.csv")
weather = pd.read_csv(
    "data/processed/tamil_nadu_monthly_weather.csv"
)

# 1. Crop recommendation dataset
print("\n========== RECOMMENDATION DATA ==========")

for col in ["CROPS", "TYPE_OF_CROP", "SOIL", "SEASON",
            "SOWN", "HARVESTED", "WATER_SOURCE"]:
    print(f"\nUnique {col}:")
    print(sorted(recommendation[col].dropna().unique()))

# 2. Crop yield dataset
print("\n========== CROP YIELD DATA ==========")

print("\nYear range:")
print(yield_data["Crop_Year"].min(),
      "-", yield_data["Crop_Year"].max())

print("\nUnique districts:", yield_data["District_Name"].nunique())
print(sorted(yield_data["District_Name"].unique()))

print("\nUnique seasons:")
print(sorted(yield_data["Season"].dropna().unique()))

print("\nNumber of unique crops:", yield_data["Crop"].nunique())
print(sorted(yield_data["Crop"].dropna().unique()))

print("\nMissing production rows:")
print(yield_data[yield_data["Production"].isnull()].head(10))

print("\nMissing production by year:")
print(
    yield_data[yield_data["Production"].isnull()]
    .groupby("Crop_Year").size()
)

# 3. Weather dataset
print("\n========== WEATHER DATA ==========")

print("District count:", weather["district"].nunique())
print("Year range:", weather["year"].min(),
      "-", weather["year"].max())

print("\nDuplicate district-year-month records:",
      weather.duplicated(
          subset=["district", "year", "month"]
      ).sum())

# 4. Compare crop names
recommendation_crops = set(
    recommendation["CROPS"].dropna().str.strip().str.lower()
)

yield_crops = set(
    yield_data["Crop"].dropna().str.strip().str.lower()
)

print("\n========== CROP NAME COMPARISON ==========")
print("Common crop names:", len(recommendation_crops & yield_crops))

print("\nCommon crops:")
print(sorted(recommendation_crops & yield_crops))

print("\nOnly in recommendation dataset:")
print(sorted(recommendation_crops - yield_crops))

print("\nOnly in yield dataset:")
print(sorted(yield_crops - recommendation_crops))
