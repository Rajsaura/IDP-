
import pandas as pd

# Load cleaned datasets
recommendation = pd.read_csv(
    "data/processed/crop_recommendation_cleaned.csv"
)

yield_data = pd.read_csv(
    "data/processed/crop_yield_cleaned.csv"
)

weather = pd.read_csv(
    "data/processed/tamil_nadu_monthly_weather_cleaned.csv"
)

# District mapping
district_mapping = {
    "kanniyakumari": "nagercoil",
    "the nilgiris": "udhagamandalam",
    "thiruvallur": "tiruvallur",
    "thiruvarur": "tiruvarur",
    "tuticorin": "thoothukudi"
}

yield_data["district_standard"] = (
    yield_data["District_Name_clean"]
    .replace(district_mapping)
)

# Crop mapping
crop_mapping = {
    "bhindi": "bhendi",
    "bajra": "pearl millet",
    "urad": "blackgram",
    "moong(green gram)": "greengram",
    "tapioca": "tapoica",
    "beet root": "beetroot",
    "horse-gram": "horsegram",
    "dry chillies": "chillies",
    "redish": "radish",
    "pump kin": "pumpkin",
    "ribed guard": "ribbed gourd",
    "snak guard": "snake gourd",
    "water melon": "watermelon"
}

yield_data["crop_standard"] = (
    yield_data["Crop_clean"]
    .replace(crop_mapping)
)

# Verify district matches
weather_districts = set(weather["district_clean"].unique())
yield_districts = set(yield_data["district_standard"].unique())

print("========== DISTRICT MAPPING ==========")
print("Common districts after mapping:",
      len(weather_districts & yield_districts))

print("\nStill unmatched districts:")
print(sorted(yield_districts - weather_districts))

# Verify crop matches
recommendation_crops = set(recommendation["CROPS_clean"].unique())
yield_crops = set(yield_data["crop_standard"].unique())

print("\n========== CROP MAPPING ==========")
print("Common crops after mapping:",
      len(recommendation_crops & yield_crops))

print("\nMatched crops:")
print(sorted(recommendation_crops & yield_crops))

print("\nStill unmatched yield crops:")
print(sorted(yield_crops - recommendation_crops))

# Save mapped yield dataset
yield_data.to_csv(
    "data/processed/crop_yield_mapped.csv",
    index=False
)

print("\nMapped dataset saved successfully.")
