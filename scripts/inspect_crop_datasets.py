import pandas as pd

files = {
    "Crop Recommendation": "data/processed/crop_recommendation_cleaned.csv",
    "Crop Yield": "data/processed/crop_yield_cleaned.csv",
    "Mapped Crop Yield": "data/processed/crop_yield_mapped.csv",
    "Monthly Weather": "data/processed/tamil_nadu_monthly_weather_cleaned.csv"
}

for name, path in files.items():
    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFirst 3 records:")
    print(df.head(3).to_string(index=False))

    print("\nData types:")
    print(df.dtypes)