import pandas as pd

files = {
    "Crop Recommendation": "Crop recommendation dataset.csv",
    "Crop Yield": "crop_yield.csv"
}

for name, path in files.items():
    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    df = pd.read_csv(path)

    print("\nShape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nData types:")
    print(df.dtypes)