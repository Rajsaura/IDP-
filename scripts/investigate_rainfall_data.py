import pandas as pd

# Load original daily weather data
df = pd.read_csv(
    "data/raw/tamil_nadu_daily_weather.csv"
)
df = pd.read_csv("data/raw/tamil_nadu_daily_weather.csv")

print("\n========== RAW DATA CHECK ==========")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

df["date"] = pd.to_datetime(df["date"], errors="coerce")

print("Date range:", df["date"].min(), "to", df["date"].max())
print("Rows from May 2024:", len(
    df[(df["date"].dt.year == 2024) & (df["date"].dt.month == 5)]
))

print("\n========== DISTRICT NAMES ==========")
print(sorted(df["district"].dropna().unique().tolist()))

print("\n========== CHECK OUR TEN DISTRICTS ==========")
districts = [
    "mayiladuthurai", "tiruvarur", "nagapattinam", "thanjavur",
    "sivaganga", "kallakurichi", "tiruchirappalli", "ariyalur",
    "perambalur", "virudhunagar"
]

available = set(df["district"].dropna().str.strip().str.lower())

for district in districts:
    print(district, "->", district in available)

df["date"] = pd.to_datetime(df["date"])

# Extract year and month
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# Districts with the largest May 2024 prediction errors
districts = [
    "mayiladuthurai",
    "tiruvarur",
    "nagapattinam",
    "thanjavur",
    "sivaganga",
    "kallakurichi",
    "tiruchirappalli",
    "ariyalur",
    "perambalur",
    "virudhunagar"
]

# Filter May rainfall observations
may_data = df[
    (df["month"] == 5) &
    (df["district"].str.strip().str.lower().isin(districts))
].copy()

# Calculate monthly rainfall statistics
monthly = (
    may_data.groupby(["district", "year"])["rainfall"]
    .agg(
        total_rainfall="sum",
        maximum_daily_rainfall="max",
        rainy_days=lambda x: (x > 0).sum()
    )
    .reset_index()
)

print("\n========== MAY 2024 RAINFALL ==========")

actual_2024 = monthly[
    monthly["year"] == 2024
]

print(
    actual_2024.sort_values(
        "total_rainfall",
        ascending=False
    ).to_string(index=False)
)

print("\n========== HISTORICAL MAY COMPARISON ==========")

historical = monthly[
    (monthly["year"] >= 2010) &
    (monthly["year"] <= 2023)
]

historical_stats = (
    historical.groupby("district")["total_rainfall"]
    .agg(
        historical_mean="mean",
        historical_median="median",
        historical_max="max"
    )
    .reset_index()
)

comparison = actual_2024.merge(
    historical_stats,
    on="district",
    how="left"
)

comparison["rainfall_vs_historical_mean"] = (
    comparison["total_rainfall"] -
    comparison["historical_mean"]
)

print(
    comparison.sort_values(
        "rainfall_vs_historical_mean",
        ascending=False
    ).to_string(index=False)
)

print("\n========== DAILY RAINFALL INSPECTION ==========")

for district in ["Mayiladuthurai", "Tiruvarur", "Nagapattinam"]:

    daily = df[
        (df["district"].str.strip().str.lower() == district.lower()) &
        (df["date"].dt.year == 2024) &
        (df["date"].dt.month == 5)
    ][["date", "rainfall"]].copy()

    print(f"\n--- {district} ---")
    print("Number of days:", len(daily))
    print("Total rainfall:", daily["rainfall"].sum())
    print("Maximum daily rainfall:", daily["rainfall"].max())

    print("\nDays with rainfall above 20 mm:")
    print(
        daily[daily["rainfall"] > 20]
        .sort_values("rainfall", ascending=False)
        .to_string(index=False)
    )

    print("\n========== HISTORICAL MAY RAINFALL BY YEAR ==========")

coastal_districts = [
    "Mayiladuthurai",
    "Tiruvarur",
    "Nagapattinam"
]

for district in coastal_districts:

    yearly = monthly[
        monthly["district"].str.lower() == district.lower()
    ][["year", "total_rainfall"]].sort_values("year")

    print(f"\n--- {district} ---")
    print(yearly.to_string(index=False))

    historical = yearly[yearly["year"] < 2024]["total_rainfall"]

    actual_2024 = yearly.loc[
        yearly["year"] == 2024, "total_rainfall"
    ]

    if not actual_2024.empty:
        print("Historical maximum:", historical.max())
        print("Historical average:", historical.mean())
        print("May 2024 rainfall:", actual_2024.iloc[0])