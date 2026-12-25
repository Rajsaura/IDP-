import pandas as pd

# Load cleaned monthly weather data
file_path = "data/processed/tamil_nadu_monthly_weather_cleaned.csv"
df = pd.read_csv(file_path)

# Convert year and month into a proper date
df["date"] = pd.to_datetime(
    df[["year", "month"]].assign(day=1)
)

# Sort by district and date
df = df.sort_values(
    ["district", "date"]
).reset_index(drop=True)

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\n========== DISTRICT CHECK ==========")
print("Number of districts:", df["district"].nunique())

print("\n========== DATE RANGE ==========")
print("Start:", df["date"].min())
print("End:", df["date"].max())

print("\n========== RECORDS PER DISTRICT ==========")
print(df.groupby("district").size().describe())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== SAMPLE DATA ==========")
print(df.head(10).to_string(index=False))

print("\n========== CHECK COMPLETE ==========")