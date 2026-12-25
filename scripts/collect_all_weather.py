
import os
import time
import requests
import pandas as pd

# Create output folder
os.makedirs("data/raw", exist_ok=True)

# Load district coordinates
districts = pd.read_csv("data/district_coordinates.csv")

# Check district count
print("Total districts:", len(districts))

# Open-Meteo API
url = "https://archive-api.open-meteo.com/v1/archive"

# Historical date range
start_date = "2010-01-01"
end_date = "2024-12-31"

# Weather variables
daily_variables = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "relative_humidity_2m_mean"
]

# Output files
output_file = "data/raw/tamil_nadu_daily_weather.csv"
error_file = "data/raw/weather_collection_errors.csv"

all_weather = []
failed_districts = []

# Collect data district by district
for index, district in districts.iterrows():

    name = district["district"]
    latitude = district["latitude"]
    longitude = district["longitude"]

    print(f"\n[{index + 1}/{len(districts)}] Collecting: {name}")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": daily_variables,
        "timezone": "Asia/Kolkata"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=120
        )

        response.raise_for_status()
        data = response.json()

        daily_data = data["daily"]

        weather_df = pd.DataFrame({
            "date": daily_data["time"],
            "district": name,
            "avg_temperature": daily_data["temperature_2m_mean"],
            "max_temperature": daily_data["temperature_2m_max"],
            "min_temperature": daily_data["temperature_2m_min"],
            "rainfall": daily_data["precipitation_sum"],
            "humidity": daily_data["relative_humidity_2m_mean"]
        })

        all_weather.append(weather_df)

        # Save progress after every district
        combined_df = pd.concat(
            all_weather,
            ignore_index=True
        )

        combined_df.to_csv(output_file, index=False)

        print("Successfully collected:", len(weather_df), "records")

    except Exception as e:
        print("Failed:", name, "-", str(e))

        failed_districts.append({
            "district": name,
            "error": str(e)
        })

    # Small pause between API requests
    time.sleep(1)

# Save failed district details
if failed_districts:
    pd.DataFrame(failed_districts).to_csv(
        error_file,
        index=False
    )

# Final summary
print("\n========== COLLECTION SUMMARY ==========")

if all_weather:
    final_df = pd.concat(all_weather, ignore_index=True)

    print("Successful districts:", final_df["district"].nunique())
    print("Total weather records:", len(final_df))
    print("Missing values:")
    print(final_df.isnull().sum())

    print("\nDataset saved at:", output_file)

else:
    print("No weather data was collected.")

print("Failed districts:", len(failed_districts))

if failed_districts:
    print("Check:", error_file)
