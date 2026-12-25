
import os
import time
import requests
import pandas as pd

INPUT_FILE = "data/district_coordinates.csv"
OUTPUT_FILE = "data/raw/tamil_nadu_daily_weather.csv"
ERROR_FILE = "data/raw/weather_collection_errors.csv"

URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2010-01-01"
END_DATE = "2024-12-31"

VARIABLES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "relative_humidity_2m_mean"
]

# Load all district coordinates
districts = pd.read_csv(INPUT_FILE)

# Load already collected weather data
if os.path.exists(OUTPUT_FILE):
    existing = pd.read_csv(OUTPUT_FILE)
    completed = set(existing["district"].unique())
else:
    existing = pd.DataFrame()
    completed = set()

# Only select districts not already collected
pending = districts[
    ~districts["district"].isin(completed)
]

print("Already completed:", len(completed))
print("Districts remaining:", len(pending))

session = requests.Session()
new_data = []

for _, district in pending.iterrows():

    name = district["district"]

    params = {
        "latitude": district["latitude"],
        "longitude": district["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": VARIABLES,
        "timezone": "Asia/Kolkata"
    }

    print(f"\nCollecting {name}")

    success = False

    # Retry up to 2 times
    for attempt in range(2):

        try:
            response = session.get(
                URL,
                params=params,
                timeout=120
            )

            if response.status_code == 429:
                wait = 60 * (attempt + 1)
                print(f"Rate limited. Waiting {wait} seconds.")
                time.sleep(wait)
                continue

            response.raise_for_status()

            daily = response.json()["daily"]

            df = pd.DataFrame({
                "date": daily["time"],
                "district": name,
                "avg_temperature": daily["temperature_2m_mean"],
                "max_temperature": daily["temperature_2m_max"],
                "min_temperature": daily["temperature_2m_min"],
                "rainfall": daily["precipitation_sum"],
                "humidity": daily["relative_humidity_2m_mean"]
            })

            new_data.append(df)

            # Save after every successful district
            if not existing.empty:
                existing = pd.concat(
                    [existing, df],
                    ignore_index=True
                )
            else:
                existing = df.copy()

            existing.to_csv(OUTPUT_FILE, index=False)

            print("Success:", len(df), "records")
            success = True
            break

        except requests.RequestException as e:
            print("Request error:", e)

            if attempt < 2:
                time.sleep(30 * (attempt + 1))

    if not success:
        print("Could not collect:", name)

    # Allow the API time between requests
    time.sleep(15)

# Final summary
print("\n========== RETRY SUMMARY ==========")

print("Total districts collected:", existing["district"].nunique())
print("Total records:", len(existing))
print("Dataset:", OUTPUT_FILE)

# Save any districts still missing
missing = districts[
    ~districts["district"].isin(existing["district"].unique())
]

if not missing.empty:
    missing.to_csv(ERROR_FILE, index=False)
    print("Still missing:", len(missing))
else:
    if os.path.exists(ERROR_FILE):
        os.remove(ERROR_FILE)
    print("All districts collected successfully!")
