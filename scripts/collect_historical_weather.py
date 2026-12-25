
import requests
import pandas as pd

# Load district coordinates
districts = pd.read_csv("data/district_coordinates.csv")

# Select Coimbatore for testing
district = districts[
    districts["district"].str.strip().str.lower() == "coimbatore"
].iloc[0]

latitude = district["latitude"]
longitude = district["longitude"]

print("Collecting weather data for:", district["district"])

# Open-Meteo historical weather API
url = "https://archive-api.open-meteo.com/v1/archive"

params = {
    "latitude": latitude,
    "longitude": longitude,
    "start_date": "2010-01-01",
    "end_date": "2024-12-31",
    "daily": [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "relative_humidity_2m_mean"
    ],
    "timezone": "Asia/Kolkata"
}

response = requests.get(url, params=params, timeout=120)
response.raise_for_status()

data = response.json()

# Convert API response into a DataFrame
weather_df = pd.DataFrame({
    "date": data["daily"]["time"],
    "avg_temperature": data["daily"]["temperature_2m_mean"],
    "max_temperature": data["daily"]["temperature_2m_max"],
    "min_temperature": data["daily"]["temperature_2m_min"],
    "rainfall": data["daily"]["precipitation_sum"],
    "humidity": data["daily"]["relative_humidity_2m_mean"]
})

# Save the test dataset
weather_df.to_csv(
    "data/coimbatore_weather_test.csv",
    index=False
)

print("\nWeather collection completed!")
print("District:", district["district"])
print("Total records:", len(weather_df))
print("\nFirst five records:")
print(weather_df.head())

print("\nMissing values:")
print(weather_df.isnull().sum())
