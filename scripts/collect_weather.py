
import requests
import pandas as pd

# Read district list
districts = pd.read_csv("data/districts.csv")

url = "https://geocoding-api.open-meteo.com/v1/search"

coordinates = []

for district in districts["location"]:

    params = {
        "name": district,
        "count": 10,
        "language": "en",
        "format": "json"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    results = response.json().get("results", [])

    matches = [
        place for place in results
        if place.get("country_code") == "IN"
        and place.get("admin1", "").lower() == "tamil nadu"
    ]

    if matches:
        place = matches[0]

        coordinates.append({
            "district": district,
            "matched_location": place["name"],
            "latitude": place["latitude"],
            "longitude": place["longitude"]
        })

        print(f"Found: {district}")
    else:
        print(f"Not found: {district}")

# Manually add Virudhunagar if geocoding did not find it
if "Virudhunagar" not in [x["district"] for x in coordinates]:
    coordinates.append({
        "district": "Virudhunagar",
        "matched_location": "Virudhunagar (manual)",
        "latitude": 9.5851,
        "longitude": 77.9579
    })
# Save results
coordinates_df = pd.DataFrame(coordinates)

coordinates_df.to_csv(
    "data/district_coordinates.csv",
    index=False
)

print("\nCoordinate collection completed!")
print("Total districts found:", len(coordinates_df))
