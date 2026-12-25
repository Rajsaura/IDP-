
import pandas as pd

errors = pd.read_csv(
    "data/raw/weather_collection_errors.csv"
)

print("\nFAILED DISTRICTS AND ERRORS:\n")

print(errors.to_string(index=False))

print("\n\nERROR SUMMARY:\n")

print(errors["error"].value_counts())