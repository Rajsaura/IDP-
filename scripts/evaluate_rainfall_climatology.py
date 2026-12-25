import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. LOAD DAILY WEATHER DATA
# --------------------------------------------------

input_path = Path("data/raw/tamil_nadu_daily_weather.csv")

df = pd.read_csv(input_path)

df["date"] = pd.to_datetime(df["date"])
df["district"] = (
    df["district"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

print("Original dataset shape:", df.shape)


# --------------------------------------------------
# 2. AGGREGATE DAILY RAINFALL INTO MONTHLY TOTALS
# --------------------------------------------------

monthly = (
    df.groupby(["district", "year", "month"])["rainfall"]
    .sum()
    .reset_index()
)

print("Monthly dataset shape:", monthly.shape)


# --------------------------------------------------
# 3. CALCULATE DISTRICT-MONTH CLIMATOLOGY
#    Training period: 2011-2019
# --------------------------------------------------

training = monthly[
    (monthly["year"] >= 2011) &
    (monthly["year"] <= 2019)
].copy()

climatology = (
    training
    .groupby(["district", "month"])["rainfall"]
    .agg(
        climatology_mean="mean",
        climatology_median="median"
    )
    .reset_index()
)

print("\nClimatology records:", len(climatology))
print("Districts:", climatology["district"].nunique())


# --------------------------------------------------
# 4. PREPARE ACTUAL RAINFALL FOR EVALUATION
# --------------------------------------------------

evaluation_monthly = monthly[
    monthly["year"].isin([2023, 2024]) &
    monthly["month"].between(1, 6)
].copy()


# --------------------------------------------------
# 5. CREATE FORECASTS FOR BOTH FIXED ORIGINS
# --------------------------------------------------

origins = [2023, 2024]

results = []

for origin_year in origins:

    actual_data = evaluation_monthly[
        evaluation_monthly["year"] == origin_year
    ].copy()

    merged = actual_data.merge(
        climatology,
        on=["district", "month"],
        how="left"
    )

    if merged["climatology_mean"].isna().any():
        missing = merged[
            merged["climatology_mean"].isna()
        ][["district", "month"]]

        raise ValueError(
            f"Missing climatology values:\n{missing}"
        )

    merged["forecast_origin"] = f"{origin_year}-01-01"

    merged["mean_absolute_error"] = (
        merged["rainfall"] -
        merged["climatology_mean"]
    ).abs()

    merged["median_absolute_error"] = (
        merged["rainfall"] -
        merged["climatology_median"]
    ).abs()

    merged["mean_squared_error"] = (
        merged["rainfall"] -
        merged["climatology_mean"]
    ) ** 2

    merged["median_squared_error"] = (
        merged["rainfall"] -
        merged["climatology_median"]
    ) ** 2

    results.append(merged)


# --------------------------------------------------
# 6. COMBINE RESULTS
# --------------------------------------------------

results_df = pd.concat(
    results,
    ignore_index=True
)

results_df = results_df.rename(
    columns={"rainfall": "actual_rainfall"}
)

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

results_path = (
    output_dir / "rainfall_climatology_predictions.csv"
)

results_df.to_csv(results_path, index=False)


# --------------------------------------------------
# 7. OVERALL METRICS BY FORECAST ORIGIN
# --------------------------------------------------

print("\n========== OVERALL CLIMATOLOGY RESULTS ==========")

for origin, group in results_df.groupby("forecast_origin"):

    mean_mae = group["mean_absolute_error"].mean()
    mean_rmse = np.sqrt(group["mean_squared_error"].mean())

    median_mae = group["median_absolute_error"].mean()
    median_rmse = np.sqrt(group["median_squared_error"].mean())

    print(f"\nForecast origin: {origin}")

    print(
        f"Climatology Mean   | "
        f"MAE: {mean_mae:.3f} | "
        f"RMSE: {mean_rmse:.3f}"
    )

    print(
        f"Climatology Median | "
        f"MAE: {median_mae:.3f} | "
        f"RMSE: {median_rmse:.3f}"
    )


# --------------------------------------------------
# 8. HORIZON-WISE RESULTS
# --------------------------------------------------

print("\n========== HORIZON-WISE RESULTS ==========")

results_df["forecast_month"] = (
    pd.to_datetime(results_df["year"].astype(str) + "-" +
                   results_df["month"].astype(str) + "-01")
    .dt.month
)

horizon_results = (
    results_df
    .groupby(["forecast_origin", "forecast_month"])
    .agg(
        mean_mae=("mean_absolute_error", "mean"),
        mean_rmse=("mean_squared_error",
                   lambda x: np.sqrt(x.mean())),
        median_mae=("median_absolute_error", "mean"),
        median_rmse=("median_squared_error",
                     lambda x: np.sqrt(x.mean()))
    )
    .reset_index()
)

print(horizon_results.to_string(index=False))

horizon_path = (
    output_dir / "rainfall_climatology_horizon_metrics.csv"
)

horizon_results.to_csv(horizon_path, index=False)


# --------------------------------------------------
# 9. VALIDATION SUMMARY
# --------------------------------------------------

print("\n========== VALIDATION ==========")

print("Total prediction records:", len(results_df))
print("Expected prediction records:", 456)
print("Districts:", results_df["district"].nunique())
print("Missing values:", results_df.isnull().sum().sum())

print("\nSaved prediction details to:", results_path)
print("Saved horizon metrics to:", horizon_path)

# --------------------------------------------------
# 10. DISTRICT-WISE RAINFALL ERROR
# --------------------------------------------------

district_results = (
    results_df
    .groupby("district")
    .agg(
        mean_mae=("mean_absolute_error", "mean"),
        median_mae=("median_absolute_error", "mean"),
        mean_rmse=("mean_squared_error",
                   lambda x: np.sqrt(x.mean()))
    )
    .reset_index()
    .sort_values("mean_mae")
)

print("\n========== DISTRICT-WISE CLIMATOLOGY RESULTS ==========")
print(district_results.to_string(index=False))

district_results.to_csv(
    output_dir / "rainfall_climatology_district_metrics.csv",
    index=False
)