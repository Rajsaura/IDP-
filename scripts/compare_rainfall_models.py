import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. LOAD PREDICTION FILES
# --------------------------------------------------

fixed_path = Path(
    "data/processed/fixed_origin_evaluation.csv"
)

climatology_path = Path(
    "data/processed/rainfall_climatology_predictions.csv"
)

fixed = pd.read_csv(fixed_path)
climatology = pd.read_csv(climatology_path)

# --------------------------------------------------
# 2. EXTRACT RAINFALL RESULTS FROM BILSTM EVALUATION
# --------------------------------------------------

rainfall = fixed[
    fixed["weather_variable"].str.strip().str.lower()
    == "rainfall"
].copy()

rainfall["forecast_origin"] = (
    rainfall["forecast_origin"].astype(str)
)

rainfall["district"] = (
    rainfall["district"].astype(str).str.strip().str.lower()
)

rainfall["target_month"] = pd.to_datetime(
    rainfall["target_month"],
    format="%Y-%m"
)

rainfall["year"] = rainfall["target_month"].dt.year
rainfall["month"] = rainfall["target_month"].dt.month

rainfall = rainfall[
    [
        "forecast_origin",
        "district",
        "year",
        "month",
        "actual",
        "bilstm_prediction",
        "baseline_prediction"
    ]
].copy()

# --------------------------------------------------
# 3. PREPARE CLIMATOLOGY RESULTS
# --------------------------------------------------

climatology["forecast_origin"] = (
    climatology["forecast_origin"].astype(str)
)

climatology["district"] = (
    climatology["district"].astype(str).str.strip().str.lower()
)

climatology = climatology[
    [
        "forecast_origin",
        "district",
        "year",
        "month",
        "actual_rainfall",
        "climatology_mean",
        "climatology_median"
    ]
].copy()

# --------------------------------------------------
# 4. MERGE ALL FOUR METHODS
# --------------------------------------------------

comparison = rainfall.merge(
    climatology,
    on=[
        "forecast_origin",
        "district",
        "year",
        "month"
    ],
    how="inner",
    validate="one_to_one"
)

# Check actual rainfall consistency
actual_difference = (
    comparison["actual"] -
    comparison["actual_rainfall"]
).abs()

if (actual_difference > 0.001).any():
    raise ValueError(
        "Actual rainfall values do not match between files."
    )

comparison["actual_rainfall"] = comparison["actual"]

# --------------------------------------------------
# 5. CALCULATE ERRORS FOR EACH MODEL
# --------------------------------------------------

predictions = {
    "BiLSTM": "bilstm_prediction",
    "Seasonal Naive": "baseline_prediction",
    "Climatology Mean": "climatology_mean",
    "Climatology Median": "climatology_median"
}

for model, column in predictions.items():

    comparison[f"{model}_absolute_error"] = (
        comparison["actual_rainfall"] -
        comparison[column]
    ).abs()

    comparison[f"{model}_squared_error"] = (
        comparison["actual_rainfall"] -
        comparison[column]
    ) ** 2

# --------------------------------------------------
# 6. SAVE DETAILED COMPARISON
# --------------------------------------------------

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

comparison_path = (
    output_dir / "rainfall_model_comparison.csv"
)

comparison.to_csv(comparison_path, index=False)

# --------------------------------------------------
# 7. OVERALL METRICS BY FORECAST ORIGIN
# --------------------------------------------------

print("\n========== OVERALL MODEL COMPARISON ==========")

for origin, group in comparison.groupby("forecast_origin"):

    print(f"\nForecast origin: {origin}")

    for model in predictions:

        mae = group[
            f"{model}_absolute_error"
        ].mean()

        rmse = np.sqrt(
            group[f"{model}_squared_error"].mean()
        )

        print(
            f"{model:20s} | "
            f"MAE: {mae:8.3f} | "
            f"RMSE: {rmse:8.3f}"
        )

# --------------------------------------------------
# 8. HORIZON-WISE COMPARISON
# --------------------------------------------------

print("\n========== HORIZON-WISE COMPARISON ==========")

horizon_rows = []

for (origin, horizon), group in comparison.groupby(
    ["forecast_origin", "month"],
    sort=True
):

    row = {
        "forecast_origin": origin,
        "forecast_month": horizon
    }

    for model in predictions:

        row[f"{model}_MAE"] = group[
            f"{model}_absolute_error"
        ].mean()

        row[f"{model}_RMSE"] = np.sqrt(
            group[f"{model}_squared_error"].mean()
        )

    horizon_rows.append(row)

horizon_results = pd.DataFrame(horizon_rows)

print(horizon_results.to_string(index=False))

horizon_results.to_csv(
    output_dir / "rainfall_model_horizon_comparison.csv",
    index=False
)

# --------------------------------------------------
# 9. DISTRICT-WISE COMPARISON
# --------------------------------------------------

print("\n========== DISTRICT-WISE MODEL COMPARISON ==========")

district_rows = []

for district, group in comparison.groupby("district"):

    row = {"district": district}

    for model in predictions:

        row[f"{model}_MAE"] = group[
            f"{model}_absolute_error"
        ].mean()

        row[f"{model}_RMSE"] = np.sqrt(
            group[f"{model}_squared_error"].mean()
        )

    district_rows.append(row)

district_results = pd.DataFrame(district_rows)

print(district_results.to_string(index=False))

district_results.to_csv(
    output_dir / "rainfall_model_district_comparison.csv",
    index=False
)

# --------------------------------------------------
# 10. COUNT HOW OFTEN EACH MODEL HAS THE LOWEST ERROR
# --------------------------------------------------

error_columns = {
    model: f"{model}_absolute_error"
    for model in predictions
}

error_table = comparison[
    list(error_columns.values())
].copy()

error_table.columns = list(error_columns.keys())

comparison["best_model"] = error_table.idxmin(axis=1)

print("\n========== BEST MODEL WIN COUNTS ==========")

print(
    comparison["best_model"]
    .value_counts()
    .to_string()
)

# Save best model results
comparison[
    [
        "forecast_origin",
        "district",
        "year",
        "month",
        "actual_rainfall",
        "best_model"
    ]
].to_csv(
    output_dir / "rainfall_best_model_by_case.csv",
    index=False
)

# --------------------------------------------------
# 11. VALIDATION
# --------------------------------------------------

print("\n========== VALIDATION ==========")

print("Matched prediction records:", len(comparison))
print("Expected records:", 456)
print("Unique districts:", comparison["district"].nunique())
print(
    "Forecast origins:",
    comparison["forecast_origin"].nunique()
)
print("Missing values:", comparison.isnull().sum().sum())

print("\nSaved files:")
print(comparison_path)
print(output_dir / "rainfall_model_horizon_comparison.csv")
print(output_dir / "rainfall_model_district_comparison.csv")
print(output_dir / "rainfall_best_model_by_case.csv")