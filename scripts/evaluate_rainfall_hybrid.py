
import numpy as np
import pandas as pd
from pathlib import Path

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

INPUT_PATH = Path(
    "data/processed/rainfall_backtesting_predictions.csv"
)

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALIDATION_ORIGINS = ["2020-01-01", "2021-01-01"]
TEST_ORIGIN = "2022-01-01"

ALPHA_VALUES = [0.20, 0.40, 0.50, 0.60, 0.80]

# ==========================================================
# 2. LOAD DATA
# ==========================================================

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "forecast_origin",
    "district",
    "target_month",
    "month_ahead",
    "actual",
    "bilstm_prediction",
    "climatology_mean_prediction",
    "climatology_median_prediction"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["forecast_origin"] = (
    pd.to_datetime(df["forecast_origin"])
    .dt.strftime("%Y-%m-%d")
)

numeric_columns = [
    "actual",
    "bilstm_prediction",
    "climatology_mean_prediction",
    "climatology_median_prediction"
]

df[numeric_columns] = df[numeric_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

if df[numeric_columns].isna().any().any():
    raise ValueError("Missing or invalid numeric prediction values found.")

if df.duplicated(
    ["forecast_origin", "district", "target_month"]
).any():
    raise ValueError("Duplicate forecast records detected.")

print("========== DATA LOADED ==========")
print("Total records:", len(df))
print("Forecast origins:", sorted(df["forecast_origin"].unique()))

# ==========================================================
# 3. VERIFY VALIDATION AND TEST DATA
# ==========================================================

validation_df = df[
    df["forecast_origin"].isin(VALIDATION_ORIGINS)
].copy()

test_df = df[
    df["forecast_origin"] == TEST_ORIGIN
].copy()

if validation_df.empty:
    raise ValueError("No validation records found.")

if test_df.empty:
    raise ValueError("No test records found.")

print("\nValidation records:", len(validation_df))
print("Test records:", len(test_df))

# ==========================================================
# 4. EVALUATION FUNCTION
# ==========================================================

def calculate_metrics(actual, predicted):

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return mae, rmse


# ==========================================================
# 5. VALIDATION: TEST FIVE HYBRID WEIGHTS
# ==========================================================

validation_results = []

for alpha in ALPHA_VALUES:

    temp = validation_df.copy()

    temp["hybrid_prediction"] = (
        alpha * temp["bilstm_prediction"]
        + (1 - alpha) * temp["climatology_mean_prediction"]
    )

    for origin, group in temp.groupby("forecast_origin"):

        mae, rmse = calculate_metrics(
            group["actual"].to_numpy(),
            group["hybrid_prediction"].to_numpy()
        )

        validation_results.append({
            "bilstm_weight": alpha,
            "climatology_weight": 1 - alpha,
            "forecast_origin": origin,
            "MAE": mae,
            "RMSE": rmse
        })


validation_metrics = pd.DataFrame(validation_results)

# Average the origin-wise metrics so each validation
# origin contributes equally to weight selection.

weight_summary = (
    validation_metrics
    .groupby(
        ["bilstm_weight", "climatology_weight"],
        as_index=False
    )
    .agg(
        average_MAE=("MAE", "mean"),
        average_RMSE=("RMSE", "mean")
    )
    .sort_values(
        ["average_MAE", "average_RMSE"]
    )
)

print("\n========== VALIDATION WEIGHT COMPARISON ==========")
print(weight_summary.to_string(index=False))

# Select using validation MAE.
best_row = weight_summary.iloc[0]

best_alpha = float(best_row["bilstm_weight"])

print("\n========== SELECTED HYBRID WEIGHT ==========")
print("BiLSTM weight:", best_alpha)
print("Climatology weight:", 1 - best_alpha)
print("Validation MAE:", best_row["average_MAE"])
print("Validation RMSE:", best_row["average_RMSE"])

# ==========================================================
# 6. TEST: EVALUATE SELECTED WEIGHT ONLY
# ==========================================================

test_df["hybrid_prediction"] = (
    best_alpha * test_df["bilstm_prediction"]
    + (1 - best_alpha) * test_df["climatology_mean_prediction"]
)

test_methods = {
    "bilstm": "bilstm_prediction",
    "climatology_mean": "climatology_mean_prediction",
    "climatology_median": "climatology_median_prediction",
    "hybrid": "hybrid_prediction"
}

test_results = []

for method, prediction_column in test_methods.items():

    mae, rmse = calculate_metrics(
        test_df["actual"].to_numpy(),
        test_df[prediction_column].to_numpy()
    )

    test_results.append({
        "method": method,
        "bilstm_weight": (
            best_alpha if method == "hybrid" else np.nan
        ),
        "climatology_weight": (
            1 - best_alpha if method == "hybrid" else np.nan
        ),
        "MAE": mae,
        "RMSE": rmse
    })

test_metrics = pd.DataFrame(test_results)

print("\n========== FINAL TEST RESULTS ==========")
print(test_metrics.to_string(index=False))

# ==========================================================
# 7. TEST: HORIZON-WISE COMPARISON
# ==========================================================

horizon_results = []

for horizon, group in test_df.groupby("month_ahead"):

    for method, prediction_column in test_methods.items():

        mae, rmse = calculate_metrics(
            group["actual"].to_numpy(),
            group[prediction_column].to_numpy()
        )

        horizon_results.append({
            "month_ahead": horizon,
            "method": method,
            "MAE": mae,
            "RMSE": rmse
        })

horizon_metrics = pd.DataFrame(horizon_results)

print("\n========== TEST HORIZON-WISE RESULTS ==========")

print(
    horizon_metrics.pivot(
        index="month_ahead",
        columns="method",
        values="MAE"
    ).round(4)
)

# ==========================================================
# 8. IMPROVEMENT OVER BASELINES
# ==========================================================

hybrid_result = test_metrics[
    test_metrics["method"] == "hybrid"
].iloc[0]

print("\n========== HYBRID IMPROVEMENT ==========")

for baseline in ["bilstm", "climatology_mean"]:

    baseline_result = test_metrics[
        test_metrics["method"] == baseline
    ].iloc[0]

    mae_improvement = (
        baseline_result["MAE"] - hybrid_result["MAE"]
    )

    rmse_improvement = (
        baseline_result["RMSE"] - hybrid_result["RMSE"]
    )

    print(f"\nCompared with {baseline}:")
    print(f"MAE improvement: {mae_improvement:.4f}")
    print(f"RMSE improvement: {rmse_improvement:.4f}")

# ==========================================================
# 9. SAVE RESULTS
# ==========================================================

validation_metrics.to_csv(
    OUTPUT_DIR / "rainfall_hybrid_validation_metrics.csv",
    index=False
)

weight_summary.to_csv(
    OUTPUT_DIR / "rainfall_hybrid_weight_comparison.csv",
    index=False
)

test_metrics.to_csv(
    OUTPUT_DIR / "rainfall_hybrid_test_metrics.csv",
    index=False
)

horizon_metrics.to_csv(
    OUTPUT_DIR / "rainfall_hybrid_test_horizon_metrics.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "rainfall_hybrid_test_predictions.csv",
    index=False
)

print("\n========== HYBRID EVALUATION COMPLETE ==========")

print("Files saved:")
print("1. rainfall_hybrid_validation_metrics.csv")
print("2. rainfall_hybrid_weight_comparison.csv")
print("3. rainfall_hybrid_test_metrics.csv")
print("4. rainfall_hybrid_test_horizon_metrics.csv")
print("5. rainfall_hybrid_test_predictions.csv")
