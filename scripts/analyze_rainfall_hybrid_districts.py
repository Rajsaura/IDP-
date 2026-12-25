
import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# 1. LOAD TEST PREDICTIONS
# ==================================================

input_path = Path(
    "data/processed/rainfall_hybrid_test_predictions.csv"
)

output_dir = Path("data/processed")
df = pd.read_csv(input_path)

# ==================================================
# 2. DEFINE METHODS
# ==================================================

methods = {
    "BiLSTM": "bilstm_prediction",
    "Climatology": "climatology_mean_prediction",
    "Hybrid": "hybrid_prediction"
}

# ==================================================
# 3. CALCULATE DISTRICT-WISE METRICS
# ==================================================

results = []

for district, group in df.groupby("district"):

    actual = group["actual"].to_numpy()

    for method, column in methods.items():

        predicted = group[column].to_numpy()
        errors = actual - predicted

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))

        results.append({
            "district": district,
            "method": method,
            "MAE": mae,
            "RMSE": rmse,
            "records": len(group)
        })

district_metrics = pd.DataFrame(results)

# ==================================================
# 4. CREATE DISTRICT COMPARISON TABLE
# ==================================================

mae_table = district_metrics.pivot(
    index="district",
    columns="method",
    values="MAE"
)

rmse_table = district_metrics.pivot(
    index="district",
    columns="method",
    values="RMSE"
)

mae_table["best_method"] = (
    mae_table[["BiLSTM", "Climatology", "Hybrid"]]
    .idxmin(axis=1)
)

rmse_table["best_method"] = (
    rmse_table[["BiLSTM", "Climatology", "Hybrid"]]
    .idxmin(axis=1)
)

# ==================================================
# 5. COUNT BEST-PERFORMING DISTRICTS
# ==================================================

print("\n========== BEST METHOD BY DISTRICT (MAE) ==========")

print(
    mae_table["best_method"]
    .value_counts()
    .to_string()
)

print("\n========== BEST METHOD BY DISTRICT (RMSE) ==========")

print(
    rmse_table["best_method"]
    .value_counts()
    .to_string()
)

# ==================================================
# 6. CALCULATE HYBRID IMPROVEMENT
# ==================================================

mae_table["hybrid_vs_climatology"] = (
    mae_table["Climatology"] - mae_table["Hybrid"]
)

mae_table["hybrid_vs_bilstm"] = (
    mae_table["BiLSTM"] - mae_table["Hybrid"]
)

print("\n========== DISTRICTS WHERE HYBRID BEATS CLIMATOLOGY ==========")

better = mae_table[
    mae_table["hybrid_vs_climatology"] > 0
]

print("District count:", len(better))
print(better["hybrid_vs_climatology"].sort_values(
    ascending=False
).round(4).to_string())

# ==================================================
# 7. DISTRICT-WISE HORIZON ANALYSIS
# ==================================================

horizon_results = []

for (district, horizon), group in df.groupby(
    ["district", "month_ahead"]
):

    actual = group["actual"].to_numpy()

    for method, column in methods.items():

        predicted = group[column].to_numpy()
        errors = actual - predicted

        horizon_results.append({
            "district": district,
            "month_ahead": horizon,
            "method": method,
            "MAE": np.mean(np.abs(errors)),
            "RMSE": np.sqrt(np.mean(errors ** 2))
        })

horizon_df = pd.DataFrame(horizon_results)

# ==================================================
# 8. SAVE RESULTS
# ==================================================

district_metrics.to_csv(
    output_dir / "rainfall_hybrid_district_metrics.csv",
    index=False
)

mae_table.to_csv(
    output_dir / "rainfall_hybrid_district_mae_comparison.csv"
)

rmse_table.to_csv(
    output_dir / "rainfall_hybrid_district_rmse_comparison.csv"
)

horizon_df.to_csv(
    output_dir / "rainfall_hybrid_district_horizon_metrics.csv",
    index=False
)

print("\n========== ANALYSIS COMPLETE ==========")
print("Districts analyzed:", df["district"].nunique())

print("\nFiles saved:")
print("1. rainfall_hybrid_district_metrics.csv")
print("2. rainfall_hybrid_district_mae_comparison.csv")
print("3. rainfall_hybrid_district_rmse_comparison.csv")
print("4. rainfall_hybrid_district_horizon_metrics.csv")
