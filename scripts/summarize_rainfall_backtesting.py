import pandas as pd

# Load horizon-wise results
df = pd.read_csv(
    "data/processed/rainfall_backtesting_horizon_metrics.csv"
)

# Compare methods across all three forecast origins.
summary = (
    df.groupby("method")
    .agg(
        average_MAE=("MAE", "mean"),
        pooled_RMSE=("RMSE", lambda x: (
            (x ** 2).mean() ** 0.5
        ))
    )
    .sort_values("average_MAE")
)

print("\n========== OVERALL VALIDATION ==========")
print(summary.round(4))

# Compare methods separately for each forecast month.
print("\n========== HORIZON-WISE MAE ==========")

mae_table = df.pivot_table(
    index="month_ahead",
    columns="method",
    values="MAE",
    aggfunc="mean"
)

print(mae_table.round(4))

# Identify the best method for each forecast month.
print("\n========== BEST METHOD BY HORIZON ==========")

print(mae_table.idxmin(axis=1))

# Save the comparison.
mae_table.to_csv(
    "data/processed/rainfall_horizon_method_comparison.csv"
)

print("\nComparison saved successfully.")