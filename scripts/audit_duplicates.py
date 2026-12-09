from pathlib import Path

import polars as pl

BASE = Path("data/analytics/normalized")
DATASETS = ["trip_updates", "vehicle_positions"]

results = []

for dataset in DATASETS:
    root = BASE / dataset

    for path in sorted(root.glob("date=*/data.parquet")):
        df = pl.read_parquet(path)
        compare_cols = [c for c in df.columns if c != "file_name"]

        unique_count = df.select(compare_cols).unique().height
        duplicate_rows = df.height - unique_count

        results.append({
            "dataset": dataset,
            "date": path.parent.name.removeprefix("date="),
            "rows": df.height,
            "unique_without_file_name": unique_count,
            "duplicate_rows": duplicate_rows,
            "duplicate_rate": duplicate_rows / df.height if df.height else 0,
        })

result = pl.DataFrame(results).sort(["dataset", "date"])

output = Path("reports/duplicate_audit.csv")
output.parent.mkdir(parents=True, exist_ok=True)
result.write_csv(output)

print(result)
print("\nTotal duplicate rows by dataset:")
print(
    result.group_by("dataset")
    .agg(
        pl.col("rows").sum(),
        pl.col("duplicate_rows").sum(),
    )
)
print(f"\nSaved: {output}")
