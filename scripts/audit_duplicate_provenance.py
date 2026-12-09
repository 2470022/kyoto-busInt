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

        duplicate_groups = (
            df.group_by(compare_cols)
            .agg(
                pl.len().alias("n_rows"),
                pl.col("file_name").n_unique().alias("n_files"),
            )
            .filter(pl.col("n_rows") > 1)
        )

        same_file = duplicate_groups.filter(pl.col("n_files") == 1)
        cross_file = duplicate_groups.filter(pl.col("n_files") > 1)

        results.append({
            "dataset": dataset,
            "date": path.parent.name.removeprefix("date="),
            "duplicate_groups": duplicate_groups.height,
            "same_file_groups": same_file.height,
            "same_file_extra_rows": (
                same_file.select(
                    (pl.col("n_rows") - 1).sum()
                ).item() or 0
            ),
            "cross_file_groups": cross_file.height,
            "cross_file_extra_rows": (
                cross_file.select(
                    (pl.col("n_rows") - 1).sum()
                ).item() or 0
            ),
        })

result = pl.DataFrame(results).sort(["dataset", "date"])

output = Path("reports/duplicate_provenance.csv")
result.write_csv(output)

print(result)
print("\nTotals:")
print(
    result.group_by("dataset")
    .agg(
        pl.col("duplicate_groups").sum(),
        pl.col("same_file_groups").sum(),
        pl.col("same_file_extra_rows").sum(),
        pl.col("cross_file_groups").sum(),
        pl.col("cross_file_extra_rows").sum(),
    )
)
print(f"\nSaved: {output}")
