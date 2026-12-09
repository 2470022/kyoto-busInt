from pathlib import Path

import polars as pl

BASE = Path("data/analytics/normalized")
DATASETS = ["trip_updates", "vehicle_positions"]

results = []

for dataset in DATASETS:
    for path in sorted((BASE / dataset).glob("date=*/data.parquet")):
        df = pl.read_parquet(path)
        compare_cols = [c for c in df.columns if c != "file_name"]

        # 同じ内容・同じファイルの組み合わせごとに件数を数える
        per_file = (
            df.group_by(compare_cols + ["file_name"])
            .len()
            .filter(pl.col("len") > 1)
        )

        results.append({
            "dataset": dataset,
            "date": path.parent.name.removeprefix("date="),
            "within_file_duplicate_groups": per_file.height,
            "within_file_extra_rows": (
                per_file.select((pl.col("len") - 1).sum()).item() or 0
            ),
        })

result = pl.DataFrame(results).sort(["dataset", "date"])
print(result)

print("\nTotals:")
print(
    result.group_by("dataset").agg(
        pl.col("within_file_duplicate_groups").sum(),
        pl.col("within_file_extra_rows").sum(),
    )
)

output = Path("reports/duplicate_within_file_audit.csv")
result.write_csv(output)
print(f"\nSaved: {output}")
