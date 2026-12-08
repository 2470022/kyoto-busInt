from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import re

import polars as pl

ROOT = Path("data")
STATIC_DIR = ROOT / "raw/static_gtfs"
OUTPUT = Path("reports/static_matching_all_days.csv")


def load_static(path: Path):
    with ZipFile(path) as zf:
        trips = pl.read_csv(
            BytesIO(zf.read("trips.txt")),
            infer_schema=False,
        )
    return trips.select("trip_id", "route_id").unique()


def snapshot_date(filename: str) -> str:
    match = re.search(r"KyotoBus_static_(\d{8})_", filename)
    if not match:
        raise ValueError(f"Unexpected filename: {filename}")
    value = match.group(1)
    return f"{value[:4]}-{value[4:6]}-{value[6:8]}"


# Staticは最初に一度だけ読み込む
snapshots = []
for path in sorted(STATIC_DIR.glob("KyotoBus_static_*.zip")):
    snapshots.append({
        "file": path.name,
        "date": snapshot_date(path.name),
        "trips": load_static(path),
    })

results = []

for dataset in ["trip_updates", "vehicle_positions"]:
    base = ROOT / f"processed/{dataset}"

    for partition in sorted(base.glob("date=*")):
        day = partition.name.replace("date=", "")
        parquet = partition / "data.parquet"

        if not parquet.exists():
            continue

        rt = (
            pl.read_parquet(parquet)
            .select("trip_id", "route_id")
            .with_columns([
                pl.col("trip_id").cast(pl.String),
                pl.col("route_id").cast(pl.String),
            ])
            .unique()
        )

        total_ids = rt.select("trip_id").n_unique()

        for snapshot in snapshots:
            joined = rt.join(
                snapshot["trips"].rename({
                    "route_id": "static_route_id"
                }),
                on="trip_id",
                how="inner",
            )

            matched_ids = joined.select("trip_id").n_unique()

            mismatches = joined.filter(
                pl.col("route_id") != pl.col("static_route_id")
            )

            results.append({
                "dataset": dataset,
                "rt_date": day,
                "static_date": snapshot["date"],
                "static_file": snapshot["file"],
                "rt_trip_ids": total_ids,
                "matched_trip_ids": matched_ids,
                "match_rate_pct": round(
                    matched_ids / total_ids * 100, 2
                ) if total_ids else None,
                "route_mismatch_pairs": mismatches.height,
            })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

report = pl.DataFrame(results).sort([
    "dataset",
    "rt_date",
    "match_rate_pct",
], descending=[False, False, True])

report.write_csv(OUTPUT)

print(f"Saved: {OUTPUT}")
print(f"Rows: {report.height:,}")

# 日ごとに一致率が高い上位3候補を表示
for dataset in ["trip_updates", "vehicle_positions"]:
    print(f"\n===== {dataset} =====")

    subset = report.filter(pl.col("dataset") == dataset)

    for day in subset["rt_date"].unique(maintain_order=True):
        candidates = (
            subset.filter(pl.col("rt_date") == day)
            .sort(
                ["match_rate_pct", "route_mismatch_pairs"],
                descending=[True, False],
            )
            .head(3)
        )

        print(f"\n{day}")
        print(candidates.select([
            "static_date",
            "match_rate_pct",
            "route_mismatch_pairs",
        ]))
