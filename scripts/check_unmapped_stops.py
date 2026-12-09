from pathlib import Path
import polars as pl

stops_path = Path(
    "data/processed/static_gtfs/current/stops.txt"
)

stops = pl.read_csv(
    stops_path,
    infer_schema_length=10000,
    encoding="utf8-lossy",
)

target_ids = ["113_3", "128_3", "425_9"]

print("=== Exact matches ===")
print(
    stops.filter(
        pl.col("stop_id").is_in(target_ids)
    )
)

print("\n=== Candidate IDs by numeric prefix ===")
candidates = (
    stops.with_columns(
        pl.col("stop_id")
        .str.split("_")
        .list.first()
        .alias("stop_id_prefix")
    )
    .filter(
        pl.col("stop_id_prefix").is_in(["113", "128", "425"])
    )
    .select([
        "stop_id",
        "stop_name",
        "stop_lat",
        "stop_lon",
        "stop_id_prefix",
    ])
    .sort("stop_id_prefix", "stop_id")
)

print(candidates)