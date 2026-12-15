
from pathlib import Path
import polars as pl

INPUT_PATH = Path("data/analytics/ml/vehicle_stop_status_audit/transitions.parquet")
OUTPUT_ROOT = Path("data/analytics/ml/vehicle_stop_boundary_audit")


def main() -> None:
    df = pl.read_parquet(INPUT_PATH)
    df = df.with_columns(
        pl.when((pl.col("current_status") == 0) & (pl.col("next_current_status") == 1) & (~pl.col("stop_id_changed")))
        .then(pl.lit("arrival_candidate"))
        .when((pl.col("current_status") == 1) & (pl.col("next_current_status") == 0) & pl.col("stop_id_changed"))
        .then(pl.lit("departure_candidate"))
        .when((pl.col("current_status") == 1) & (pl.col("next_current_status") == 2) & (~pl.col("stop_id_changed")))
        .then(pl.lit("departure_candidate_1_to_2"))
        .otherwise(None)
        .alias("boundary_type")
    )

    candidates = df.filter(pl.col("boundary_type").is_not_null())

    print("=== Candidate counts ===")
    print(candidates.group_by("boundary_type").agg([
        pl.len().alias("count"),
        pl.col("snapshot_interval_seconds").median().alias("interval_median"),
        pl.col("snapshot_interval_seconds").quantile(0.90).alias("interval_p90"),
        pl.col("snapshot_interval_seconds").max().alias("interval_max"),
    ]).sort("boundary_type"))

    print("\n=== Interval distribution ===")
    print(candidates.group_by("boundary_type").agg([
        (pl.col("snapshot_interval_seconds") <= 90).mean().alias("within_90s_rate"),
        (pl.col("snapshot_interval_seconds") <= 120).mean().alias("within_120s_rate"),
        (pl.col("snapshot_interval_seconds") <= 180).mean().alias("within_180s_rate"),
        (pl.col("snapshot_interval_seconds") > 300).sum().alias("over_300s_count"),
    ]).sort("boundary_type"))

    print("\n=== Candidate interval describe ===")
    for boundary_type in candidates["boundary_type"].unique().sort().to_list():
        part = candidates.filter(pl.col("boundary_type") == boundary_type)
        print(f"\n--- {boundary_type} ---")
        print(part.select("snapshot_interval_seconds").describe())

    print("\n=== Long intervals (> 180 sec) ===")
    long_intervals = candidates.filter(pl.col("snapshot_interval_seconds") > 180)
    if long_intervals.height > 0:
        print(long_intervals.select([
            "file_date", "trip_id", "vehicle_id", "stop_id", "next_stop_id",
            "current_stop_sequence", "next_stop_sequence_int",
            "current_status", "next_current_status",
            "feed_timestamp", "next_feed_timestamp",
            "timestamp", "next_timestamp", "snapshot_interval_seconds",
            "latitude", "longitude", "next_latitude", "next_longitude",
        ]).head(30))
    else:
        print("No candidates with intervals over 180 seconds.")

    key_columns = ["file_date", "start_date", "start_time", "trip_id", "vehicle_id", "stop_id", "boundary_type"]
    duplicate_keys = candidates.group_by(key_columns).len().filter(pl.col("len") > 1)
    print(f"\nDuplicate boundary keys: {duplicate_keys.height:,}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_ROOT / "boundary_candidates.parquet"
    candidates.write_parquet(output_path, compression="zstd")
    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
