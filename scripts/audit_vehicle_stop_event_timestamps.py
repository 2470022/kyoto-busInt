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

    candidates = (
        df.filter(pl.col("boundary_type").is_not_null())
        .with_columns([
            (pl.col("feed_timestamp") - pl.col("timestamp")).dt.total_seconds().alias("current_position_age_seconds"),
            (pl.col("next_feed_timestamp") - pl.col("next_timestamp")).dt.total_seconds().alias("next_position_age_seconds"),
            (pl.col("next_timestamp") - pl.col("timestamp")).dt.total_seconds().alias("gps_interval_seconds"),
        ])
    )

    print("=== Timestamp availability ===")
    print(candidates.select([
        pl.len().alias("candidate_count"),
        pl.col("timestamp").is_null().sum().alias("current_timestamp_null"),
        pl.col("next_timestamp").is_null().sum().alias("next_timestamp_null"),
        pl.col("current_position_age_seconds").is_null().sum().alias("current_age_null"),
        pl.col("next_position_age_seconds").is_null().sum().alias("next_age_null"),
        pl.col("gps_interval_seconds").is_null().sum().alias("gps_interval_null"),
    ]))

    print("\n=== GPS interval statistics by boundary type ===")
    print(candidates.group_by("boundary_type").agg([
        pl.len().alias("count"),
        pl.col("snapshot_interval_seconds").median().alias("feed_interval_median"),
        pl.col("gps_interval_seconds").median().alias("gps_interval_median"),
        pl.col("gps_interval_seconds").quantile(0.90).alias("gps_interval_p90"),
        pl.col("gps_interval_seconds").min().alias("gps_interval_min"),
        pl.col("gps_interval_seconds").max().alias("gps_interval_max"),
        (pl.col("gps_interval_seconds") > 0).mean().alias("gps_interval_positive_rate"),
        (pl.col("gps_interval_seconds") <= 90).mean().alias("gps_interval_within_90s_rate"),
    ]).sort("boundary_type"))

    print("\n=== Position timestamp age statistics ===")
    print(candidates.group_by("boundary_type").agg([
        pl.col("current_position_age_seconds").median().alias("current_age_median"),
        pl.col("current_position_age_seconds").quantile(0.90).alias("current_age_p90"),
        pl.col("next_position_age_seconds").median().alias("next_age_median"),
        pl.col("next_position_age_seconds").quantile(0.90).alias("next_age_p90"),
        (pl.col("current_position_age_seconds").is_between(0, 120, closed="both")).mean().alias("current_age_0_120_rate"),
        (pl.col("next_position_age_seconds").is_between(0, 120, closed="both")).mean().alias("next_age_0_120_rate"),
    ]).sort("boundary_type"))

    print("\n=== GPS interval quality ===")
    print(candidates.group_by("boundary_type").agg([
        (pl.col("gps_interval_seconds") <= 0).sum().alias("non_positive_interval_count"),
        (pl.col("gps_interval_seconds") > 120).sum().alias("over_120s_count"),
        (pl.col("gps_interval_seconds") > 180).sum().alias("over_180s_count"),
        (pl.col("gps_interval_seconds").is_null()).sum().alias("null_interval_count"),
    ]).sort("boundary_type"))

    print("\n=== Invalid or stale timestamp samples ===")
    invalid = candidates.filter(
        pl.col("gps_interval_seconds").is_null()
        | (pl.col("gps_interval_seconds") <= 0)
        | (pl.col("current_position_age_seconds") < 0)
        | (pl.col("current_position_age_seconds") > 120)
        | (pl.col("next_position_age_seconds") < 0)
        | (pl.col("next_position_age_seconds") > 120)
    )
    print(invalid.select([
        "file_date", "trip_id", "vehicle_id", "stop_id", "next_stop_id",
        "boundary_type", "current_status", "next_current_status",
        "feed_timestamp", "next_feed_timestamp",
        "timestamp", "next_timestamp",
        "snapshot_interval_seconds", "gps_interval_seconds",
        "current_position_age_seconds", "next_position_age_seconds",
    ]).head(30))
    print(f"Invalid or stale candidates: {invalid.height:,}")

    print("\n=== Duplicate boundary keys ===")
    key_columns = ["file_date", "start_date", "start_time", "trip_id", "vehicle_id", "stop_id", "boundary_type"]
    duplicate_keys = candidates.group_by(key_columns).agg([
        pl.len().alias("duplicate_count"),
        pl.col("feed_timestamp").min().alias("first_feed_timestamp"),
        pl.col("feed_timestamp").max().alias("last_feed_timestamp"),
        pl.col("snapshot_interval_seconds").max().alias("max_snapshot_interval"),
    ]).filter(pl.col("duplicate_count") > 1).sort("duplicate_count", descending=True)

    print(f"Duplicate key groups: {duplicate_keys.height:,}")
    print(duplicate_keys.head(30))

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    candidates.write_parquet(OUTPUT_ROOT / "boundary_timestamp_audit.parquet", compression="zstd")
    duplicate_keys.write_parquet(OUTPUT_ROOT / "duplicate_boundary_keys.parquet", compression="zstd")
    print(f"\nOutputs: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
