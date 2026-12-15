from pathlib import Path
import polars as pl

INPUT_PATH = Path("data/analytics/ml/vehicle_stop_boundary_audit/boundary_timestamp_audit.parquet")
OUTPUT_ROOT = Path("data/analytics/ml/vehicle_stop_boundary_audit")

KEY_COLUMNS = ["file_date", "start_date", "start_time", "trip_id", "vehicle_id", "stop_id", "boundary_type"]


def main() -> None:
    df = pl.read_parquet(INPUT_PATH)

    duplicate_groups = (
        df.group_by(KEY_COLUMNS)
        .agg([
            pl.len().alias("duplicate_count"),
            pl.col("stop_sequence_int").n_unique().alias("current_sequence_count"),
            pl.col("next_stop_sequence_int").n_unique().alias("next_sequence_count"),
            pl.col("next_stop_id").n_unique().alias("next_stop_count"),
            pl.col("status_transition").n_unique().alias("transition_count"),
            pl.col("feed_timestamp").min().alias("first_feed_timestamp"),
            pl.col("feed_timestamp").max().alias("last_feed_timestamp"),
            pl.col("timestamp").min().alias("first_gps_timestamp"),
            pl.col("timestamp").max().alias("last_gps_timestamp"),
            pl.col("snapshot_interval_seconds").max().alias("max_snapshot_interval"),
            pl.col("gps_interval_seconds").max().alias("max_gps_interval"),
        ])
        .filter(pl.col("duplicate_count") > 1)
        .with_columns([
            (pl.col("last_feed_timestamp") - pl.col("first_feed_timestamp")).dt.total_seconds().alias("feed_span_seconds"),
            (pl.col("last_gps_timestamp") - pl.col("first_gps_timestamp")).dt.total_seconds().alias("gps_span_seconds"),
            pl.when(pl.col("current_sequence_count") > 1)
            .then(pl.lit("multiple_current_sequences"))
            .when(pl.col("next_sequence_count") > 1)
            .then(pl.lit("multiple_next_sequences"))
            .when(pl.col("next_stop_count") > 1)
            .then(pl.lit("multiple_next_stops"))
            .when(pl.col("transition_count") > 1)
            .then(pl.lit("multiple_transitions"))
            .otherwise(pl.lit("same_sequence_repeated"))
            .alias("duplicate_category"),
        ])
        .sort(["duplicate_count", "gps_span_seconds"], descending=[True, True])
    )

    duplicate_rows = (
        df.join(duplicate_groups.select(KEY_COLUMNS), on=KEY_COLUMNS, how="inner")
        .sort(KEY_COLUMNS + ["feed_timestamp"])
    )

    print("=== Duplicate group overview ===")
    print(f"Duplicate groups: {duplicate_groups.height:,}")
    print(f"Rows in duplicate groups: {duplicate_rows.height:,}")

    print("\n=== Duplicate category summary ===")
    print(
        duplicate_groups.group_by("duplicate_category")
        .agg([
            pl.len().alias("group_count"),
            pl.col("duplicate_count").sum().alias("candidate_rows"),
            pl.col("feed_span_seconds").median().alias("feed_span_median"),
            pl.col("gps_span_seconds").median().alias("gps_span_median"),
            pl.col("duplicate_count").max().alias("max_duplicate_count"),
        ])
        .sort("group_count", descending=True)
    )

    print("\n=== Sequence variation summary ===")
    print(
        duplicate_groups.group_by([
            "current_sequence_count",
            "next_sequence_count",
            "next_stop_count",
            "transition_count",
        ])
        .len()
        .sort("len", descending=True)
        .head(30)
    )

    print("\n=== Duplicate group samples ===")
    print(
        duplicate_groups.select(
            KEY_COLUMNS + [
                "duplicate_count",
                "duplicate_category",
                "current_sequence_count",
                "next_sequence_count",
                "next_stop_count",
                "transition_count",
                "feed_span_seconds",
                "gps_span_seconds",
                "max_snapshot_interval",
            ]
        ).head(30)
    )

    print("\n=== Detailed duplicate event rows ===")
    print(
        duplicate_rows.select([
            "file_date", "trip_id", "vehicle_id", "stop_id",
            "boundary_type", "stop_sequence_int", "next_stop_sequence_int",
            "next_stop_id", "status_transition",
            "feed_timestamp", "next_feed_timestamp",
            "timestamp", "next_timestamp",
            "snapshot_interval_seconds", "gps_interval_seconds",
            "latitude", "longitude", "next_latitude", "next_longitude",
        ]).head(60)
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    groups_path = OUTPUT_ROOT / "duplicate_boundary_groups.parquet"
    rows_path = OUTPUT_ROOT / "duplicate_boundary_rows.parquet"

    duplicate_groups.write_parquet(groups_path, compression="zstd")
    duplicate_rows.write_parquet(rows_path, compression="zstd")

    print(f"\nGroup output: {groups_path}")
    print(f"Detail output: {rows_path}")


if __name__ == "__main__":
    main()
