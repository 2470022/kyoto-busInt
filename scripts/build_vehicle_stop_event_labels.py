from pathlib import Path
import polars as pl

INPUT_PATH = Path("data/analytics/ml/vehicle_stop_boundary_audit/boundary_timestamp_audit.parquet")
OUTPUT_ROOT = Path("data/analytics/ml/vehicle_stop_event_labels")

MAX_GPS_INTERVAL_SECONDS = 120
MAX_POSITION_AGE_SECONDS = 120

DUPLICATE_KEY = ["file_date", "start_date", "start_time", "trip_id", "vehicle_id", "stop_id", "boundary_type"]
EVENT_KEY = DUPLICATE_KEY + ["stop_sequence_int"]


def main() -> None:
    df = pl.read_parquet(INPUT_PATH)

    # 主ラベル対象は到着・通常出発。補助出発は別ファイルに分離する。
    primary = df.filter(pl.col("boundary_type").is_in(["arrival_candidate", "departure_candidate"]))
    auxiliary = df.filter(pl.col("boundary_type") == "departure_candidate_1_to_2")

    # 同じ便・停留所・イベント種別に属する候補の重複状況を集計する。
    duplicate_stats = (
        primary.group_by(DUPLICATE_KEY)
        .agg([
            pl.len().alias("duplicate_count"),
            pl.col("stop_sequence_int").n_unique().alias("current_sequence_count"),
            pl.col("next_stop_sequence_int").n_unique().alias("next_sequence_count"),
            pl.col("next_stop_id").n_unique().alias("next_stop_count"),
        ])
    )

    primary = (
        primary.join(duplicate_stats, on=DUPLICATE_KEY, how="left")
        .sort(EVENT_KEY + ["timestamp", "feed_timestamp"])
        .with_columns(
            pl.col("timestamp").rank("ordinal").over(EVENT_KEY).alias("event_candidate_rank")
        )
        .with_columns([
            pl.when(pl.col("next_sequence_count") > 1)
            .then(pl.lit("ambiguous_next_sequence"))
            .when((pl.col("duplicate_count") > 1) & (pl.col("event_candidate_rank") == 1))
            .then(pl.lit("keep_earliest_duplicate"))
            .when((pl.col("duplicate_count") > 1) & (pl.col("event_candidate_rank") > 1))
            .then(pl.lit("repeated_candidate"))
            .otherwise(pl.lit("unique_candidate"))
            .alias("duplicate_resolution"),
            (pl.col("next_timestamp") - pl.col("timestamp")).dt.total_seconds().alias("gps_interval_seconds"),
            (pl.col("feed_timestamp") - pl.col("timestamp")).dt.total_seconds().alias("current_position_age_seconds"),
            (pl.col("next_feed_timestamp") - pl.col("next_timestamp")).dt.total_seconds().alias("next_position_age_seconds"),
        ])
    )

    # 除外理由は優先順位を付けて1つの列に記録する。
    primary = primary.with_columns(
        pl.when(pl.col("duplicate_resolution") == "ambiguous_next_sequence")
        .then(pl.lit("ambiguous_next_sequence"))
        .when(pl.col("duplicate_resolution") == "repeated_candidate")
        .then(pl.lit("duplicate_same_sequence"))
        .when(pl.col("timestamp").is_null() | pl.col("next_timestamp").is_null())
        .then(pl.lit("missing_gps_timestamp"))
        .when(pl.col("gps_interval_seconds") <= 0)
        .then(pl.lit("invalid_gps_interval"))
        .when(pl.col("gps_interval_seconds") > MAX_GPS_INTERVAL_SECONDS)
        .then(pl.lit("gps_interval_over_120s"))
        .when((pl.col("current_position_age_seconds") < 0) | (pl.col("next_position_age_seconds") < 0))
        .then(pl.lit("negative_position_age"))
        .when((pl.col("current_position_age_seconds") > MAX_POSITION_AGE_SECONDS) | (pl.col("next_position_age_seconds") > MAX_POSITION_AGE_SECONDS))
        .then(pl.lit("stale_position"))
        .otherwise(None)
        .alias("exclusion_reason")
    )

    primary = primary.with_columns([
        pl.col("exclusion_reason").is_null().alias("is_high_quality"),
        pl.when(pl.col("boundary_type") == "arrival_candidate")
        .then(pl.lit("arrival"))
        .otherwise(pl.lit("departure"))
        .alias("event_type"),
        pl.col("timestamp").alias("event_lower_bound"),
        pl.col("next_timestamp").alias("event_upper_bound"),
        (pl.col("timestamp") + pl.duration(seconds=(pl.col("gps_interval_seconds") // 2))).alias("event_estimated_at"),
        pl.col("gps_interval_seconds").alias("event_interval_seconds"),
    ])

    output_columns = [
        "file_date", "start_date", "start_time", "trip_id", "vehicle_id",
        "route_id", "static_route_id", "stop_id", "stop_sequence_int",
        "next_stop_id", "next_stop_sequence_int", "event_type", "boundary_type",
        "event_lower_bound", "event_upper_bound", "event_estimated_at",
        "event_interval_seconds", "feed_timestamp", "next_feed_timestamp",
        "timestamp", "next_timestamp", "current_position_age_seconds",
        "next_position_age_seconds", "snapshot_interval_seconds",
        "current_status", "next_current_status", "latitude", "longitude",
        "next_latitude", "next_longitude", "duplicate_count",
        "current_sequence_count", "next_sequence_count", "next_stop_count",
        "event_candidate_rank", "duplicate_resolution", "is_high_quality",
        "exclusion_reason",
    ]

    audit = primary.select(output_columns)
    labels = audit.filter(pl.col("is_high_quality")).sort(["file_date", "trip_id", "stop_sequence_int", "event_estimated_at"])
    rejected = audit.filter(~pl.col("is_high_quality"))

    # 補助出発候補も同じ品質条件で評価するが、主ラベルには混ぜない。
    auxiliary = auxiliary.with_columns([
        (pl.col("next_timestamp") - pl.col("timestamp")).dt.total_seconds().alias("gps_interval_seconds"),
        (pl.col("feed_timestamp") - pl.col("timestamp")).dt.total_seconds().alias("current_position_age_seconds"),
        (pl.col("next_feed_timestamp") - pl.col("next_timestamp")).dt.total_seconds().alias("next_position_age_seconds"),
    ]).with_columns([
        pl.col("timestamp").alias("event_lower_bound"),
        pl.col("next_timestamp").alias("event_upper_bound"),
        (pl.col("timestamp") + pl.duration(seconds=(pl.col("gps_interval_seconds") // 2))).alias("event_estimated_at"),
        pl.col("gps_interval_seconds").alias("event_interval_seconds"),
    ]).with_columns(
        pl.when(pl.col("timestamp").is_null() | pl.col("next_timestamp").is_null())
        .then(pl.lit("missing_gps_timestamp"))
        .when(pl.col("gps_interval_seconds") <= 0)
        .then(pl.lit("invalid_gps_interval"))
        .when(pl.col("gps_interval_seconds") > MAX_GPS_INTERVAL_SECONDS)
        .then(pl.lit("gps_interval_over_120s"))
        .when((pl.col("current_position_age_seconds") < 0) | (pl.col("next_position_age_seconds") < 0))
        .then(pl.lit("negative_position_age"))
        .when((pl.col("current_position_age_seconds") > MAX_POSITION_AGE_SECONDS) | (pl.col("next_position_age_seconds") > MAX_POSITION_AGE_SECONDS))
        .then(pl.lit("stale_position"))
        .otherwise(None)
        .alias("exclusion_reason")
    ).with_columns(pl.col("exclusion_reason").is_null().alias("is_high_quality"))

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels_path = OUTPUT_ROOT / "event_labels.parquet"
    audit_path = OUTPUT_ROOT / "event_label_audit.parquet"
    rejected_path = OUTPUT_ROOT / "rejected_event_labels.parquet"
    auxiliary_path = OUTPUT_ROOT / "auxiliary_departure_labels.parquet"

    labels.write_parquet(labels_path, compression="zstd")
    audit.write_parquet(audit_path, compression="zstd")
    rejected.write_parquet(rejected_path, compression="zstd")
    auxiliary.write_parquet(auxiliary_path, compression="zstd")

    print("=== Primary event label summary ===")
    print(labels.group_by("event_type").agg([
        pl.len().alias("label_count"),
        pl.col("event_interval_seconds").median().alias("interval_median"),
        pl.col("event_interval_seconds").quantile(0.90).alias("interval_p90"),
        pl.col("event_interval_seconds").max().alias("interval_max"),
    ]).sort("event_type"))

    print("\n=== Audit decision summary ===")
    print(audit.group_by(["event_type", "is_high_quality", "exclusion_reason"]).len().sort(["event_type", "is_high_quality"]))

    print("\n=== Duplicate resolution summary ===")
    print(audit.group_by(["event_type", "duplicate_resolution"]).len().sort(["event_type", "duplicate_resolution"]))

    print("\n=== Auxiliary departure summary ===")
    print(auxiliary.group_by("is_high_quality").agg([
        pl.len().alias("count"),
        pl.col("event_interval_seconds").median().alias("interval_median"),
    ]))

    print(f"\nPrimary labels: {labels.height:,} -> {labels_path}")
    print(f"Audit rows: {audit.height:,} -> {audit_path}")
    print(f"Rejected rows: {rejected.height:,} -> {rejected_path}")
    print(f"Auxiliary rows: {auxiliary.height:,} -> {auxiliary_path}")


if __name__ == "__main__":
    main()
