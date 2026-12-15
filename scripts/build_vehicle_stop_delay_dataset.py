
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

INPUT_PATH = Path("data/analytics/ml/vehicle_stop_event_labels/event_labels.parquet")
OBSERVATIONS_DIR = Path("data/analytics/weather_enriched_observations/trip_updates")
OUTPUT_DIR = Path("data/analytics/ml/vehicle_stop_delay_dataset")

TRIP_KEYS = ["file_date", "trip_id", "start_date", "start_time"]
STOP_KEYS = TRIP_KEYS + ["stop_id", "stop_sequence_int"]

SCHEDULE_COLUMNS = [
    "file_date", "trip_id", "start_date", "start_time", "stop_id",
    "stop_sequence_int", "static_route_id", "static_service_id",
    "scheduled_arrival_datetime", "scheduled_departure_datetime",
    "static_stop_time_matched",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build vehicle stop delay dataset from GPS event labels and historical RT observations.")
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--observations-dir", type=Path, default=OBSERVATIONS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_observations(observations_dir: Path) -> pl.DataFrame:
    paths = sorted(observations_dir.glob("date=*/data.parquet"))
    if not paths:
        raise FileNotFoundError(f"No observation partitions found: {observations_dir}/date=*/data.parquet")

    frames = []
    required = set(SCHEDULE_COLUMNS)

    for path in paths:
        frame = pl.read_parquet(path)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        frames.append(frame.select(SCHEDULE_COLUMNS))

    return pl.concat(frames, how="vertical_relaxed")


def normalize_labels(input_path: Path) -> pl.DataFrame:
    labels = pl.read_parquet(input_path)

    required = {
        "file_date", "start_date", "start_time", "trip_id", "vehicle_id",
        "route_id", "static_route_id", "stop_id", "stop_sequence_int",
        "event_type", "event_lower_bound", "event_upper_bound",
        "event_estimated_at", "event_interval_seconds", "is_high_quality",
    }
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Event labels missing columns: {sorted(missing)}")

    labels = labels.filter(pl.col("is_high_quality")).with_columns([
        pl.col("file_date").cast(pl.String),
        pl.col("start_date").cast(pl.String),
        pl.col("start_time").cast(pl.String),
        pl.col("trip_id").cast(pl.String),
        pl.col("stop_id").cast(pl.String),
        pl.col("stop_sequence_int").cast(pl.Int64, strict=False),
        pl.col("event_type").cast(pl.String),
    ])

    invalid = labels.filter(
        pl.col("file_date").is_null()
        | pl.col("start_date").is_null()
        | pl.col("start_time").is_null()
        | pl.col("trip_id").is_null()
        | pl.col("stop_id").is_null()
        | pl.col("stop_sequence_int").is_null()
        | ~pl.col("event_type").is_in(["arrival", "departure"])
    )
    if invalid.height:
        raise ValueError(f"Invalid high-quality labels: {invalid.height}")

    return labels


def build_schedule_index(observations: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    observations = observations.with_columns([
        pl.col("file_date").cast(pl.String),
        pl.col("trip_id").cast(pl.String),
        pl.col("start_date").cast(pl.String),
        pl.col("start_time").cast(pl.String),
        pl.col("stop_id").cast(pl.String),
        pl.col("stop_sequence_int").cast(pl.Int64, strict=False),
    ])

    observations = observations.filter(
        pl.col("trip_id").is_not_null()
        & pl.col("stop_id").is_not_null()
        & pl.col("stop_sequence_int").is_not_null()
    )

    trip_index = observations.select(TRIP_KEYS).unique()

    valid = observations.filter(pl.col("static_stop_time_matched") == True)

    schedule = (
        valid.group_by(STOP_KEYS)
        .agg([
            pl.col("static_route_id").drop_nulls().first().alias("static_route_id_obs"),
            pl.col("static_service_id").drop_nulls().first().alias("static_service_id"),
            pl.col("scheduled_arrival_datetime").drop_nulls().first().alias("scheduled_arrival_datetime"),
            pl.col("scheduled_departure_datetime").drop_nulls().first().alias("scheduled_departure_datetime"),
            pl.col("scheduled_arrival_datetime").drop_nulls().n_unique().alias("arrival_time_variants"),
            pl.col("scheduled_departure_datetime").drop_nulls().n_unique().alias("departure_time_variants"),
            pl.len().alias("observation_row_count"),
        ])
    )

    schedule_conflicts = schedule.filter(
        (pl.col("arrival_time_variants") > 1)
        | (pl.col("departure_time_variants") > 1)
    )

    return trip_index, schedule, schedule_conflicts


def build_dataset(input_path: Path, observations_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    labels = normalize_labels(input_path)
    observations = read_observations(observations_dir)
    trip_index, schedule, schedule_conflicts = build_schedule_index(observations)

    labels = labels.join(
        trip_index.with_columns(pl.lit(True).alias("trip_instance_found")),
        on=TRIP_KEYS,
        how="left",
    )

    joined = labels.join(schedule, on=STOP_KEYS, how="left")

    joined = joined.with_columns([
        pl.col("trip_instance_found").fill_null(False),
        pl.col("scheduled_arrival_datetime").is_not_null().alias("has_scheduled_arrival"),
        pl.col("scheduled_departure_datetime").is_not_null().alias("has_scheduled_departure"),
    ])

    joined = joined.with_columns(
        pl.when(pl.col("event_type") == "arrival")
        .then(pl.col("scheduled_arrival_datetime"))
        .when(pl.col("event_type") == "departure")
        .then(pl.col("scheduled_departure_datetime"))
        .otherwise(None)
        .alias("scheduled_event_datetime")
    )

    joined = joined.with_columns(
        pl.when(~pl.col("trip_instance_found"))
        .then(pl.lit("trip_instance_not_found"))
        .when(pl.col("observation_row_count").is_null())
        .then(pl.lit("stop_time_not_found"))
        .when(pl.col("scheduled_event_datetime").is_null())
        .then(pl.lit("scheduled_event_time_missing"))
        .when(
            (pl.col("arrival_time_variants").fill_null(0) > 1)
            | (pl.col("departure_time_variants").fill_null(0) > 1)
        )
        .then(pl.lit("schedule_time_conflict"))
        .otherwise(pl.lit("matched"))
        .alias("join_status")
    )

    joined = joined.with_columns([
        pl.when(pl.col("scheduled_event_datetime").is_not_null())
        .then((pl.col("event_estimated_at") - pl.col("scheduled_event_datetime")).dt.total_seconds())
        .otherwise(None)
        .alias("delay_seconds"),
        pl.when(pl.col("scheduled_event_datetime").is_not_null())
        .then((pl.col("event_lower_bound") - pl.col("scheduled_event_datetime")).dt.total_seconds())
        .otherwise(None)
        .alias("delay_lower_bound_seconds"),
        pl.when(pl.col("scheduled_event_datetime").is_not_null())
        .then((pl.col("event_upper_bound") - pl.col("scheduled_event_datetime")).dt.total_seconds())
        .otherwise(None)
        .alias("delay_upper_bound_seconds"),
        pl.lit("gps_state_transition_estimate").alias("label_source"),
    ])

    audit_columns = [
        "file_date", "start_date", "start_time", "trip_id", "vehicle_id",
        "route_id", "static_route_id", "static_route_id_obs", "static_service_id",
        "stop_id", "stop_sequence_int", "event_type", "boundary_type",
        "event_lower_bound", "event_upper_bound", "event_estimated_at",
        "event_interval_seconds", "scheduled_event_datetime", "delay_seconds",
        "delay_lower_bound_seconds", "delay_upper_bound_seconds",
        "arrival_time_variants", "departure_time_variants",
        "observation_row_count", "trip_instance_found", "join_status",
        "is_high_quality", "label_source",
    ]
    audit = joined.select([c for c in audit_columns if c in joined.columns])

    dataset_columns = [
        "file_date", "start_date", "start_time", "trip_id", "vehicle_id",
        "route_id", "static_route_id", "static_route_id_obs", "static_service_id",
        "stop_id", "stop_sequence_int", "event_type", "boundary_type",
        "event_lower_bound", "event_upper_bound", "event_estimated_at",
        "event_interval_seconds", "scheduled_event_datetime", "delay_seconds",
        "delay_lower_bound_seconds", "delay_upper_bound_seconds",
        "snapshot_interval_seconds", "current_position_age_seconds",
        "next_position_age_seconds", "latitude", "longitude",
        "next_latitude", "next_longitude", "observation_row_count",
        "label_source",
    ]

    dataset = joined.filter(pl.col("join_status") == "matched").select(
        [c for c in dataset_columns if c in joined.columns]
    )

    return dataset, audit, schedule_conflicts


def build_summary(dataset: pl.DataFrame) -> pl.DataFrame:
    if dataset.is_empty():
        return pl.DataFrame()

    return (
        dataset.group_by(["file_date", "event_type"])
        .agg([
            pl.len().alias("label_count"),
            pl.col("delay_seconds").mean().alias("delay_mean_seconds"),
            pl.col("delay_seconds").median().alias("delay_median_seconds"),
            pl.col("delay_seconds").quantile(0.9).alias("delay_p90_seconds"),
            pl.col("delay_seconds").min().alias("delay_min_seconds"),
            pl.col("delay_seconds").max().alias("delay_max_seconds"),
            pl.col("event_interval_seconds").median().alias("event_interval_median_seconds"),
        ])
        .sort(["file_date", "event_type"])
    )


def main() -> None:
    args = parse_args()

    output_paths = [
        args.output_dir / "stop_delay_dataset.parquet",
        args.output_dir / "stop_delay_join_audit.parquet",
        args.output_dir / "stop_delay_dataset_summary.parquet",
        args.output_dir / "stop_delay_schedule_conflicts.parquet",
    ]

    if not args.overwrite:
        existing = [str(path) for path in output_paths if path.exists()]
        if existing:
            raise FileExistsError(f"Output files already exist. Use --overwrite: {existing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset, audit, schedule_conflicts = build_dataset(args.input, args.observations_dir)
    summary = build_summary(dataset)

    dataset.write_parquet(output_paths[0], compression="zstd")
    audit.write_parquet(output_paths[1], compression="zstd")
    summary.write_parquet(output_paths[2], compression="zstd")
    schedule_conflicts.write_parquet(output_paths[3], compression="zstd")

    print("=== Dataset summary ===")
    print(f"High-quality input labels: {audit.height:,}")
    print(f"Matched labels: {dataset.height:,}")
    print(f"Unmatched labels: {audit.filter(pl.col('join_status') != 'matched').height:,}")
    print(f"Schedule conflict keys: {schedule_conflicts.height:,}")
    print(f"Output: {output_paths[0]}")
    print(f"Audit: {output_paths[1]}")
    print(f"Summary: {output_paths[2]}")
    print(f"Schedule conflicts: {output_paths[3]}")

    print("\n=== Join status ===")
    print(audit.group_by("join_status").len().sort("join_status"))

    print("\n=== Event type summary ===")
    if not summary.is_empty():
        print(
            summary.group_by("event_type")
            .agg([
                pl.col("label_count").sum().alias("label_count"),
                pl.col("delay_median_seconds").median().alias("daily_median_delay_median_seconds"),
                pl.col("delay_p90_seconds").median().alias("daily_p90_median_seconds"),
            ])
            .sort("event_type")
        )

    print("\n=== Schedule conflict summary ===")
    if schedule_conflicts.is_empty():
        print("No schedule conflicts.")
    else:
        print(
            schedule_conflicts.group_by(["arrival_time_variants", "departure_time_variants"])
            .len()
            .sort("len", descending=True)
        )


if __name__ == "__main__":
    main()
