from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


DEFAULT_UNMATCHED = Path("data/analytics/ml/vehicle_stop_delay_unmatched_audit/unmatched_rows.parquet")
DEFAULT_OBSERVATIONS = Path("data/analytics/stop_observations/trip_updates")
DEFAULT_OUTPUT_DIR = Path("data/analytics/ml/vehicle_stop_delay_unmatched_audit/observation_lookup")


TRIP_KEYS = ["file_date", "trip_id", "start_date", "start_time"]
STOP_KEYS = TRIP_KEYS + ["stop_id", "stop_sequence_int"]

OBSERVATION_COLUMNS = [
    *STOP_KEYS,
    "static_route_id",
    "static_service_id",
    "static_stop_time_matched",
    "scheduled_arrival_datetime",
    "scheduled_departure_datetime",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit unmatched stop-delay labels against historical observations.")
    parser.add_argument("--unmatched", type=Path, default=DEFAULT_UNMATCHED)
    parser.add_argument("--observations-dir", type=Path, default=DEFAULT_OBSERVATIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def require_columns(columns: list[str], required: list[str], source: str) -> None:
    missing = [column for column in required if column not in columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}. Available: {columns}")


def first_non_null(column: str) -> pl.Expr:
    return pl.col(column).drop_nulls().first().alias(column)


def main() -> None:
    args = parse_args()

    if not args.unmatched.exists():
        raise FileNotFoundError(f"Unmatched file not found: {args.unmatched}")

    observation_glob = str(args.observations_dir / "date=*" / "data.parquet")
    observation_files = sorted(args.observations_dir.glob("date=*/data.parquet"))
    if not observation_files:
        raise FileNotFoundError(f"No observation partitions found: {observation_glob}")

    labels = pl.read_parquet(args.unmatched)
    require_columns(labels.columns, STOP_KEYS, "Unmatched labels")

    observations_lf = pl.scan_parquet(observation_glob)
    observation_schema = observations_lf.collect_schema()
    observation_columns = observation_schema.names()

    required_observation_keys = STOP_KEYS
    require_columns(observation_columns, required_observation_keys, "Observations")

    selected_columns = [column for column in OBSERVATION_COLUMNS if column in observation_columns]
    observations = observations_lf.select(selected_columns).collect()

    print("=== Input overview ===")
    print(f"Unmatched labels: {labels.height:,}")
    print(f"Observation partitions: {len(observation_files):,}")
    print(f"Observation rows scanned: {observations.height:,}")

    trip_lookup = observations.select(TRIP_KEYS).unique()
    stop_agg_columns = [column for column in OBSERVATION_COLUMNS if column in observations.columns and column not in STOP_KEYS]

    if stop_agg_columns:
        stop_lookup = observations.group_by(STOP_KEYS).agg(
            [first_non_null(column) for column in stop_agg_columns]
            + [pl.len().alias("observation_row_count")]
        )
    else:
        stop_lookup = observations.group_by(STOP_KEYS).agg(
            pl.len().alias("observation_row_count")
        )

    trip_lookup = trip_lookup.with_columns(pl.lit(True).alias("trip_instance_found"))
    stop_lookup = stop_lookup.with_columns(pl.lit(True).alias("stop_observation_found"))

    audited = (
        labels.join(trip_lookup, on=TRIP_KEYS, how="left")
        .join(stop_lookup, on=STOP_KEYS, how="left")
        .with_columns([
            pl.col("trip_instance_found").fill_null(False),
            pl.col("stop_observation_found").fill_null(False),
        ])
    )

    if "static_stop_time_matched" in audited.columns:
        static_matched = pl.col("static_stop_time_matched").fill_null(False)
    else:
        static_matched = pl.lit(False)

    arrival_schedule = (
        pl.col("scheduled_arrival_datetime").is_not_null()
        if "scheduled_arrival_datetime" in audited.columns
        else pl.lit(False)
    )
    departure_schedule = (
        pl.col("scheduled_departure_datetime").is_not_null()
        if "scheduled_departure_datetime" in audited.columns
        else pl.lit(False)
    )

    event_schedule_found = (
        pl.when(pl.col("event_type") == "arrival").then(arrival_schedule)
        .when(pl.col("event_type") == "departure").then(departure_schedule)
        .otherwise(pl.lit(False))
    )

    audited = audited.with_columns(event_schedule_found.alias("event_schedule_found"))

    audited = audited.with_columns(
        pl.when(~pl.col("trip_instance_found"))
        .then(pl.lit("trip_instance_not_found"))
        .when(~pl.col("stop_observation_found"))
        .then(pl.lit("stop_observation_not_found"))
        .when(~static_matched)
        .then(pl.lit("static_stop_time_not_matched"))
        .when(~pl.col("event_schedule_found"))
        .then(pl.lit("event_schedule_null"))
        .otherwise(pl.lit("schedule_available"))
        .alias("observation_lookup_status")
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    detail_path = args.output_dir / "observation_lookup_audit.parquet"
    audited.write_parquet(detail_path)

    status_summary = (
        audited.group_by("observation_lookup_status")
        .len()
        .sort("len", descending=True)
    )
    status_path = args.output_dir / "observation_lookup_status_summary.parquet"
    status_summary.write_parquet(status_path)

    group_columns = [
        column for column in [
            "event_type",
            "file_date",
            "route_id",
            "static_route_id",
            "stop_id",
            "stop_sequence_int",
            "observation_lookup_status",
        ]
        if column in audited.columns
    ]
    group_summary = (
        audited.group_by(group_columns)
        .len()
        .sort("len", descending=True)
    )
    group_path = args.output_dir / "observation_lookup_group_summary.parquet"
    group_summary.write_parquet(group_path)

    print("\n=== Observation lookup status ===")
    print(status_summary)

    print("\n=== Lookup group summary (top 50) ===")
    print(group_summary.head(50))

    print("\n=== Schedule availability ===")
    print(f"Trip instances found: {audited['trip_instance_found'].sum():,}")
    print(f"Stop observations found: {audited['stop_observation_found'].sum():,}")
    print(f"Event schedules found: {audited['event_schedule_found'].sum():,}")

    print("\n=== Output ===")
    print(f"Detail: {detail_path}")
    print(f"Status summary: {status_path}")
    print(f"Group summary: {group_path}")


if __name__ == "__main__":
    main()
