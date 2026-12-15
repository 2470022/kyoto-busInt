from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


DEFAULT_INPUT = Path("data/analytics/ml/vehicle_stop_delay_dataset/stop_delay_join_audit.parquet")
DEFAULT_OUTPUT_DIR = Path("data/analytics/ml/vehicle_stop_delay_unmatched_audit")

GROUP_CANDIDATES = [
    "event_type",
    "file_date",
    "start_date",
    "route_id",
    "static_route_id",
    "stop_id",
    "stop_sequence_int",
    "boundary_type",
    "current_status",
    "next_status",
    "static_stop_time_matched",
    "service_calendar_active",
]

NULL_CHECK_CANDIDATES = [
    "scheduled_event_datetime",
    "scheduled_arrival_datetime",
    "scheduled_departure_datetime",
    "static_route_id",
    "static_service_id",
    "static_stop_time_matched",
    "stop_id",
    "stop_sequence_int",
    "event_estimated_at",
    "event_lower_bound",
    "event_upper_bound",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit unmatched vehicle stop delay labels.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-size", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    lf = pl.scan_parquet(args.input)
    schema = lf.collect_schema()
    columns = schema.names()

    if "join_status" not in columns:
        raise ValueError(f"'join_status' column not found. Available columns: {columns}")

    unmatched = lf.filter(pl.col("join_status") != "matched").collect()
    if unmatched.is_empty():
        print("No unmatched rows.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)

    unmatched_path = args.output_dir / "unmatched_rows.parquet"
    unmatched.write_parquet(unmatched_path)

    print("=== Unmatched overview ===")
    print(f"Input: {args.input}")
    print(f"Total audit rows: {lf.select(pl.len()).collect().item():,}")
    print(f"Unmatched rows: {unmatched.height:,}")
    print(f"Unmatched rate: {unmatched.height / max(lf.select(pl.len()).collect().item(), 1):.4%}")
    print(f"Output: {unmatched_path}")

    print("\n=== Join status ===")
    print(unmatched.group_by("join_status").len().sort("len", descending=True))

    group_columns = [c for c in GROUP_CANDIDATES if c in unmatched.columns]
    for column in ["event_type", "file_date", "stop_id"]:
        if column not in group_columns and column in unmatched.columns:
            group_columns.append(column)

    if group_columns:
        summary = (
            unmatched.group_by(group_columns)
            .len()
            .sort("len", descending=True)
        )
        summary_path = args.output_dir / "unmatched_group_summary.parquet"
        summary.write_parquet(summary_path)
        print("\n=== Unmatched group summary ===")
        print(summary.head(50))
        print(f"Summary: {summary_path}")

    null_columns = [c for c in NULL_CHECK_CANDIDATES if c in unmatched.columns]
    if null_columns:
        null_summary = pl.DataFrame({
            "column": null_columns,
            "null_count": [unmatched[c].null_count() for c in null_columns],
            "null_rate": [unmatched[c].null_count() / unmatched.height for c in null_columns],
        }).sort("null_count", descending=True)
        null_path = args.output_dir / "unmatched_null_summary.parquet"
        null_summary.write_parquet(null_path)
        print("\n=== Null summary ===")
        print(null_summary)
        print(f"Null summary: {null_path}")

    sample_columns = [
        c for c in [
            "file_date", "event_type", "trip_id", "start_date", "start_time",
            "route_id", "static_route_id", "stop_id", "stop_sequence_int",
            "boundary_type", "event_estimated_at", "scheduled_event_datetime",
            "static_stop_time_matched", "service_calendar_active", "join_status",
        ] if c in unmatched.columns
    ]
    sample = unmatched.select(sample_columns).head(args.sample_size)
    sample_path = args.output_dir / "unmatched_samples.parquet"
    sample.write_parquet(sample_path)

    print("\n=== Unmatched samples ===")
    print(sample)
    print(f"Samples: {sample_path}")


if __name__ == "__main__":
    main()
