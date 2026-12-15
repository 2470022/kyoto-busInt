#!/usr/bin/env python3
"""Audit GTFS-RT departure-time transitions before building realtime ML labels.

This script deliberately does NOT assume that rt_departure_datetime is actual.
It records the first snapshot where the reported departure time is <= feed_timestamp,
along with the immediately preceding snapshot for the same trip instance and stop.

Output:
  data/analytics/ml/label_audit/departure_transition_candidates.parquet
  data/analytics/ml/label_audit/daily_summary.parquet

Run:
  uv run python scripts/audit_departure_transitions.py
  uv run python scripts/audit_departure_transitions.py --date 2026-11-19
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

INPUT_ROOT = Path(
    "data/analytics/weather_enriched_observations/trip_updates"
)
OUTPUT_ROOT = Path("data/analytics/ml/label_audit")

KEYS = [
    "service_date",
    "start_date",
    "start_time",
    "trip_id",
    "stop_id",
    "stop_sequence_int",
]

REQUIRED = [
    *KEYS,
    "feed_timestamp",
    "route_id",
    "direction_id",
    "rt_departure_datetime",
    "rt_departure_minus_schedule_seconds",
    "scheduled_departure_datetime",
    "has_rt_departure_event",
    "static_stop_time_matched",
    "service_calendar_active",
    "region_id",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "snowfall",
    "weather_code",
    "cloud_cover",
    "wind_speed_10m",
    "wind_gusts_10m",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--date", help="Only process YYYY-MM-DD")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.date:
        paths = [
            INPUT_ROOT / f"date={args.date}" / "data.parquet"
        ]
    else:
        paths = sorted(INPUT_ROOT.glob("date=*/data.parquet"))

    if not paths:
        raise SystemExit(f"No input parquet files found under {INPUT_ROOT}")

    candidate_frames = []
    summaries = []

    for path in paths:
        if not path.exists():
            print(f"[SKIP] missing: {path}")
            continue

        date = path.parent.name.removeprefix("date=")
        schema = pl.read_parquet_schema(path)
        missing = [c for c in REQUIRED if c not in schema]
        if missing:
            raise RuntimeError(
                f"{path}: required columns missing: {missing}"
            )

        # Keep only rows that can be used to audit departure-time progression.
        df = pl.read_parquet(path, columns=REQUIRED)

        df = df.with_columns(
            (pl.col("rt_departure_datetime") <= pl.col("feed_timestamp"))
            .fill_null(False)
            .alias("_departure_time_is_past")
        )

        # For each trip instance + stop, inspect chronological snapshots.
        df = df.sort(KEYS + ["feed_timestamp"])
        df = df.with_columns([
            pl.col("rt_departure_datetime")
            .shift(1)
            .over(KEYS)
            .alias("previous_rt_departure_datetime"),
            pl.col("rt_departure_minus_schedule_seconds")
            .shift(1)
            .over(KEYS)
            .alias("previous_reported_delay_seconds"),
            pl.col("feed_timestamp")
            .shift(1)
            .over(KEYS)
            .alias("previous_feed_timestamp"),
            pl.col("_departure_time_is_past")
            .shift(1)
            .over(KEYS)
            .fill_null(False)
            .alias("previous_was_past"),
        ])

        # First transition from "reported departure is still in the future"
        # to "reported departure time is now in the past".
        transitions = (
            df.filter(
                pl.col("_departure_time_is_past")
                & ~pl.col("previous_was_past")
                & pl.col("rt_departure_datetime").is_not_null()
                & pl.col("rt_departure_minus_schedule_seconds").is_not_null()
            )
            .sort(KEYS + ["feed_timestamp"])
            .unique(subset=KEYS, keep="first", maintain_order=True)
            .with_columns(pl.lit(date).alias("partition_date"))
            .select([
                "partition_date",
                *KEYS,
                "route_id",
                "direction_id",
                "feed_timestamp",
                "previous_feed_timestamp",
                "scheduled_departure_datetime",
                "rt_departure_datetime",
                "rt_departure_minus_schedule_seconds",
                "previous_rt_departure_datetime",
                "previous_reported_delay_seconds",
                "static_stop_time_matched",
                "service_calendar_active",
                "region_id",
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "rain",
                "snowfall",
                "weather_code",
                "cloud_cover",
                "wind_speed_10m",
                "wind_gusts_10m",
            ])
        )

        # Summary counts are partition-level and help identify whether the
        # transition behavior is consistent across dates.
        summary = df.select([
            pl.len().alias("snapshot_rows"),
            pl.struct(KEYS).n_unique().alias("trip_stop_instances"),
            pl.col("_departure_time_is_past")
            .sum()
            .alias("rows_with_departure_time_in_past"),
            pl.col("rt_departure_datetime")
            .is_not_null()
            .sum()
            .alias("rows_with_departure_datetime"),
            pl.col("rt_departure_minus_schedule_seconds")
            .is_not_null()
            .sum()
            .alias("rows_with_departure_delay"),
        ]).with_columns([
            pl.lit(date).alias("partition_date"),
            pl.lit(transitions.height).alias("first_past_transition_instances"),
        ]).select([
            "partition_date",
            "snapshot_rows",
            "trip_stop_instances",
            "rows_with_departure_datetime",
            "rows_with_departure_delay",
            "rows_with_departure_time_in_past",
            "first_past_transition_instances",
        ])

        candidate_frames.append(transitions)
        summaries.append(summary)

        print(
            f"[OK] {date}: snapshots={df.height:,}, "
            f"trip_stop_instances={summary['trip_stop_instances'][0]:,}, "
            f"first_past_transitions={transitions.height:,}"
        )

    if not candidate_frames:
        raise SystemExit("No partitions were processed.")

    candidates = pl.concat(candidate_frames, how="diagonal_relaxed")
    summary_df = pl.concat(summaries, how="diagonal_relaxed")

    candidate_path = OUTPUT_ROOT / "departure_transition_candidates.parquet"
    summary_path = OUTPUT_ROOT / "daily_summary.parquet"

    if not args.overwrite:
        for p in (candidate_path, summary_path):
            if p.exists():
                raise SystemExit(
                    f"{p} already exists. Pass --overwrite to replace it."
                )

    candidates.write_parquet(candidate_path)
    summary_df.write_parquet(summary_path)

    print("\n=== Overall audit ===")
    print(f"Candidate transitions: {candidates.height:,}")
    print(
        "Candidate delay median:",
        candidates.select(
            pl.col("rt_departure_minus_schedule_seconds").median()
        ).item(),
    )
    print(
        "Candidate delay p01/p99:",
        candidates.select([
            pl.col(
                "rt_departure_minus_schedule_seconds"
            ).quantile(0.01).alias("delay_p01"),
            pl.col(
                "rt_departure_minus_schedule_seconds"
            ).quantile(0.99).alias("delay_p99"),
        ]),
    )
    print("\n=== Daily summary ===")
    print(summary_df.sort("partition_date"))
    print(f"\nSaved: {candidate_path}")
    print(f"Saved: {summary_path}")
    print(
        "\nIMPORTANT: these are transition candidates, not verified actual "
        "departure labels. Compare previous/current reported times and "
        "validate representative trips before model training."
    )


if __name__ == "__main__":
    main()
