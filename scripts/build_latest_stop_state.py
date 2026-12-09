from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

INPUT_DIR = Path("data/analytics/stop_observations/trip_updates")
OUTPUT_DIR = Path("data/analytics/latest_stop_state/trip_updates")
REPORT_PATH = Path("reports/latest_stop_state_quality_summary.csv")

# A GTFS-RT trip instance is identified by its service date and trip descriptor.
# stop_sequence distinguishes each stop update within that trip.
KEY_COLUMNS = [
    "service_date",
    "trip_id",
    "start_date",
    "start_time",
    "stop_sequence",
]


def build_partition(
    input_path: Path,
    output_path: Path,
    *,
    force: bool = False,
) -> dict[str, object]:
    rt_date = input_path.parent.name.removeprefix("date=")

    if output_path.exists() and not force:
        return {
            "rt_date": rt_date,
            "status": "skipped",
            "input_rows": None,
            "output_rows": None,
            "removed_observations": None,
            "trip_stop_groups": None,
            "distinct_feed_timestamps": None,
            "null_key_rows": None,
            "output_path": str(output_path),
        }

    df = pl.read_parquet(input_path)
    missing = [column for column in KEY_COLUMNS + ["feed_timestamp"] if column not in df.columns]
    if missing:
        raise ValueError(f"{input_path}: required columns missing: {missing}")

    null_key_rows = df.filter(
        pl.any_horizontal([pl.col(column).is_null() for column in KEY_COLUMNS])
    ).height
    if null_key_rows:
        raise ValueError(
            f"{input_path}: {null_key_rows} rows have null trip/stop identity keys; "
            "refusing to silently merge or discard them."
        )

    # Keep the complete row from the latest feed snapshot. Do not forward-fill
    # missing values from older snapshots: null in the latest row remains null.
    # timestamp is a secondary ordering field for deterministic ordering when
    # multiple records share the same feed_timestamp.
    sorted_df = df.sort(
        ["feed_timestamp", "timestamp"] if "timestamp" in df.columns else ["feed_timestamp"],
        maintain_order=True,
    )

    metadata_columns = {
        "feed_timestamp",
        "first_seen_feed_timestamp",
        "last_seen_feed_timestamp",
        "observation_count",
        "distinct_feed_timestamp_count",
    }
    value_columns = [
        column for column in df.columns
        if column not in KEY_COLUMNS and column not in metadata_columns
    ]

    aggregations = [
        pl.col("feed_timestamp").min().alias("first_seen_feed_timestamp"),
        pl.col("feed_timestamp").max().alias("last_seen_feed_timestamp"),
        pl.len().alias("observation_count"),
        pl.col("feed_timestamp").n_unique().alias("distinct_feed_timestamp_count"),
    ]
    aggregations.extend(pl.col(column).last().alias(column) for column in value_columns)

    latest = sorted_df.group_by(KEY_COLUMNS, maintain_order=True).agg(aggregations)

    # Make the selected latest feed timestamp explicit and keep it under the
    # conventional feed_timestamp name as well as last_seen_feed_timestamp.
    latest = latest.with_columns(
        pl.col("last_seen_feed_timestamp").alias("feed_timestamp")
    )

    input_rows = df.height
    output_rows = latest.height
    if output_rows > input_rows:
        raise AssertionError("Latest-state output cannot exceed its input row count.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".tmp.parquet")
    latest.write_parquet(temp_path, compression="zstd")
    temp_path.replace(output_path)

    return {
        "rt_date": rt_date,
        "status": "created",
        "input_rows": input_rows,
        "output_rows": output_rows,
        "removed_observations": input_rows - output_rows,
        "trip_stop_groups": output_rows,
        "distinct_feed_timestamps": int(df["feed_timestamp"].n_unique()),
        "null_key_rows": null_key_rows,
        "output_path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build one latest GTFS-RT state row per trip instance and stop."
    )
    parser.add_argument("--date", help="Process one RT date (YYYY-MM-DD).")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild outputs even if the destination already exists.",
    )
    args = parser.parse_args()

    paths = sorted(INPUT_DIR.glob("date=*/data.parquet"))
    if args.date:
        paths = [path for path in paths if path.parent.name == f"date={args.date}"]
    if not paths:
        raise SystemExit(f"No input partitions found under {INPUT_DIR}")

    summaries = []
    for input_path in paths:
        rt_date = input_path.parent.name.removeprefix("date=")
        output_path = OUTPUT_DIR / f"date={rt_date}" / "data.parquet"
        result = build_partition(input_path, output_path, force=args.force)
        summaries.append(result)
        print(
            f"{result['status'].upper()}: {rt_date} "
            f"input={result['input_rows']} output={result['output_rows']}"
        )

    report = pl.DataFrame(summaries)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.write_csv(REPORT_PATH)

    print("\n===== BUILD SUMMARY =====")
    print(report)
    print(f"\nSaved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
