from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data/analytics/calendar_enriched/trip_updates"
OUTPUT_DIR = ROOT / "data/analytics/stop_observations/trip_updates"
REPORT_PATH = ROOT / "reports/stop_observations_quality_summary.csv"

REQUIRED_COLUMNS = {
    "rt_date",
    "service_date",
    "feed_timestamp",
    "timestamp",
    "trip_id",
    "stop_sequence",
    "stop_id",
    "static_stop_id",
    "static_arrival_time",
    "static_departure_time",
    "arrival_time",
    "departure_time",
    "arrival_delay",
    "departure_delay",
    "service_calendar_active",
    "service_calendar_source",
    "source_file_names",
    "source_record_count",
}


def gtfs_time_seconds(column: str) -> pl.Expr:
    """Parse GTFS HH:MM:SS, allowing hours >= 24, into seconds after midnight."""
    value = pl.col(column).cast(pl.String)
    hours = value.str.extract(r"^(\d+):([0-5]\d):([0-5]\d)$", 1).cast(pl.Int64, strict=False)
    minutes = value.str.extract(r"^(\d+):([0-5]\d):([0-5]\d)$", 2).cast(pl.Int64, strict=False)
    seconds = value.str.extract(r"^(\d+):([0-5]\d):([0-5]\d)$", 3).cast(pl.Int64, strict=False)
    return pl.when(hours.is_not_null() & minutes.is_not_null() & seconds.is_not_null()).then(
        hours * 3600 + minutes * 60 + seconds
    ).otherwise(None)


def add_schedule_columns(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        gtfs_time_seconds("static_arrival_time").alias("scheduled_arrival_seconds"),
        gtfs_time_seconds("static_departure_time").alias("scheduled_departure_seconds"),
        pl.col("stop_sequence").cast(pl.Int64, strict=False).alias("stop_sequence_int"),
    )

    service_day_start = (
        pl.col("service_date")
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone("Asia/Tokyo")
    )
    df = df.with_columns(
        (
            service_day_start
            + pl.duration(seconds=pl.col("scheduled_arrival_seconds"))
        ).alias("scheduled_arrival_datetime"),
        (
            service_day_start
            + pl.duration(seconds=pl.col("scheduled_departure_seconds"))
        ).alias("scheduled_departure_datetime"),
        pl.col("arrival_time").cast(pl.Datetime("us", "Asia/Tokyo"), strict=False).alias("rt_arrival_datetime"),
        pl.col("departure_time").cast(pl.Datetime("us", "Asia/Tokyo"), strict=False).alias("rt_departure_datetime"),
    )

    df = df.with_columns(
        (
            pl.col("rt_arrival_datetime") - pl.col("scheduled_arrival_datetime")
        ).dt.total_seconds().alias("rt_arrival_minus_schedule_seconds"),
        (
            pl.col("rt_departure_datetime") - pl.col("scheduled_departure_datetime")
        ).dt.total_seconds().alias("rt_departure_minus_schedule_seconds"),
        pl.col("static_stop_id").is_not_null().alias("static_stop_time_matched"),
        pl.col("rt_arrival_datetime").is_not_null().alias("has_rt_arrival_event"),
        pl.col("rt_departure_datetime").is_not_null().alias("has_rt_departure_event"),
    )
    return df


def build_partition(rt_date: str, input_path: Path, output_path: Path, force: bool) -> dict:
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        return summarize(existing, rt_date, "skipped", None, output_path)

    source = pl.read_parquet(input_path)
    missing = REQUIRED_COLUMNS - set(source.columns)
    if missing:
        raise ValueError(f"{input_path}: required columns missing: {sorted(missing)}")

    result = add_schedule_columns(source)
    if result.height != source.height:
        raise AssertionError(f"Row count changed for {rt_date}: {source.height} -> {result.height}")

    # Every deduplicated observation remains a separate row. In particular,
    # feed_timestamp is deliberately not used as a grouping key here.

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".tmp.parquet")
    result.write_parquet(temp_path, compression="zstd")
    temp_path.replace(output_path)
    return summarize(result, rt_date, "created", source.height, output_path)


def summarize(df: pl.DataFrame, rt_date: str, status: str, input_rows: int | None, output_path: Path) -> dict:
    return {
        "rt_date": rt_date,
        "dataset": "trip_updates",
        "status": status,
        "input_rows": input_rows,
        "output_rows": df.height,
        "static_stop_time_matched_rows": df.filter(pl.col("static_stop_time_matched")).height,
        "scheduled_arrival_available_rows": df.filter(pl.col("scheduled_arrival_datetime").is_not_null()).height,
        "scheduled_departure_available_rows": df.filter(pl.col("scheduled_departure_datetime").is_not_null()).height,
        "rt_arrival_event_rows": df.filter(pl.col("has_rt_arrival_event")).height,
        "rt_departure_event_rows": df.filter(pl.col("has_rt_departure_event")).height,
        "arrival_delay_available_rows": df.filter(pl.col("arrival_delay").is_not_null()).height,
        "departure_delay_available_rows": df.filter(pl.col("departure_delay").is_not_null()).height,
        "calendar_active_rows": df.filter(pl.col("service_calendar_active") == True).height,
        "calendar_inactive_rows": df.filter(pl.col("service_calendar_active") == False).height,
        "calendar_unknown_rows": df.filter(pl.col("service_calendar_active").is_null()).height,
        "output_path": str(output_path.relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stop-level GTFS-RT observation partitions.")
    parser.add_argument("--date", help="Process one RT date (YYYY-MM-DD).")
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    paths = sorted(INPUT_DIR.glob("date=*/data.parquet"))
    if args.date:
        paths = [path for path in paths if path.parent.name == f"date={args.date}"]
        if not paths:
            raise FileNotFoundError(f"No Trip Updates calendar-enriched partition for {args.date}")

    summaries = []
    for input_path in paths:
        rt_date = input_path.parent.name.removeprefix("date=")
        output_path = OUTPUT_DIR / f"date={rt_date}" / "data.parquet"
        print(f"Processing: trip_updates / date={rt_date}")
        summary = build_partition(rt_date, input_path, output_path, args.force)
        summaries.append(summary)
        print(
            f"  status={summary['status']}, rows={summary['output_rows']:,}, "
            f"static_stop_match={summary['static_stop_time_matched_rows']:,}, "
            f"RT departure events={summary['rt_departure_event_rows']:,}"
        )

    if not summaries:
        raise RuntimeError(f"No input partitions found under {INPUT_DIR}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(summaries).write_csv(REPORT_PATH)
    print(f"\nSaved report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
