from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


INPUT_ROOT = Path("data/analytics/latest_stop_state/trip_updates")
OUTPUT_ROOT = Path("data/analytics/metrics")
REPORT_PATH = Path("reports/metrics_quality_summary.csv")

KEY_COLUMNS = [
    "service_date",
    "static_route_id",
    "static_direction_id",
    "static_stop_id",
]

DELAY_COLUMN = "rt_departure_minus_schedule_seconds"


def build_group_metrics(df: pl.DataFrame, group_columns: list[str]) -> pl.DataFrame:
    """Aggregate eligible latest stop states; null delays remain in coverage counts."""
    if df.is_empty():
        schema = {name: df.schema[name] for name in group_columns}
        schema.update({
            "trip_stop_state_count": pl.UInt32,
            "delay_sample_count": pl.UInt32,
            "delay_mean_seconds": pl.Float64,
            "delay_median_seconds": pl.Float64,
            "delay_p90_seconds": pl.Float64,
            "on_time_rate_5min": pl.Float64,
            "early_rate_5min": pl.Float64,
            "late_rate_5min": pl.Float64,
        })
        return pl.DataFrame(schema=schema)

    return (
        df.group_by(group_columns)
        .agg(
            pl.len().alias("trip_stop_state_count"),
            pl.col(DELAY_COLUMN).count().alias("delay_sample_count"),
            pl.col(DELAY_COLUMN).mean().alias("delay_mean_seconds"),
            pl.col(DELAY_COLUMN).median().alias("delay_median_seconds"),
            pl.col(DELAY_COLUMN).quantile(0.90).alias("delay_p90_seconds"),
            (pl.col(DELAY_COLUMN).abs() <= 300)
                .cast(pl.Float64).mean().alias("on_time_rate_5min"),
            (pl.col(DELAY_COLUMN) < -300)
                .cast(pl.Float64).mean().alias("early_rate_5min"),
            (pl.col(DELAY_COLUMN) > 300)
                .cast(pl.Float64).mean().alias("late_rate_5min"),
        )
        .sort(group_columns)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build daily stop, route, and time-band delay metrics."
    )
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    input_files = sorted(args.input_root.glob("date=*/data.parquet"))
    if not input_files:
        raise SystemExit(f"No input partitions found under {args.input_root}")

    report_rows: list[dict[str, object]] = []
    for input_path in input_files:
        date_partition = input_path.parent.name
        date_value = date_partition.removeprefix("date=")
        targets = {
            "stop_delay": args.output_root / "stop_delay" / date_partition / "data.parquet",
            "route_delay": args.output_root / "route_delay" / date_partition / "data.parquet",
            "timeband_delay": args.output_root / "timeband_delay" / date_partition / "data.parquet",
        }

        if all(path.exists() for path in targets.values()) and not args.force:
            report_rows.append({
                "date": date_value, "status": "skipped",
                "input_rows": None, "eligible_rows": None,
                "stop_groups": None, "route_groups": None,
                "timeband_groups": None,
            })
            continue

        df = pl.read_parquet(input_path)
        required = {
            "service_date", "static_route_id", "static_direction_id",
            "static_stop_id", "scheduled_departure_seconds",
            "service_calendar_active", "static_stop_time_matched",
            "trip_id", DELAY_COLUMN,
        }
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"{input_path}: missing required columns: {missing}")

        # Restrict schedule-relative metrics to known active service and a
        # successful trip/stop-time match. Keep the source table unchanged.
        eligible = df.filter(
            pl.col("service_calendar_active").fill_null(False)
            & pl.col("static_stop_time_matched").fill_null(False)
            & pl.col("static_route_id").is_not_null()
            & pl.col("static_stop_id").is_not_null()
            & pl.col("scheduled_departure_seconds").is_not_null()
        )

        # GTFS times can exceed 24:00:00. Convert to wall-clock hour for
        # time-of-day grouping while retaining the original service date.
        eligible = eligible.with_columns(
            ((pl.col("scheduled_departure_seconds") % 86400) // 3600)
            .cast(pl.Int8).alias("scheduled_hour")
        ).with_columns(
            pl.when(pl.col("scheduled_hour").is_between(5, 8))
              .then(pl.lit("05-09"))
              .when(pl.col("scheduled_hour").is_between(9, 11))
              .then(pl.lit("09-12"))
              .when(pl.col("scheduled_hour").is_between(12, 16))
              .then(pl.lit("12-17"))
              .when(pl.col("scheduled_hour").is_between(17, 19))
              .then(pl.lit("17-20"))
              .otherwise(pl.lit("other"))
              .alias("time_band")
        )

        # Only delay-bearing records contribute to delay statistics. The
        # output count is therefore explicit rather than implying full coverage.
        stop_groups = ["service_date", "static_route_id", "static_direction_id", "static_stop_id"]
        route_groups = ["service_date", "static_route_id", "static_direction_id"]
        time_groups = ["service_date", "static_route_id", "static_direction_id", "time_band"]

        outputs = {
            "stop_delay": build_group_metrics(eligible, stop_groups),
            "route_delay": build_group_metrics(eligible, route_groups),
            "timeband_delay": build_group_metrics(eligible, time_groups),
        }

        for name, output in outputs.items():
            target = targets[name]
            target.parent.mkdir(parents=True, exist_ok=True)
            output.write_parquet(target, compression="zstd")

        report_rows.append({
            "date": date_value,
            "status": "created",
            "input_rows": df.height,
            "eligible_rows": eligible.height,
            "stop_groups": outputs["stop_delay"].height,
            "route_groups": outputs["route_delay"].height,
            "timeband_groups": outputs["timeband_delay"].height,
        })
        print(
            f"{date_value}: eligible={eligible.height:,}, "
            f"stop={outputs['stop_delay'].height:,}, "
            f"route={outputs['route_delay'].height:,}, "
            f"timeband={outputs['timeband_delay'].height:,}"
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(report_rows).write_csv(args.report)
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
