from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


DEFAULT_INPUT = Path("data/analytics/latest_stop_state/trip_updates")
DEFAULT_OUTPUT = Path("data/analytics/metrics/period")
DELAY = "rt_departure_minus_schedule_seconds"


def aggregate(df: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    return (
        df.group_by(keys)
        .agg(
            pl.len().alias("trip_stop_state_count"),
            pl.col(DELAY).count().alias("delay_sample_count"),
            pl.col(DELAY).mean().alias("delay_mean_seconds"),
            pl.col(DELAY).median().alias("delay_median_seconds"),
            pl.col(DELAY).quantile(0.90).alias("delay_p90_seconds"),
            (pl.col(DELAY).abs() <= 300).cast(pl.Float64).mean()
                .alias("on_time_rate_5min"),
            (pl.col(DELAY) < -300).cast(pl.Float64).mean()
                .alias("early_rate_5min"),
            (pl.col(DELAY) > 300).cast(pl.Float64).mean()
                .alias("late_rate_5min"),
        )
        .sort(keys)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build full-period delay metrics from latest stop states."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    files = sorted(args.input_root.glob("date=*/data.parquet"))
    if not files:
        raise SystemExit(f"No partitions found: {args.input_root}")

    targets = {
        "stop_delay": args.output_root / "stop_delay.parquet",
        "route_delay": args.output_root / "route_delay.parquet",
        "timeband_delay": args.output_root / "timeband_delay.parquet",
        "overall_quality": args.output_root / "overall_quality.parquet",
    }
    existing = [p for p in targets.values() if p.exists()]
    if existing and not args.force:
        raise SystemExit(
            "Output already exists. Use --force to rebuild: "
            + ", ".join(str(p) for p in existing)
        )

    df = pl.concat([pl.read_parquet(p) for p in files], how="diagonal")
    required = {
        "service_date", "static_route_id", "static_direction_id",
        "static_stop_id", "scheduled_departure_seconds",
        "service_calendar_active", "static_stop_time_matched", DELAY,
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    eligible = df.filter(
        pl.col("service_calendar_active").fill_null(False)
        & pl.col("static_stop_time_matched").fill_null(False)
        & pl.col("static_route_id").is_not_null()
        & pl.col("static_stop_id").is_not_null()
        & pl.col("scheduled_departure_seconds").is_not_null()
    ).with_columns(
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

    stop = aggregate(
        eligible,
        ["static_route_id", "static_direction_id", "static_stop_id"],
    )
    route = aggregate(
        eligible,
        ["static_route_id", "static_direction_id"],
    )
    timeband = aggregate(
        eligible,
        ["static_route_id", "static_direction_id", "time_band"],
    )

    # Overall coverage is calculated from the same eligibility population.
    quality = pl.DataFrame({
        "period_start": [str(df["service_date"].min())],
        "period_end": [str(df["service_date"].max())],
        "input_partitions": [len(files)],
        "input_rows": [df.height],
        "eligible_rows": [eligible.height],
        "delay_sample_count": [eligible[DELAY].count()],
        "missing_delay_rows": [eligible.height - eligible[DELAY].count()],
        "excluded_rows": [df.height - eligible.height],
    })

    args.output_root.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("stop_delay", stop),
        ("route_delay", route),
        ("timeband_delay", timeband),
        ("overall_quality", quality),
    ]:
        frame.write_parquet(targets[name], compression="zstd")
        print(f"{targets[name]}: {frame.height:,} rows")

    print("\nPeriod quality:")
    print(quality)


if __name__ == "__main__":
    main()
