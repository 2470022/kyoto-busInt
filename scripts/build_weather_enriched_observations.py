#!/usr/bin/env python3
"""Join GTFS-RT stop observations with Open-Meteo archive weather by stop region and hour."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


OBSERVATIONS_ROOT = Path("data/analytics/stop_observations/trip_updates")
MAPPING_PATH = Path("data/analytics/weather/stop_region_mapping.parquet")
WEATHER_ARCHIVE_ROOT = Path("data/external/weather/open_meteo/archive")
OUTPUT_ROOT = Path("data/analytics/weather_enriched_observations/trip_updates")

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "snowfall",
    "weather_code",
    "cloud_cover",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation_probability",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", help="Process one date partition, e.g. 2026-11-19")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output partitions")
    return parser.parse_args()


def load_weather_archive() -> pl.DataFrame:
    files = sorted(WEATHER_ARCHIVE_ROOT.glob("region=*/data.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No archive weather files found under {WEATHER_ARCHIVE_ROOT}/region=*/data.parquet"
        )

    frames = [pl.read_parquet(path) for path in files]
    weather = pl.concat(frames, how="diagonal_relaxed")

    required = {"region_id", "weather_datetime", *WEATHER_COLUMNS}
    missing = required - set(weather.columns)
    if missing:
        raise ValueError(f"Weather archive is missing columns: {sorted(missing)}")

    # Archive currently has precipitation_probability as Null; normalize its type
    # so it can be used consistently with forecast data in later pipelines.
    weather = weather.with_columns(
        pl.col("precipitation_probability").cast(pl.Float64, strict=False)
    )

    duplicate_keys = (
        weather.group_by(["region_id", "weather_datetime"])
        .len()
        .filter(pl.col("len") > 1)
    )
    if duplicate_keys.height:
        raise ValueError(
            "Weather archive has duplicate (region_id, weather_datetime) keys: "
            f"{duplicate_keys.height} duplicates"
        )

    return weather.select(
        "region_id",
        pl.col("weather_datetime").alias("weather_hour"),
        *WEATHER_COLUMNS,
        "mode",
        "retrieved_at",
        "source",
    )


def main() -> None:
    args = parse_args()

    if not MAPPING_PATH.exists():
        raise FileNotFoundError(f"Stop-region mapping not found: {MAPPING_PATH}")

    mapping = pl.read_parquet(MAPPING_PATH).select(
        "stop_id", "region_id", "region_name", "distance_to_region_center_km"
    )
    duplicate_stops = (
        mapping.group_by("stop_id").len().filter(pl.col("len") > 1)
    )
    if duplicate_stops.height:
        raise ValueError(
            f"Stop-region mapping contains {duplicate_stops.height} duplicate stop_id values"
        )

    weather = load_weather_archive()
    observation_files = sorted(OBSERVATIONS_ROOT.glob("date=*/data.parquet"))
    if args.date:
        observation_files = [
            path for path in observation_files
            if path.parent.name == f"date={args.date}"
        ]
    if not observation_files:
        raise FileNotFoundError(
            f"No observation partitions found under {OBSERVATIONS_ROOT}"
            + (f" for date {args.date}" if args.date else "")
        )

    total_rows = 0
    total_unmapped = 0
    total_weather_missing = 0

    for source_path in observation_files:
        date_partition = source_path.parent.name
        output_path = OUTPUT_ROOT / date_partition / "data.parquet"
        if output_path.exists() and not args.overwrite:
            print(f"[SKIP] {output_path} already exists (use --overwrite)")
            continue

        observations = pl.read_parquet(source_path)
        required_obs = {"stop_id", "feed_timestamp"}
        missing_obs = required_obs - set(observations.columns)
        if missing_obs:
            raise ValueError(
                f"{source_path} is missing required columns: {sorted(missing_obs)}"
            )

        # Weather values are hourly. Use the latest hour bucket containing the
        # observation timestamp (e.g. 11:47 -> 11:00), not future weather.
        enriched = (
            observations
            .with_columns(
                pl.col("feed_timestamp")
                .dt.truncate("1h")
                .cast(pl.Datetime(time_unit="us", time_zone="Asia/Tokyo"))
                .alias("weather_hour")
            )
            .join(mapping, on="stop_id", how="left", validate="m:1")
            .join(
                weather,
                on=["region_id", "weather_hour"],
                how="left",
                validate="m:1",
                suffix="_weather",
            )
        )

        unmapped = enriched.filter(pl.col("region_id").is_null()).height
        weather_missing = enriched.filter(
            pl.col("region_id").is_not_null()
            & pl.col("temperature_2m").is_null()
        ).height

        output_path.parent.mkdir(parents=True, exist_ok=True)
        enriched.write_parquet(output_path, compression="zstd")

        total_rows += enriched.height
        total_unmapped += unmapped
        total_weather_missing += weather_missing

        print(
            f"[OK] {date_partition}: rows={enriched.height:,}, "
            f"unmapped_stops={unmapped:,}, weather_missing={weather_missing:,} "
            f"-> {output_path}"
        )

    print("\n=== Summary ===")
    print(f"rows_written: {total_rows:,}")
    print(f"unmapped_stop_rows: {total_unmapped:,}")
    print(f"weather_missing_rows: {total_weather_missing:,}")
    print(f"output: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
