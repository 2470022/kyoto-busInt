#!/usr/bin/env python3
"""Fetch hourly Open-Meteo weather for the five Kyoto bus regions.

No API key is required. Archive data and forecast snapshots are stored separately.
Forecast snapshots are immutable so that later evaluation can use only forecasts
that would have been available at prediction time.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import polars as pl

JST = ZoneInfo("Asia/Tokyo")
ROOT = Path(__file__).resolve().parents[1]
REGIONS_FILE = ROOT / "config" / "weather_regions.json"
OUT_ROOT = ROOT / "data" / "external" / "weather" / "open_meteo"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

COMMON_VARS = [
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
FORECAST_VARS = COMMON_VARS + ["precipitation_probability"]


def request_json(url: str, params: dict, retries: int = 3) -> dict:
    full_url = f"{url}?{urlencode(params)}"
    last_error = None
    for attempt in range(retries):
        try:
            req = Request(
                full_url,
                headers={"User-Agent": "kyoto-busInt-weather-collector/1.0"},
            )
            with urlopen(req, timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Open-Meteo request failed: {last_error}") from last_error


def to_weather_frame(payload: dict, region_id: str, region: dict,
                     mode: str, retrieved_at: datetime) -> pl.DataFrame:
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise ValueError(f"Unexpected Open-Meteo response for {region_id}: no hourly data")

    times = hourly["time"]
    rows = []
    for i, time_text in enumerate(times):
        # Open-Meteo returns local wall-clock time when timezone=Asia/Tokyo.
        dt = datetime.fromisoformat(time_text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=JST)
        row = {
            "region_id": region_id,
            "region_name": region["name_ja"],
            "latitude": float(region["latitude"]),
            "longitude": float(region["longitude"]),
            "weather_datetime": dt,
            "mode": mode,
            "retrieved_at": retrieved_at,
            "temperature_2m": value_at(hourly, "temperature_2m", i),
            "relative_humidity_2m": value_at(hourly, "relative_humidity_2m", i),
            "precipitation": value_at(hourly, "precipitation", i),
            "rain": value_at(hourly, "rain", i),
            "snowfall": value_at(hourly, "snowfall", i),
            "weather_code": value_at(hourly, "weather_code", i),
            "cloud_cover": value_at(hourly, "cloud_cover", i),
            "wind_speed_10m": value_at(hourly, "wind_speed_10m", i),
            "wind_gusts_10m": value_at(hourly, "wind_gusts_10m", i),
            "precipitation_probability": value_at(hourly, "precipitation_probability", i),
            "temperature_unit": payload.get("hourly_units", {}).get("temperature_2m"),
            "precipitation_unit": payload.get("hourly_units", {}).get("precipitation"),
            "wind_speed_unit": payload.get("hourly_units", {}).get("wind_speed_10m"),
            "timezone": payload.get("timezone", "Asia/Tokyo"),
            "source": "Open-Meteo",
        }
        rows.append(row)

    return pl.DataFrame(rows).with_columns(
        pl.col("weather_datetime").cast(pl.Datetime(time_unit="us", time_zone="Asia/Tokyo")),
        pl.col("retrieved_at").cast(pl.Datetime(time_unit="us", time_zone="Asia/Tokyo")),
    )


def value_at(hourly: dict, key: str, index: int):
    values = hourly.get(key)
    return values[index] if values is not None and index < len(values) else None


def fetch_region(region_id: str, region: dict, mode: str,
                 start_date: str | None, end_date: str | None,
                 snapshot_id: str) -> Path:
    retrieved_at = datetime.now(JST)
    if mode == "archive":
        if not start_date or not end_date:
            raise ValueError("archive mode requires --start-date and --end-date")
        url = ARCHIVE_URL
        params = {
            "latitude": region["latitude"],
            "longitude": region["longitude"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(COMMON_VARS),
            "timezone": "Asia/Tokyo",
            "wind_speed_unit": "kmh",
        }
    else:
        url = FORECAST_URL
        params = {
            "latitude": region["latitude"],
            "longitude": region["longitude"],
            "forecast_days": 16,
            "hourly": ",".join(FORECAST_VARS),
            "timezone": "Asia/Tokyo",
            "wind_speed_unit": "kmh",
        }

    payload = request_json(url, params)
    frame = to_weather_frame(payload, region_id, region, mode, retrieved_at)

    if mode == "archive":
        out_dir = OUT_ROOT / "archive" / f"region={region_id}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "data.parquet"
        if out_file.exists():
            old = pl.read_parquet(out_file)
            frame = pl.concat([old, frame], how="diagonal_relaxed")
            frame = frame.unique(
                subset=["region_id", "weather_datetime", "mode"],
                keep="last",
            ).sort("weather_datetime")
        frame.write_parquet(out_file, compression="zstd")
    else:
        # Keep each forecast run as a separate vintage; do not overwrite it.
        out_dir = (
            OUT_ROOT / "forecast"
            / f"retrieved_at={snapshot_id}"
            / f"region={region_id}"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "data.parquet"
        frame.write_parquet(out_file, compression="zstd")

    print(f"[{mode}] {region_id}: {frame.height:,} rows -> {out_file}")
    return out_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["archive", "forecast", "both"], default="both")
    parser.add_argument("--start-date", help="Archive start date YYYY-MM-DD")
    parser.add_argument("--end-date", help="Archive end date YYYY-MM-DD")
    parser.add_argument("--regions", nargs="*", help="Region IDs; default is all five")
    args = parser.parse_args()

    regions = json.loads(REGIONS_FILE.read_text(encoding="utf-8"))
    selected = args.regions or list(regions)
    unknown = sorted(set(selected) - set(regions))
    if unknown:
        parser.error(f"Unknown region IDs: {unknown}")

    snapshot_id = datetime.now(JST).strftime("%Y%m%dT%H%M%S%z")
    modes = ["archive", "forecast"] if args.mode == "both" else [args.mode]

    for mode in modes:
        if mode == "archive" and (not args.start_date or not args.end_date):
            if args.mode == "both":
                print("Skip archive: specify --start-date and --end-date to fetch it.")
                continue
            parser.error("archive mode requires --start-date and --end-date")
        for region_id in selected:
            fetch_region(
                region_id, regions[region_id], mode,
                args.start_date, args.end_date, snapshot_id,
            )


if __name__ == "__main__":
    main()
