"""GTFS-RT daily normalization against assigned GTFS Static snapshots."""

from __future__ import annotations

from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import re

import polars as pl


RT_DATASETS = ("trip_updates", "vehicle_positions")


def _read_static_table(zf: ZipFile, name: str) -> pl.DataFrame:
    member = f"{name}.txt"
    if member not in zf.namelist():
        raise FileNotFoundError(f"{member} is missing in {zf.filename}")
    return pl.read_csv(
        BytesIO(zf.read(member)),
        infer_schema_length=0,
        null_values=[""],
        try_parse_dates=False,
    )


def find_static_zip(static_dir: Path, static_date: str) -> Path:
    """Find the unique ZIP whose filename contains YYYYMMDD."""
    token = static_date.replace("-", "")
    matches = sorted(static_dir.glob(f"*{token}*.zip"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one Static ZIP for {static_date}; found: "
            f"{[p.name for p in matches]}"
        )
    return matches[0]


def load_static(static_zip: Path) -> dict[str, pl.DataFrame]:
    with ZipFile(static_zip) as zf:
        return {
            "trips": _read_static_table(zf, "trips").select(
                "trip_id", "route_id", "service_id", "trip_headsign",
                "direction_id", "block_id", "shape_id", "jp_trip_desc",
                "jp_pattern_id",
            ),
            "routes": _read_static_table(zf, "routes").select(
                "route_id", "route_short_name", "route_long_name",
                "route_type", "route_color", "route_text_color",
            ),
            "stop_times": _read_static_table(zf, "stop_times").select(
                "trip_id", "stop_sequence", "stop_id", "arrival_time",
                "departure_time", "stop_headsign", "pickup_type",
                "drop_off_type", "timepoint",
            ),
            "stops": _read_static_table(zf, "stops").select(
                "stop_id", "stop_name", "stop_lat", "stop_lon",
                "location_type", "parent_station", "wheelchair_boarding",
            ),
        }


def _normalize_datetime_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """Normalize timezone-aware datetimes to Asia/Tokyo, preserving nulls."""
    expressions = []
    for name, dtype in frame.schema.items():
        if isinstance(dtype, pl.Datetime):
            if dtype.time_zone:
                expressions.append(
                    pl.col(name).dt.convert_time_zone("Asia/Tokyo").alias(name)
                )
            else:
                expressions.append(
                    pl.col(name).dt.replace_time_zone("Asia/Tokyo").alias(name)
                )
    return frame.with_columns(expressions) if expressions else frame


def _stringify_join_keys(frame: pl.DataFrame) -> pl.DataFrame:
    expressions = []
    for name in ("trip_id", "route_id", "stop_id", "stop_sequence",
                 "current_stop_sequence"):
        if name in frame.columns:
            expressions.append(pl.col(name).cast(pl.String).str.strip_chars().alias(name))
    return frame.with_columns(expressions) if expressions else frame


def normalize_frame(
    frame: pl.DataFrame,
    dataset: str,
    static: dict[str, pl.DataFrame],
    rt_date: str,
    static_date: str,
) -> tuple[pl.DataFrame, dict[str, int | float | str]]:
    frame = _normalize_datetime_columns(_stringify_join_keys(frame))
    original_rows = frame.height

    trips = static["trips"].rename({
        "route_id": "static_route_id",
        "direction_id": "static_direction_id",
        "service_id": "static_service_id",
        "trip_headsign": "static_trip_headsign",
        "block_id": "static_block_id",
        "shape_id": "static_shape_id",
        "jp_trip_desc": "static_trip_desc",
        "jp_pattern_id": "static_pattern_id",
    })
    result = frame.join(trips, on="trip_id", how="left")

    result = result.with_columns([
        pl.lit(rt_date).alias("rt_date"),
        pl.lit(static_date).alias("static_date"),
        pl.col("trip_id").is_not_null().alias("has_trip_id"),
        pl.col("static_service_id").is_not_null().alias("static_trip_matched"),
        (
            pl.col("route_id").cast(pl.String)
            == pl.col("static_route_id").cast(pl.String)
        ).fill_null(False).alias("rt_static_route_id_match"),
    ])

    if dataset == "trip_updates":
        # stop_sequence is cast to string on both sides to avoid schema drift.
        stop_times = static["stop_times"].with_columns(
            pl.col("stop_sequence").cast(pl.String).str.strip_chars()
        ).rename({
            "stop_id": "static_stop_id",
            "arrival_time": "static_arrival_time",
            "departure_time": "static_departure_time",
            "stop_headsign": "static_stop_headsign",
            "pickup_type": "static_pickup_type",
            "drop_off_type": "static_drop_off_type",
            "timepoint": "static_timepoint",
        })
        result = result.join(
            stop_times,
            on=["trip_id", "stop_sequence"],
            how="left",
        )
        result = result.with_columns(
            (pl.col("stop_id") == pl.col("static_stop_id"))
            .fill_null(False)
            .alias("rt_static_stop_id_match")
        )
    elif dataset == "vehicle_positions":
        stops = static["stops"].rename({
            "stop_id": "static_stop_id",
            "stop_name": "static_stop_name",
            "stop_lat": "static_stop_lat",
            "stop_lon": "static_stop_lon",
            "location_type": "static_location_type",
            "parent_station": "static_parent_station",
            "wheelchair_boarding": "static_wheelchair_boarding",
        })
        result = result.join(stops, left_on="stop_id", right_on="static_stop_id", how="left")
        result = result.with_columns(
            pl.col("static_stop_name").is_not_null().alias("static_stop_matched")
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    matched_trip = int(result.get_column("static_trip_matched").sum())
    quality: dict[str, int | float | str] = {
        "rt_date": rt_date,
        "static_date": static_date,
        "dataset": dataset,
        "input_rows": original_rows,
        "output_rows": result.height,
        "static_trip_matched_rows": matched_trip,
        "static_trip_match_rate": matched_trip / original_rows if original_rows else 0.0,
        "rt_static_route_id_match_rows": int(result.get_column("rt_static_route_id_match").sum()),
        "rt_static_route_id_match_rate": (
            float(result.get_column("rt_static_route_id_match").sum()) / matched_trip
            if matched_trip else 0.0
        ),
    }
    if dataset == "trip_updates":
        stop_matched = int(result.get_column("static_stop_id").is_not_null().sum())
        quality["static_stop_time_matched_rows"] = stop_matched
        quality["static_stop_time_match_rate"] = (
            stop_matched / original_rows if original_rows else 0.0
        )
        quality["rt_static_stop_id_match_rows"] = int(
            result.get_column("rt_static_stop_id_match").sum()
        )
    else:
        quality["static_stop_matched_rows"] = int(
            result.get_column("static_stop_matched").sum()
        )
    return result, quality


def load_assignment(path: Path) -> dict[str, str]:
    assignment = pl.read_csv(path, infer_schema_length=0)
    required = {"rt_date", "static_date"}
    missing = required - set(assignment.columns)
    if missing:
        raise ValueError(f"Assignment CSV missing columns: {sorted(missing)}")
    if assignment.get_column("rt_date").n_unique() != assignment.height:
        raise ValueError("Duplicate rt_date rows in static_assignment.csv")
    return dict(zip(
        assignment.get_column("rt_date").to_list(),
        assignment.get_column("static_date").to_list(),
    ))
