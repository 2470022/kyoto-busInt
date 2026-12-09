from pathlib import Path

import polars as pl

BASE = Path("data/analytics/stop_observations/trip_updates")

paths = sorted(BASE.glob("date=*/data.parquet"))

if not paths:
    raise FileNotFoundError(f"No parquet files found: {BASE}")

columns = [
    "file_date",
    "trip_id",
    "service_date",
    "start_date",
    "route_id",
    "stop_id",
    "stop_sequence_int",
    "feed_timestamp",
    "timestamp",
    "has_rt_arrival_event",
    "has_rt_departure_event",
    "rt_arrival_datetime",
    "rt_departure_datetime",
    "rt_arrival_minus_schedule_seconds",
    "rt_departure_minus_schedule_seconds",
    "static_trip_matched",
    "static_stop_time_matched",
    "service_calendar_active",
]

lf = pl.scan_parquet(
    [str(p) for p in paths]
).select(columns)

print("=== INPUT ===")
print("Partitions:", len(paths))
print("Rows:", lf.select(pl.len()).collect().item())

print("\n=== EVENT COUNTS ===")
event_counts = lf.select(
    pl.len().alias("rows"),
    pl.col("has_rt_arrival_event").sum().alias("arrival_event_rows"),
    pl.col("has_rt_departure_event").sum().alias("departure_event_rows"),
    pl.col("rt_arrival_minus_schedule_seconds")
      .is_not_null().sum().alias("arrival_delay_rows"),
    pl.col("rt_departure_minus_schedule_seconds")
      .is_not_null().sum().alias("departure_delay_rows"),
    pl.col("static_trip_matched").sum().alias("static_trip_matched_rows"),
    pl.col("static_stop_time_matched").sum().alias("static_stop_matched_rows"),
    pl.col("service_calendar_active").sum().alias("calendar_active_rows"),
).collect()

print(event_counts)

print("\n=== ARRIVAL TIME RELATION TO FEED TIME ===")
arrival = (
    lf.filter(
        pl.col("has_rt_arrival_event")
        & pl.col("rt_arrival_datetime").is_not_null()
        & pl.col("feed_timestamp").is_not_null()
    )
    .select(
        (pl.col("rt_arrival_datetime") <= pl.col("feed_timestamp"))
        .sum().alias("arrival_not_after_feed"),
        (pl.col("rt_arrival_datetime") > pl.col("feed_timestamp"))
        .sum().alias("arrival_after_feed"),
        pl.len().alias("arrival_rows_with_both_times"),
    )
    .collect()
)
print(arrival)

print("\n=== DEPARTURE TIME RELATION TO FEED TIME ===")
departure = (
    lf.filter(
        pl.col("has_rt_departure_event")
        & pl.col("rt_departure_datetime").is_not_null()
        & pl.col("feed_timestamp").is_not_null()
    )
    .select(
        (pl.col("rt_departure_datetime") <= pl.col("feed_timestamp"))
        .sum().alias("departure_not_after_feed"),
        (pl.col("rt_departure_datetime") > pl.col("feed_timestamp"))
        .sum().alias("departure_after_feed"),
        pl.len().alias("departure_rows_with_both_times"),
    )
    .collect()
)
print(departure)

print("\n=== SAMPLE ARRIVAL EVENTS ===")
sample = (
    lf.filter(
        pl.col("has_rt_arrival_event")
        & pl.col("rt_arrival_datetime").is_not_null()
    )
    .select([
        "file_date",
        "trip_id",
        "stop_id",
        "stop_sequence_int",
        "feed_timestamp",
        "rt_arrival_datetime",
        "rt_arrival_minus_schedule_seconds",
    ])
    .head(15)
    .collect()
)
print(sample)

print("\n=== SAMPLE DEPARTURE EVENTS ===")
sample = (
    lf.filter(
        pl.col("has_rt_departure_event")
        & pl.col("rt_departure_datetime").is_not_null()
    )
    .select([
        "file_date",
        "trip_id",
        "stop_id",
        "stop_sequence_int",
        "feed_timestamp",
        "rt_departure_datetime",
        "rt_departure_minus_schedule_seconds",
    ])
    .head(15)
    .collect()
)
print(sample)
