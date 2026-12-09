from pathlib import Path
import polars as pl

ROOT = Path("data/analytics/stop_observations/trip_updates")
paths = sorted(ROOT.glob("date=*/data.parquet"))

lf = pl.scan_parquet([str(p) for p in paths])

df = (
    lf.filter(
        pl.col("rt_departure_datetime").is_not_null()
        & pl.col("feed_timestamp").is_not_null()
        & (pl.col("rt_departure_datetime") <= pl.col("feed_timestamp"))
        & pl.col("rt_departure_minus_schedule_seconds").is_not_null()
    )
    .select([
        "file_date",
        "trip_id",
        "service_date",
        "start_date",
        "stop_id",
        "stop_sequence_int",
        "feed_timestamp",
        "rt_departure_datetime",
        "rt_departure_minus_schedule_seconds",
        "scheduled_departure_datetime",
        "static_stop_time_matched",
        "service_calendar_active",
    ])
    .collect()
)

print("=== CANDIDATE LABELS ===")
print("rows:", df.height)
print("unique trips:", df.select("trip_id").n_unique())
print("unique stops:", df.select("stop_id").n_unique())

print("\n=== DEPARTURE DELAY DISTRIBUTION ===")
print(
    df.select("rt_departure_minus_schedule_seconds")
    .describe()
)

print("\n=== MATCHING / CALENDAR ===")
print(
    df.group_by([
        "static_stop_time_matched",
        "service_calendar_active",
    ]).len().sort("len", descending=True)
)

print("\n=== SAMPLE ===")
print(
    df.sort("feed_timestamp")
    .head(30)
)

print("\n=== SAVE ===")
out = Path("data/analytics/diagnostics")
out.mkdir(parents=True, exist_ok=True)
df.write_parquet(out / "departure_label_candidates.parquet")
print(out / "departure_label_candidates.parquet")
