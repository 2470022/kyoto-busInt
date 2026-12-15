import polars as pl

path = "data/analytics/ml/label_audit/departure_transition_candidates.parquet"
df = pl.read_parquet(path)

print("Rows:", df.height)

derived = df.with_columns([
    (
        pl.col("feed_timestamp") - pl.col("rt_departure_datetime")
    ).dt.total_seconds().alias("transition_lag_seconds"),

    (
        pl.col("previous_rt_departure_datetime")
        - pl.col("previous_feed_timestamp")
    ).dt.total_seconds().alias("previous_prediction_lead_seconds"),

    (
        pl.col("rt_departure_datetime")
        - pl.col("previous_rt_departure_datetime")
    ).dt.total_seconds().alias("departure_prediction_change_seconds"),

    (
        pl.col("feed_timestamp") - pl.col("previous_feed_timestamp")
    ).dt.total_seconds().alias("snapshot_interval_seconds"),

    (
        pl.col("rt_departure_minus_schedule_seconds")
        - pl.col("previous_reported_delay_seconds")
    ).alias("delay_change_seconds"),
])

metrics = [
    "transition_lag_seconds",
    "previous_prediction_lead_seconds",
    "departure_prediction_change_seconds",
    "snapshot_interval_seconds",
    "delay_change_seconds",
]

print("\n=== Median ===")
print(
    derived.select([
        pl.col(c).median().alias(c)
        for c in metrics
    ])
)

print("\n=== P10 / P90 ===")
print(
    derived.select([
        pl.col(c).quantile(0.10).alias(f"{c}_p10")
        for c in metrics
    ] + [
        pl.col(c).quantile(0.90).alias(f"{c}_p90")
        for c in metrics
    ])
)

print("\n=== Sample transitions ===")
sample_cols = [
    "service_date",
    "trip_id",
    "stop_id",
    "stop_sequence_int",
    "previous_feed_timestamp",
    "feed_timestamp",
    "previous_rt_departure_datetime",
    "rt_departure_datetime",
    "previous_prediction_lead_seconds",
    "transition_lag_seconds",
    "previous_reported_delay_seconds",
    "rt_departure_minus_schedule_seconds",
    "delay_change_seconds",
]

print(
    derived
    .select(sample_cols)
    .sample(n=min(30, derived.height), seed=42)
    .sort(["service_date", "trip_id"])
)

out = "data/analytics/ml/label_audit/transition_diagnostics.parquet"
derived.write_parquet(out)
print(f"\nSaved: {out}")
