from pathlib import Path
import polars as pl

path = Path(
    "data/analytics/ml/label_audit/transition_followup_match.parquet"
)

df = pl.read_parquet(path)

df = df.with_columns([
    (
        pl.col("last_departure") - pl.col("candidate_departure")
    ).dt.total_seconds().alias("last_vs_candidate_seconds"),

    (
        pl.col("last_feed_timestamp") - pl.col("last_departure")
    ).dt.total_seconds().alias("last_feed_minus_departure_seconds"),

    (
        pl.col("last_feed_timestamp")
        - pl.col("candidate_departure")
    ).dt.total_seconds().alias("candidate_age_at_last_feed_seconds"),
])

print("\n=== Overall ===")
print(
    df.select([
        pl.len().alias("instances"),
        pl.col("last_vs_candidate_seconds").median().alias(
            "last_vs_candidate_median"
        ),
        pl.col("last_vs_candidate_seconds").quantile(0.10).alias(
            "last_vs_candidate_p10"
        ),
        pl.col("last_vs_candidate_seconds").quantile(0.90).alias(
            "last_vs_candidate_p90"
        ),
    ])
)

print("\n=== Last departure time status ===")
print(
    df.with_columns(
        pl.when(pl.col("last_departure").is_null())
        .then(pl.lit("missing"))
        .when(pl.col("last_feed_minus_departure_seconds") >= 0)
        .then(pl.lit("past_or_now"))
        .otherwise(pl.lit("future"))
        .alias("last_departure_status")
    )
    .group_by("last_departure_status")
    .len()
    .sort("last_departure_status")
)

print("\n=== Change magnitude ===")
print(
    df.group_by("all_followups_same", "has_changed")
    .agg([
        pl.len().alias("instances"),
        pl.col("last_vs_candidate_seconds").median().alias(
            "last_change_median_seconds"
        ),
        pl.col("last_vs_candidate_seconds").mean().alias(
            "last_change_mean_seconds"
        ),
    ])
)

print("\n=== Changed samples ===")
print(
    df.filter(pl.col("has_changed"))
    .select([
        "service_date",
        "trip_id",
        "stop_id",
        "followup_count",
        "candidate_departure",
        "last_departure",
        "last_feed_timestamp",
        "last_vs_candidate_seconds",
        "last_feed_minus_departure_seconds",
    ])
    .sample(n=min(20, df.filter(pl.col("has_changed")).height), seed=42)
)

out = Path(
    "data/analytics/ml/label_audit/transition_time_changes.parquet"
)
df.write_parquet(out)
print(f"\nSaved: {out}")
