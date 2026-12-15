from pathlib import Path

import polars as pl

ROOT = Path("data/analytics")
CANDIDATE_PATH = (
    ROOT / "ml/label_audit/departure_transition_candidates.parquet"
)
OBSERVATION_ROOT = ROOT / "weather_enriched_observations/trip_updates"

KEYS = [
    "service_date",
    "start_date",
    "start_time",
    "trip_id",
    "stop_id",
    "stop_sequence_int",
]

candidates = pl.read_parquet(CANDIDATE_PATH)

results = []

for partition_date in sorted(candidates["partition_date"].unique().to_list()):
    candidate_day = candidates.filter(
        pl.col("partition_date") == partition_date
    )

    observation_path = (
        OBSERVATION_ROOT
        / f"date={partition_date}"
        / "data.parquet"
    )

    if not observation_path.exists():
        print(f"[SKIP] {partition_date}: observation file missing")
        continue

    observations = pl.read_parquet(observation_path)

    targets = candidate_day.select(
        KEYS
        + [
            pl.col("feed_timestamp").alias("candidate_feed_timestamp"),
            pl.col("rt_departure_datetime").alias(
                "candidate_rt_departure_datetime"
            ),
        ]
    )

    followups = (
        observations
        .join(targets, on=KEYS, how="inner")
        .filter(
            pl.col("feed_timestamp")
            > pl.col("candidate_feed_timestamp")
        )
        .sort(KEYS + ["feed_timestamp"])
    )

    if followups.height == 0:
        print(f"[OK] {partition_date}: no follow-up observations")
        continue

    daily = followups.group_by(KEYS).agg([
        pl.len().alias("followup_snapshot_count"),

        (
            pl.col("feed_timestamp").max()
            - pl.col("candidate_feed_timestamp").first()
        ).dt.total_seconds().alias("followup_duration_seconds"),

        (
            pl.col("rt_departure_datetime")
            .drop_nulls()
            .n_unique()
        ).alias("followup_distinct_departure_times"),

        (
            (
                pl.col("rt_departure_datetime").is_not_null()
                & pl.col("candidate_rt_departure_datetime").is_not_null().first()
                & (
                    pl.col("rt_departure_datetime")
                    != pl.col("candidate_rt_departure_datetime").first()
                )
            ).sum()
        ).alias("changed_departure_time_rows"),

        pl.col("rt_departure_datetime").last().alias(
            "last_rt_departure_datetime"
        ),

        pl.col("feed_timestamp").max().alias("last_feed_timestamp"),
    ])

    daily = daily.with_columns([
        (
            pl.col("last_rt_departure_datetime")
            == pl.col("last_rt_departure_datetime")
        ).alias("has_last_departure_time"),
    ])

    results.append(daily)

    print(
        f"[OK] {partition_date}: "
        f"candidates={candidate_day.height:,}, "
        f"followup_instances={daily.height:,}"
    )

if not results:
    raise RuntimeError("No follow-up observations found")

result = pl.concat(results, how="diagonal")

out_dir = ROOT / "ml/label_audit"
out_dir.mkdir(parents=True, exist_ok=True)

out_path = out_dir / "transition_followup.parquet"
result.write_parquet(out_path)

print("\n=== Follow-up summary ===")
print("Candidates with follow-up:", result.height)

print(
    result.select([
        pl.col("followup_snapshot_count").median().alias(
            "followup_count_median"
        ),
        pl.col("followup_duration_seconds").median().alias(
            "followup_duration_median_seconds"
        ),
        pl.col("followup_distinct_departure_times").median().alias(
            "distinct_departure_times_median"
        ),
        pl.col("changed_departure_time_rows").median().alias(
            "changed_rows_median"
        ),
    ])
)

print("\n=== Follow-up duration percentiles ===")
print(
    result.select([
        pl.col("followup_duration_seconds")
        .quantile(0.10).alias("duration_p10"),
        pl.col("followup_duration_seconds")
        .quantile(0.50).alias("duration_p50"),
        pl.col("followup_duration_seconds")
        .quantile(0.90).alias("duration_p90"),
    ])
)

print("\n=== Departure time changes ===")
print(
    result.group_by("followup_distinct_departure_times")
    .len()
    .sort("followup_distinct_departure_times")
)

print(f"\nSaved: {out_path}")
