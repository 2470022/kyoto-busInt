from pathlib import Path
import polars as pl

ROOT = Path("data/analytics")
CANDIDATE_PATH = ROOT / "ml/label_audit/departure_transition_candidates.parquet"
OBS_ROOT = ROOT / "weather_enriched_observations/trip_updates"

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

for day in sorted(candidates["partition_date"].unique().to_list()):
    obs_path = OBS_ROOT / f"date={day}" / "data.parquet"
    if not obs_path.exists():
        continue

    targets = (
        candidates
        .filter(pl.col("partition_date") == day)
        .select(
            KEYS + [
                pl.col("feed_timestamp").alias("candidate_feed_timestamp"),
                pl.col("rt_departure_datetime").alias("candidate_departure"),
            ]
        )
    )

    observations = pl.read_parquet(obs_path)

    followups = (
        observations
        .join(targets, on=KEYS, how="inner")
        .filter(
            pl.col("feed_timestamp") > pl.col("candidate_feed_timestamp")
        )
        .with_columns([
            (
                pl.col("rt_departure_datetime")
                == pl.col("candidate_departure")
            ).alias("same_as_candidate"),

            pl.col("rt_departure_datetime")
            .is_not_null()
            .alias("has_departure_time"),
        ])
        .sort(KEYS + ["feed_timestamp"])
    )

    if followups.height == 0:
        continue

    grouped = followups.group_by(KEYS).agg([
        pl.len().alias("followup_count"),

        pl.col("same_as_candidate")
        .filter(pl.col("has_departure_time"))
        .sum()
        .alias("same_count"),

        (
            (~pl.col("same_as_candidate"))
            .filter(pl.col("has_departure_time"))
            .sum()
        ).alias("changed_count"),

        pl.col("has_departure_time").sum().alias("valid_time_count"),

        pl.col("feed_timestamp").max().alias("last_feed_timestamp"),

        pl.col("rt_departure_datetime").last().alias("last_departure"),
        pl.col("candidate_departure").first().alias("candidate_departure"),
    ])

    grouped = grouped.with_columns([
        (
            (pl.col("same_count") == pl.col("valid_time_count"))
            & (pl.col("valid_time_count") > 0)
        ).alias("all_followups_same"),

        (pl.col("changed_count") > 0).alias("has_changed"),
    ])

    results.append(grouped)
    print(f"[OK] {day}: {grouped.height:,} instances")

result = pl.concat(results, how="diagonal")

print("\n=== Follow-up match summary ===")
print(
    result.group_by([
        "all_followups_same",
        "has_changed",
    ]).len().sort("all_followups_same", "has_changed")
)

print("\n=== Match ratios ===")
print(
    result.select([
        pl.len().alias("instances"),
        (pl.col("all_followups_same").sum()).alias("all_same_instances"),
        (pl.col("has_changed").sum()).alias("changed_instances"),
        pl.col("followup_count").median().alias("followup_count_median"),
        pl.col("valid_time_count").median().alias("valid_time_count_median"),
    ])
)

print("\n=== By follow-up count ===")
print(
    result.group_by("followup_count")
    .agg([
        pl.len().alias("instances"),
        pl.col("all_followups_same").mean().alias("all_same_ratio"),
        pl.col("has_changed").mean().alias("changed_ratio"),
    ])
    .sort("followup_count")
)

out = ROOT / "ml/label_audit/transition_followup_match.parquet"
result.write_parquet(out)
print(f"\nSaved: {out}")
