from pathlib import Path
import polars as pl

ROOT = Path("data/analytics")
LABEL_PATH = ROOT / "ml/vehicle_stop_event_labels/event_labels.parquet"
OBSERVATION_GLOB = str(ROOT / "weather_enriched_observations/trip_updates/date=*/data.parquet")
OUTPUT_DIR = ROOT / "ml/vehicle_stop_delay_dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def normalize_columns(df: pl.LazyFrame, columns: list[str]) -> pl.LazyFrame:
    expressions = []
    for column in columns:
        expressions.append(pl.col(column).cast(pl.String, strict=False).fill_null("").alias(column))
    return df.with_columns(expressions)

def normalize_date(df: pl.LazyFrame, source: str, target: str) -> pl.LazyFrame:
    return df.with_columns(
        pl.col(source).cast(pl.String, strict=False).fill_null("").str.replace_all("-", "").alias(target)
    )

def count_matches(labels: pl.DataFrame, observations: pl.DataFrame, keys: list[str]) -> tuple[int, int]:
    obs_keys = observations.select(keys).unique()
    matched = labels.join(obs_keys.with_columns(pl.lit(True).alias("_matched")), on=keys, how="left")
    matched_count = matched.filter(pl.col("_matched").fill_null(False)).height
    return matched_count, labels.height - matched_count

def main() -> None:
    if not LABEL_PATH.exists():
        raise FileNotFoundError(f"Label file not found: {LABEL_PATH}")

    labels = pl.scan_parquet(LABEL_PATH).filter(pl.col("is_high_quality")).collect()
    observations = pl.scan_parquet(OBSERVATION_GLOB).select([
        "file_date", "start_date", "start_time", "service_date", "trip_id",
        "stop_id", "stop_sequence_int", "static_route_id",
    ]).collect()

    labels = normalize_columns(labels.lazy(), [
        "file_date", "start_date", "start_time", "trip_id", "stop_id",
        "stop_sequence_int", "static_route_id",
    ])
    observations = normalize_columns(observations.lazy(), [
        "file_date", "start_date", "start_time", "service_date", "trip_id",
        "stop_id", "stop_sequence_int", "static_route_id",
    ])

    labels = normalize_date(labels, "start_date", "_label_date").collect()
    observations = normalize_date(observations, "start_date", "_observation_start_date")
    observations = normalize_date(observations, "service_date", "_observation_service_date").collect()

    label_keys = labels.with_columns(
        pl.col("file_date").alias("_label_file_date"),
        pl.col("start_time").alias("_label_start_time"),
        pl.col("trip_id").alias("_label_trip_id"),
        pl.col("stop_id").alias("_label_stop_id"),
        pl.col("stop_sequence_int").alias("_label_sequence"),
        pl.col("static_route_id").alias("_label_route_id"),
    )
    observation_keys = observations.with_columns(
        pl.col("file_date").alias("_observation_file_date"),
        pl.col("start_time").alias("_observation_start_time"),
        pl.col("trip_id").alias("_observation_trip_id"),
        pl.col("stop_id").alias("_observation_stop_id"),
        pl.col("stop_sequence_int").alias("_observation_sequence"),
        pl.col("static_route_id").alias("_observation_route_id"),
    )

    comparisons = [
        ("trip_id", ["_label_trip_id"], ["_observation_trip_id"]),
        ("trip_id + start_date", ["_label_trip_id", "_label_date"], ["_observation_trip_id", "_observation_start_date"]),
        ("trip_id + service_date", ["_label_trip_id", "_label_date"], ["_observation_trip_id", "_observation_service_date"]),
        ("trip_id + start_time", ["_label_trip_id", "_label_start_time"], ["_observation_trip_id", "_observation_start_time"]),
        ("trip_id + start_date + start_time", ["_label_trip_id", "_label_date", "_label_start_time"], ["_observation_trip_id", "_observation_start_date", "_observation_start_time"]),
        ("file_date + trip_id", ["_label_file_date", "_label_trip_id"], ["_observation_file_date", "_observation_trip_id"]),
        ("file_date + trip_id + start_date", ["_label_file_date", "_label_trip_id", "_label_date"], ["_observation_file_date", "_observation_trip_id", "_observation_start_date"]),
        ("trip_id + start_date + start_time + stop_id", ["_label_trip_id", "_label_date", "_label_start_time", "_label_stop_id"], ["_observation_trip_id", "_observation_start_date", "_observation_start_time", "_observation_stop_id"]),
        ("trip_id + start_date + start_time + sequence", ["_label_trip_id", "_label_date", "_label_start_time", "_label_sequence"], ["_observation_trip_id", "_observation_start_date", "_observation_start_time", "_observation_sequence"]),
        ("trip_id + start_date + start_time + stop_id + sequence", ["_label_trip_id", "_label_date", "_label_start_time", "_label_stop_id", "_label_sequence"], ["_observation_trip_id", "_observation_start_date", "_observation_start_time", "_observation_stop_id", "_observation_sequence"]),
        ("trip_id + start_date + start_time + route", ["_label_trip_id", "_label_date", "_label_start_time", "_label_route_id"], ["_observation_trip_id", "_observation_start_date", "_observation_start_time", "_observation_route_id"]),
    ]

    results = []
    for name, label_columns, observation_columns in comparisons:
        left = label_keys.select([pl.col(c).alias(f"k{i}") for i, c in enumerate(label_columns)])
        right = observation_keys.select([pl.col(c).alias(f"k{i}") for i, c in enumerate(observation_columns)])
        keys = [f"k{i}" for i in range(len(label_columns))]
        matched, unmatched = count_matches(left, right, keys)
        results.append({
            "join_condition": name,
            "matched": matched,
            "unmatched": unmatched,
            "match_rate": matched / labels.height if labels.height else 0.0,
        })

    summary = pl.DataFrame(results).sort("match_rate", descending=True)
    print("=== Join key comparison ===")
    print(summary)

    trip_ids_label = label_keys.select("_label_trip_id").unique()
    trip_ids_observation = observation_keys.select("_observation_trip_id").unique()
    missing_trip_ids = trip_ids_label.join(trip_ids_observation, left_on="_label_trip_id", right_on="_observation_trip_id", how="anti")
    print("\n=== Trip ID coverage ===")
    print(f"Unique label trip_ids: {trip_ids_label.height:,}")
    print(f"Unique observation trip_ids: {trip_ids_observation.height:,}")
    print(f"Label trip_ids not found in observations: {missing_trip_ids.height:,}")

    best_keys = ["_label_trip_id", "_label_date", "_label_start_time"]
    best_obs_keys = ["_observation_trip_id", "_observation_start_date", "_observation_start_time"]
    left = label_keys.select(best_keys)
    right = observation_keys.select(best_obs_keys).unique().rename({
        "_observation_trip_id": "_label_trip_id",
        "_observation_start_date": "_label_date",
        "_observation_start_time": "_label_start_time",
    })
    unmatched = left.join(right, on=best_keys, how="anti")
    print("\n=== Unmatched trip instances (sample) ===")
    print(unmatched.head(30))

    summary_path = OUTPUT_DIR / "stop_delay_join_key_audit.parquet"
    summary.write_parquet(summary_path)
    unmatched_path = OUTPUT_DIR / "stop_delay_unmatched_trip_instances.parquet"
    unmatched.unique().write_parquet(unmatched_path)

    print(f"\nSummary: {summary_path}")
    print(f"Unmatched trip instances: {unmatched_path}")

if __name__ == "__main__":
    main()