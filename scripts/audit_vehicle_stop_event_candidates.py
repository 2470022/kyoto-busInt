from pathlib import Path
import polars as pl

INPUT_ROOT = Path(
    "data/analytics/ml/vehicle_stop_event_candidates"
)

OUTPUT_ROOT = Path(
    "data/analytics/ml/vehicle_stop_event_audit"
)

GROUP_COLUMNS = [
    "file_date",
    "start_date",
    "start_time",
    "trip_id",
    "vehicle_id",
    "stop_id",
    "stop_sequence_int",
]

def main() -> None:
    paths = sorted(
        INPUT_ROOT.glob("date=*/data.parquet")
    )

    if not paths:
        raise FileNotFoundError(
            f"候補データがありません: {INPUT_ROOT}"
        )

    frames = []

    for path in paths:
        df = pl.read_parquet(path)
        frames.append(df)

    df = pl.concat(
        frames,
        how="diagonal_relaxed",
    )

    print("=== Dataset ===")
    print(f"Partitions: {len(paths):,}")
    print(f"Candidate events: {df.height:,}")
    print(f"Columns: {len(df.columns):,}")

    # --------------------------------------------------
    # 1. 観測回数の分布
    # --------------------------------------------------
    print("\n=== Stopped observation count distribution ===")

    count_distribution = (
        df.group_by("stopped_observation_count")
        .len()
        .rename({"len": "event_count"})
        .with_columns(
            (
                pl.col("event_count") / df.height * 100
            ).alias("event_percentage")
        )
        .sort("stopped_observation_count")
    )

    print(count_distribution)

    print("\n=== Observation count summary ===")

    print(
        df.select([
            pl.col("stopped_observation_count")
            .median()
            .alias("median"),

            pl.col("stopped_observation_count")
            .quantile(0.75)
            .alias("p75"),

            pl.col("stopped_observation_count")
            .quantile(0.90)
            .alias("p90"),

            pl.col("stopped_observation_count")
            .min()
            .alias("min"),

            pl.col("stopped_observation_count")
            .max()
            .alias("max"),

            (pl.col("stopped_observation_count") == 1)
            .mean()
            .alias("single_observation_rate"),

            (pl.col("stopped_observation_count") >= 2)
            .mean()
            .alias("multiple_observation_rate"),

            (pl.col("stopped_observation_count") >= 3)
            .mean()
            .alias("three_or_more_rate"),
        ])
    )

    # --------------------------------------------------
    # 2. 停車継続時間
    # --------------------------------------------------
    print("\n=== Observed stopped duration (seconds) ===")

    print(
        df.select([
            pl.col("observed_stopped_duration_seconds")
            .count()
            .alias("count"),

            pl.col("observed_stopped_duration_seconds")
            .median()
            .alias("median"),

            pl.col("observed_stopped_duration_seconds")
            .quantile(0.75)
            .alias("p75"),

            pl.col("observed_stopped_duration_seconds")
            .quantile(0.90)
            .alias("p90"),

            pl.col("observed_stopped_duration_seconds")
            .quantile(0.95)
            .alias("p95"),

            pl.col("observed_stopped_duration_seconds")
            .max()
            .alias("max"),
        ])
    )

    print("\n=== Duration categories ===")

    duration_distribution = (
        df.with_columns(
            pl.when(
                pl.col("observed_stopped_duration_seconds") == 0
            )
            .then(pl.lit("0_seconds"))
            .when(
                pl.col("observed_stopped_duration_seconds") <= 60
            )
            .then(pl.lit("1_to_60_seconds"))
            .when(
                pl.col("observed_stopped_duration_seconds") <= 120
            )
            .then(pl.lit("61_to_120_seconds"))
            .when(
                pl.col("observed_stopped_duration_seconds") <= 300
            )
            .then(pl.lit("121_to_300_seconds"))
            .otherwise(pl.lit("over_300_seconds"))
            .alias("duration_category")
        )
        .group_by("duration_category")
        .len()
        .rename({"len": "event_count"})
        .with_columns(
            (
                pl.col("event_count") / df.height * 100
            ).alias("event_percentage")
        )
    )

    print(duration_distribution)

    # --------------------------------------------------
    # 3. 停留所までの距離・速度
    # --------------------------------------------------
    print("\n=== Distance and speed ===")

    print(
        df.select([
            pl.col("median_distance_to_stop_m")
            .median()
            .alias("distance_median"),

            pl.col("median_distance_to_stop_m")
            .quantile(0.90)
            .alias("distance_p90"),

            pl.col("median_distance_to_stop_m")
            .max()
            .alias("distance_max"),

            pl.col("median_speed")
            .median()
            .alias("speed_median"),

            pl.col("median_speed")
            .quantile(0.90)
            .alias("speed_p90"),
        ])
    )

    # --------------------------------------------------
    # 4. 日別の集計
    # --------------------------------------------------
    print("\n=== Daily summary ===")

    daily = (
        df.group_by("file_date")
        .agg([
            pl.len().alias("candidate_events"),

            pl.col("stopped_observation_count")
            .sum()
            .alias("stopped_observations"),

            pl.col("stopped_observation_count")
            .median()
            .alias("median_observations_per_event"),

            (pl.col("stopped_observation_count") == 1)
            .mean()
            .alias("single_observation_rate"),

            pl.col("observed_stopped_duration_seconds")
            .median()
            .alias("median_duration_seconds"),

            pl.col("median_distance_to_stop_m")
            .median()
            .alias("median_distance_m"),

            pl.col("median_speed")
            .median()
            .alias("median_speed"),
        ])
        .sort("file_date")
    )

    print(daily)

    # --------------------------------------------------
    # 5. 候補キーの重複
    # --------------------------------------------------
    print("\n=== Duplicate candidate keys ===")

    duplicate_summary = (
        df.group_by(GROUP_COLUMNS)
        .len()
        .filter(pl.col("len") > 1)
    )

    print(f"Duplicate keys: {duplicate_summary.height:,}")

    if duplicate_summary.height > 0:
        print(duplicate_summary.head(20))

    # --------------------------------------------------
    # 6. 長すぎる停車区間
    # --------------------------------------------------
    print("\n=== Long duration candidates (> 300 sec) ===")

    long_events = (
        df.filter(
            pl.col("observed_stopped_duration_seconds") > 300
        )
        .sort(
            "observed_stopped_duration_seconds",
            descending=True,
        )
        .select([
            "file_date",
            "trip_id",
            "vehicle_id",
            "static_route_id",
            "stop_id",
            "static_stop_name",
            "stop_sequence_int",
            "stopped_observation_count",
            "first_stopped_observation_at",
            "last_stopped_observation_at",
            "observed_stopped_duration_seconds",
            "median_distance_to_stop_m",
            "median_speed",
        ])
        .head(30)
    )

    print(long_events)

    # --------------------------------------------------
    # 7. 出力
    # --------------------------------------------------
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    daily.write_parquet(
        OUTPUT_ROOT / "daily_summary.parquet",
        compression="zstd",
    )

    count_distribution.write_parquet(
        OUTPUT_ROOT / "observation_count_distribution.parquet",
        compression="zstd",
    )

    duration_distribution.write_parquet(
        OUTPUT_ROOT / "duration_distribution.parquet",
        compression="zstd",
    )

    print("\n=== Output ===")
    print(f"Directory: {OUTPUT_ROOT}")

if __name__ == "__main__":
    main()
