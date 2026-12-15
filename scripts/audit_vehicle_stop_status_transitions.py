from pathlib import Path
import polars as pl

INPUT_ROOT = Path(
    "data/analytics/normalized/vehicle_positions"
)

OUTPUT_ROOT = Path(
    "data/analytics/ml/vehicle_stop_status_audit"
)

GROUP_COLUMNS = [
    "file_date",
    "start_date",
    "start_time",
    "trip_id",
    "vehicle_id",
]

def process_partition(path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    df = pl.read_parquet(path)

    df = df.with_columns(
        pl.col("current_stop_sequence")
        .cast(pl.Int64, strict=False)
        .alias("stop_sequence_int")
    )

    # 便・車両ごとに時系列順に並べる
    df = df.sort(
        GROUP_COLUMNS + ["feed_timestamp"]
    )

    next_columns = [
        "feed_timestamp",
        "timestamp",
        "current_status",
        "stop_id",
        "stop_sequence_int",
        "latitude",
        "longitude",
        "speed",
    ]

    df = df.with_columns([
        pl.col(column)
        .shift(-1)
        .over(GROUP_COLUMNS)
        .alias(f"next_{column}")
        for column in next_columns
    ])

    # 次の観測までの時間
    df = df.with_columns([
        (
            pl.col("next_feed_timestamp")
            - pl.col("feed_timestamp")
        )
        .dt.total_seconds()
        .alias("snapshot_interval_seconds"),

        (
            pl.col("next_timestamp")
            - pl.col("timestamp")
        )
        .dt.total_seconds()
        .alias("position_timestamp_interval_seconds"),
    ])

    # 状態・停留所の遷移を分類
    df = df.with_columns([
        (
            pl.col("current_status").cast(pl.String)
            + "->"
            + pl.col("next_current_status").cast(pl.String)
        ).alias("status_transition"),

        (
            pl.col("stop_id")
            != pl.col("next_stop_id")
        )
        .fill_null(False)
        .alias("stop_id_changed"),

        (
            pl.col("stop_sequence_int")
            != pl.col("next_stop_sequence_int")
        )
        .fill_null(False)
        .alias("stop_sequence_changed"),

        (
            pl.col("stop_id").is_not_null()
            & pl.col("next_stop_id").is_not_null()
        ).alias("has_both_stop_ids"),
    ])

    # 次の観測が存在する行だけを遷移データとして使う
    transitions = df.filter(
        pl.col("next_feed_timestamp").is_not_null()
        & pl.col("current_status").is_not_null()
        & pl.col("next_current_status").is_not_null()
    )

    # 状態遷移の集計
    transition_summary = (
        transitions
        .group_by([
            "file_date",
            "status_transition",
            "stop_id_changed",
            "stop_sequence_changed",
        ])
        .agg([
            pl.len().alias("transition_count"),

            pl.col("snapshot_interval_seconds")
            .median()
            .alias("median_interval_seconds"),

            pl.col("snapshot_interval_seconds")
            .quantile(0.90)
            .alias("p90_interval_seconds"),

            pl.col("speed")
            .median()
            .alias("median_speed"),

            pl.col("next_speed")
            .median()
            .alias("next_median_speed"),
        ])
    )

    return transitions, transition_summary


def main() -> None:
    paths = sorted(
        INPUT_ROOT.glob("date=*/data.parquet")
    )

    if not paths:
        raise FileNotFoundError(
            f"vehicle_positionsがありません: {INPUT_ROOT}"
        )

    all_transitions = []
    all_summaries = []

    print(f"Partitions: {len(paths)}")

    for path in paths:
        date = path.parent.name.replace("date=", "")

        transitions, summary = process_partition(path)

        all_transitions.append(transitions)
        all_summaries.append(summary)

        print(
            f"[OK] {date}: "
            f"rows={transitions.height:,}, "
            f"transition_types={summary.height:,}"
        )

    transitions = pl.concat(
        all_transitions,
        how="diagonal_relaxed",
    )

    summaries = pl.concat(
        all_summaries,
        how="diagonal_relaxed",
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # 1. 状態遷移の全体集計
    # --------------------------------------------------
    print("\n=== Overall status transitions ===")

    overall = (
        transitions
        .group_by([
            "status_transition",
            "stop_id_changed",
            "stop_sequence_changed",
        ])
        .agg([
            pl.len().alias("transition_count"),

            pl.col("snapshot_interval_seconds")
            .median()
            .alias("median_interval_seconds"),

            pl.col("snapshot_interval_seconds")
            .quantile(0.90)
            .alias("p90_interval_seconds"),
        ])
        .sort("transition_count", descending=True)
    )

    print(overall)

    # --------------------------------------------------
    # 2. 停留所ID変更を伴う遷移
    # --------------------------------------------------
    print("\n=== Transitions with stop_id change ===")

    stop_changes = (
        transitions
        .filter(pl.col("stop_id_changed"))
        .group_by("status_transition")
        .agg([
            pl.len().alias("count"),

            pl.col("snapshot_interval_seconds")
            .median()
            .alias("median_interval_seconds"),
        ])
        .sort("count", descending=True)
    )

    print(stop_changes)

    # --------------------------------------------------
    # 3. 停留所順序変更を伴う遷移
    # --------------------------------------------------
    print("\n=== Transitions with stop sequence change ===")

    sequence_changes = (
        transitions
        .filter(pl.col("stop_sequence_changed"))
        .group_by("status_transition")
        .agg([
            pl.len().alias("count"),

            pl.col("snapshot_interval_seconds")
            .median()
            .alias("median_interval_seconds"),
        ])
        .sort("count", descending=True)
    )

    print(sequence_changes)

    # --------------------------------------------------
    # 4. 重要な遷移の詳細
    # --------------------------------------------------
    print("\n=== 0 -> 1 transitions ===")

    incoming_to_stopped = (
        transitions
        .filter(
            (pl.col("current_status") == 0)
            & (pl.col("next_current_status") == 1)
        )
    )

    print(f"Count: {incoming_to_stopped.height:,}")

    print(
        incoming_to_stopped.select([
            "snapshot_interval_seconds",
            "stop_id_changed",
            "stop_sequence_changed",
        ]).describe()
    )

    print("\n=== 1 -> 2 transitions ===")

    stopped_to_transit = (
        transitions
        .filter(
            (pl.col("current_status") == 1)
            & (pl.col("next_current_status") == 2)
        )
    )

    print(f"Count: {stopped_to_transit.height:,}")

    print(
        stopped_to_transit.select([
            "snapshot_interval_seconds",
            "stop_id_changed",
            "stop_sequence_changed",
        ]).describe()
    )

    # --------------------------------------------------
    # 5. 日別の遷移数
    # --------------------------------------------------
    print("\n=== Daily transition summary ===")

    daily = (
        transitions
        .group_by("file_date")
        .agg([
            pl.len().alias("total_transitions"),

            (
                (pl.col("current_status") == 0)
                & (pl.col("next_current_status") == 1)
            )
            .sum()
            .alias("incoming_to_stopped_count"),

            (
                (pl.col("current_status") == 1)
                & (pl.col("next_current_status") == 2)
            )
            .sum()
            .alias("stopped_to_transit_count"),

            pl.col("snapshot_interval_seconds")
            .median()
            .alias("median_snapshot_interval"),
        ])
        .sort("file_date")
    )

    print(daily)

    # --------------------------------------------------
    # 6. 出力
    # --------------------------------------------------
    transitions.write_parquet(
        OUTPUT_ROOT / "transitions.parquet",
        compression="zstd",
    )

    overall.write_parquet(
        OUTPUT_ROOT / "overall_summary.parquet",
        compression="zstd",
    )

    daily.write_parquet(
        OUTPUT_ROOT / "daily_summary.parquet",
        compression="zstd",
    )

    print("\n=== Output ===")
    print(f"Directory: {OUTPUT_ROOT}")

if __name__ == "__main__":
    main()
