
from pathlib import Path
import argparse

import polars as pl


INPUT_ROOT = Path("data/analytics/normalized/vehicle_positions")
OUTPUT_ROOT = Path("data/analytics/ml/vehicle_stop_event_candidates")

EARTH_RADIUS_M = 6_371_000.0
MAX_STOP_DISTANCE_M = 50.0
MAX_POSITION_AGE_SECONDS = 120


def add_distance_columns(df: pl.DataFrame) -> pl.DataFrame:
    """GPS座標と停留所座標の距離を計算する。"""

    coordinate_columns = [
        "latitude",
        "longitude",
        "static_stop_lat",
        "static_stop_lon",
    ]

    df = df.with_columns([
        pl.col(column).cast(pl.Float64, strict=False)
        for column in coordinate_columns
    ])

    rad = 3.141592653589793 / 180.0

    df = df.with_columns([
        (pl.col("latitude") * rad).alias("_lat1"),
        (pl.col("longitude") * rad).alias("_lon1"),
        (pl.col("static_stop_lat") * rad).alias("_lat2"),
        (pl.col("static_stop_lon") * rad).alias("_lon2"),
    ])

    df = df.with_columns([
        (
            (pl.col("_lat2") - pl.col("_lat1")) / 2
        ).sin().pow(2).alias("_a_lat"),

        (
            (pl.col("_lon2") - pl.col("_lon1")) / 2
        ).sin().pow(2).alias("_a_lon"),
    ])

    df = df.with_columns(
        (
            pl.col("_a_lat")
            + pl.col("_lat1").cos()
            * pl.col("_lat2").cos()
            * pl.col("_a_lon")
        )
        .clip(0.0, 1.0)
        .alias("_haversine_a")
    )

    valid_coords = (
        pl.col("latitude").is_not_null()
        & pl.col("longitude").is_not_null()
        & pl.col("static_stop_lat").is_not_null()
        & pl.col("static_stop_lon").is_not_null()
        & pl.col("latitude").is_finite()
        & pl.col("longitude").is_finite()
        & pl.col("static_stop_lat").is_finite()
        & pl.col("static_stop_lon").is_finite()
    )

    df = df.with_columns(
        pl.when(valid_coords)
        .then(
            2.0
            * EARTH_RADIUS_M
            * pl.arctan2(
                pl.col("_haversine_a").sqrt(),
                (1.0 - pl.col("_haversine_a")).sqrt(),
            )
        )
        .otherwise(None)
        .alias("distance_to_stop_m")
    )

    df = df.drop([
        "_lat1",
        "_lon1",
        "_lat2",
        "_lon2",
        "_a_lat",
        "_a_lon",
        "_haversine_a",
    ])

    return df


def process_partition(
    input_path: Path,
    overwrite: bool,
) -> dict:
    date = input_path.parent.name.replace("date=", "")
    output_path = (
        OUTPUT_ROOT
        / f"date={date}"
        / "data.parquet"
    )

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} が既に存在します。"
            "上書きする場合は --overwrite を指定してください。"
        )

    df = pl.read_parquet(input_path)

    df = add_distance_columns(df)

    df = df.with_columns([
        pl.col("current_stop_sequence")
        .cast(pl.Int64, strict=False)
        .alias("stop_sequence_int"),

        (
            pl.col("feed_timestamp") - pl.col("timestamp")
        )
        .dt.total_seconds()
        .alias("position_age_seconds"),
    ])

    # 停車中かつGPS位置が停留所付近にある観測
    stopped = df.filter(
        (pl.col("current_status") == 1)
        & (pl.col("distance_to_stop_m") <= MAX_STOP_DISTANCE_M)
        & (pl.col("position_age_seconds") >= 0)
        & (
            pl.col("position_age_seconds")
            <= MAX_POSITION_AGE_SECONDS
        )
        & pl.col("trip_id").is_not_null()
        & pl.col("vehicle_id").is_not_null()
        & pl.col("stop_id").is_not_null()
        & pl.col("stop_sequence_int").is_not_null()
    )

    # 同じ便・車両・停留所の停車観測を集約
    group_columns = [
        "file_date",
        "start_date",
        "start_time",
        "trip_id",
        "vehicle_id",
        "stop_id",
        "stop_sequence_int",
    ]

    events = (
        stopped
        .group_by(group_columns)
        .agg([
            pl.col("timestamp")
            .min()
            .alias("first_stopped_observation_at"),

            pl.col("timestamp")
            .max()
            .alias("last_stopped_observation_at"),

            pl.col("feed_timestamp")
            .min()
            .alias("first_feed_timestamp"),

            pl.col("feed_timestamp")
            .max()
            .alias("last_feed_timestamp"),

            pl.len().alias("stopped_observation_count"),

            pl.col("distance_to_stop_m")
            .median()
            .alias("median_distance_to_stop_m"),

            pl.col("speed")
            .median()
            .alias("median_speed"),

            pl.col("static_stop_name")
            .first()
            .alias("static_stop_name"),

            pl.col("static_route_id")
            .first()
            .alias("static_route_id"),

            pl.col("static_trip_headsign")
            .first()
            .alias("static_trip_headsign"),
        ])
        .with_columns(
            (
                pl.col("last_stopped_observation_at")
                - pl.col("first_stopped_observation_at")
            )
            .dt.total_seconds()
            .alias("observed_stopped_duration_seconds")
        )
        .sort([
            "file_date",
            "trip_id",
            "vehicle_id",
            "stop_sequence_int",
        ])
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    events.write_parquet(output_path, compression="zstd")

    result = {
        "date": date,
        "input_rows": df.height,
        "stopped_observations": stopped.height,
        "candidate_stop_events": events.height,
        "output_path": str(output_path),
    }

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VehiclePositionから停車区間候補を抽出する"
    )

    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="対象日 YYYY-MM-DD。省略すると全日を処理する。",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="既存の出力ファイルを上書きする。",
    )

    args = parser.parse_args()

    paths = sorted(
        INPUT_ROOT.glob("date=*/data.parquet")
    )

    if args.date:
        paths = [
            path
            for path in paths
            if path.parent.name == f"date={args.date}"
        ]

    if not paths:
        raise FileNotFoundError(
            f"対象のvehicle_positionsがありません: {INPUT_ROOT}"
        )

    total_input = 0
    total_stopped = 0
    total_events = 0

    print(f"Partitions: {len(paths)}")

    for path in paths:
        result = process_partition(
            path,
            overwrite=args.overwrite,
        )

        total_input += result["input_rows"]
        total_stopped += result["stopped_observations"]
        total_events += result["candidate_stop_events"]

        print(
            f"[OK] {result['date']}: "
            f"input={result['input_rows']:,}, "
            f"stopped={result['stopped_observations']:,}, "
            f"events={result['candidate_stop_events']:,}"
        )

    print("\n=== Total ===")
    print(f"Input rows: {total_input:,}")
    print(f"Stopped observations: {total_stopped:,}")
    print(f"Candidate stop events: {total_events:,}")
    print(f"Output: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
