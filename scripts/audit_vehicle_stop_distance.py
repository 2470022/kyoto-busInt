
from pathlib import Path
import math

import polars as pl


ROOT = Path("data/analytics/normalized/vehicle_positions")


def main() -> None:
    paths = sorted(ROOT.glob("date=*/data.parquet"))

    if not paths:
        raise FileNotFoundError(
            f"vehicle_positions の Parquet が見つかりません: {ROOT}"
        )

    # まずは診断済みの2026-11-15を使用
    path = ROOT / "date=2026-11-15/data.parquet"

    if not path.exists():
        path = paths[len(paths) // 2]

    df = pl.read_parquet(path)

    print("Sample:", path)
    print("Rows:", df.height)

    # GPS・停留所座標を数値に変換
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

    # 座標の有効性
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

    print("\n=== Coordinate null counts ===")
    print(
        df.select([
            pl.col("latitude").null_count().alias("gps_lat_null"),
            pl.col("longitude").null_count().alias("gps_lon_null"),
            pl.col("static_stop_lat").null_count().alias("stop_lat_null"),
            pl.col("static_stop_lon").null_count().alias("stop_lon_null"),
        ])
    )

    # Haversine distance（Polarsベクトル演算）
    rad = math.pi / 180.0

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

    # 2 * asin(sqrt(a)) を atan2 で計算
    df = df.with_columns(
        pl.when(valid_coords)
        .then(
            2.0
            * 6371000.0
            * pl.arctan2(
                pl.col("_haversine_a").sqrt(),
                (1.0 - pl.col("_haversine_a")).sqrt(),
            )
        )
        .otherwise(None)
        .alias("distance_to_stop_m")
    )

    # 位置情報の鮮度
    df = df.with_columns(
        (
            pl.col("feed_timestamp") - pl.col("timestamp")
        ).dt.total_seconds().alias("position_age_seconds")
    )

    # 1. 距離の全体統計
    print("\n=== Distance to stop (meters) ===")
    print(
        df.select([
            pl.col("distance_to_stop_m").count().alias("count"),
            pl.col("distance_to_stop_m").median().alias("median"),
            pl.col("distance_to_stop_m").quantile(0.75).alias("p75"),
            pl.col("distance_to_stop_m").quantile(0.90).alias("p90"),
            pl.col("distance_to_stop_m").quantile(0.95).alias("p95"),
            pl.col("distance_to_stop_m").max().alias("max"),
        ])
    )

    # 2. 距離の閾値別割合
    print("\n=== Distance thresholds ===")
    print(
        df.select([
            (pl.col("distance_to_stop_m") <= 30)
            .mean()
            .alias("within_30m"),

            (pl.col("distance_to_stop_m") <= 50)
            .mean()
            .alias("within_50m"),

            (pl.col("distance_to_stop_m") <= 100)
            .mean()
            .alias("within_100m"),

            (pl.col("distance_to_stop_m") <= 200)
            .mean()
            .alias("within_200m"),
        ])
    )

    # 3. current_status ごとの距離・速度
    print("\n=== By current_status ===")
    print(
        df.group_by("current_status")
        .agg([
            pl.len().alias("rows"),
            pl.col("distance_to_stop_m")
            .median()
            .alias("distance_median"),

            pl.col("distance_to_stop_m")
            .quantile(0.90)
            .alias("distance_p90"),

            pl.col("speed")
            .median()
            .alias("speed_median"),

            (pl.col("distance_to_stop_m") <= 50)
            .mean()
            .alias("within_50m_rate"),
        ])
        .sort("current_status")
    )

    # 4. 位置情報の鮮度
    print("\n=== Position age (seconds) ===")
    print(
        df.select([
            pl.col("position_age_seconds")
            .median()
            .alias("median"),

            pl.col("position_age_seconds")
            .quantile(0.90)
            .alias("p90"),

            pl.col("position_age_seconds")
            .quantile(0.95)
            .alias("p95"),

            pl.col("position_age_seconds")
            .max()
            .alias("max"),
        ])
    )

    # 5. 距離の欠損状況
    print("\n=== Distance null count ===")
    print(
        df.select(
            pl.col("distance_to_stop_m")
            .null_count()
            .alias("distance_null")
        )
    )

    # 6. 同じ便・車両の時系列
    print("\n=== Time series ===")

    trip = (
        df.group_by(["trip_id", "vehicle_id"])
        .len()
        .sort("len", descending=True)
        .head(1)
    )

    print("Selected trip:")
    print(trip)

    if trip.height == 0:
        print("有効な trip_id / vehicle_id がありません。")
        return

    trip_id = trip["trip_id"][0]
    vehicle_id = trip["vehicle_id"][0]

    sample = (
        df.filter(
            (pl.col("trip_id") == trip_id)
            & (pl.col("vehicle_id") == vehicle_id)
        )
        .sort("feed_timestamp")
        .select([
            "feed_timestamp",
            "timestamp",
            "position_age_seconds",
            "trip_id",
            "vehicle_id",
            "current_stop_sequence",
            "stop_id",
            "static_stop_name",
            "current_status",
            "speed",
            "distance_to_stop_m",
        ])
        .head(40)
    )

    print(sample)


if __name__ == "__main__":
    main()
