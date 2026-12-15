from pathlib import Path
import polars as pl

ROOT = Path("data/analytics/normalized/vehicle_positions")
paths = sorted(ROOT.glob("date=*/data.parquet"))

if not paths:
    raise FileNotFoundError(f"データがありません: {ROOT}")

# まずは中間の日付を調べる
path = paths[len(paths) // 2]
df = pl.read_parquet(path)

print("Sample:", path)
print("Rows:", df.height)

# 1. 重要カラムの欠損率
columns = [
    "trip_id",
    "vehicle_id",
    "feed_timestamp",
    "timestamp",
    "latitude",
    "longitude",
    "speed",
    "current_stop_sequence",
    "current_status",
    "stop_id",
    "static_stop_lat",
    "static_stop_lon",
]

print("\n=== Null counts ===")
print(df.select([
    pl.col(c).null_count().alias(c)
    for c in columns
    if c in df.columns
]))

# 2. current_status の値の分布
print("\n=== Current status distribution ===")
print(
    df.group_by("current_status")
    .len()
    .sort("current_status")
)

# 3. 車両位置の基本統計
print("\n=== GPS / speed statistics ===")
print(
    df.select([
        pl.col("latitude").min().alias("lat_min"),
        pl.col("latitude").max().alias("lat_max"),
        pl.col("longitude").min().alias("lon_min"),
        pl.col("longitude").max().alias("lon_max"),
        pl.col("speed").min().alias("speed_min"),
        pl.col("speed").median().alias("speed_median"),
        pl.col("speed").max().alias("speed_max"),
    ])
)

# 4. timestamp と feed_timestamp の差
print("\n=== timestamp - feed_timestamp (seconds) ===")
time_diff = (
    df.with_columns(
        (
            pl.col("timestamp") - pl.col("feed_timestamp")
        ).dt.total_seconds().alias("timestamp_offset_seconds")
    )
    .select([
        pl.col("timestamp_offset_seconds").count().alias("count"),
        pl.col("timestamp_offset_seconds").min().alias("min"),
        pl.col("timestamp_offset_seconds").median().alias("median"),
        pl.col("timestamp_offset_seconds").max().alias("max"),
    ])
)
print(time_diff)

# 5. trip / vehicle / stop の組み合わせ数
print("\n=== Unique counts ===")
print(
    df.select([
        pl.col("trip_id").n_unique().alias("trips"),
        pl.col("vehicle_id").n_unique().alias("vehicles"),
        pl.col("stop_id").n_unique().alias("stops"),
        pl.col("current_stop_sequence").n_unique().alias("sequences"),
    ])
)

# 6. 同じ便・車両の観測時系列サンプル
print("\n=== Time series sample ===")
sample_trip = (
    df.filter(
        pl.col("trip_id").is_not_null()
        & pl.col("vehicle_id").is_not_null()
    )
    .group_by(["trip_id", "vehicle_id"])
    .len()
    .sort("len", descending=True)
    .head(1)
)

print("Selected trip:")
print(sample_trip)

if sample_trip.height > 0:
    trip_id = sample_trip["trip_id"][0]
    vehicle_id = sample_trip["vehicle_id"][0]

    sample = (
        df.filter(
            (pl.col("trip_id") == trip_id)
            & (pl.col("vehicle_id") == vehicle_id)
        )
        .sort("feed_timestamp")
        .select([
            "feed_timestamp",
            "timestamp",
            "trip_id",
            "vehicle_id",
            "latitude",
            "longitude",
            "speed",
            "current_stop_sequence",
            "current_status",
            "stop_id",
            "static_stop_name",
            "static_stop_lat",
            "static_stop_lon",
        ])
        .head(30)
    )

    print(sample)