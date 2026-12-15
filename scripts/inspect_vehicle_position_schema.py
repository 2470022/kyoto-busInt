from pathlib import Path
import polars as pl

ROOT = Path("data/analytics/normalized/vehicle_positions")

paths = sorted(ROOT.glob("date=*/data.parquet"))

if not paths:
    raise FileNotFoundError(
        f"vehicle_positions の Parquet が見つかりません: {ROOT}"
    )

# 中間の日付をサンプルにする
path = paths[len(paths) // 2]

print("Sample:", path)

df = pl.read_parquet(path)

print("\n=== Schema ===")
print(df.schema)

print("\n=== Columns ===")
print(df.columns)

print("\n=== Null counts ===")
print(df.null_count())

print("\n=== Sample rows ===")
print(df.head(10))

print("\n=== Row count ===")
print(df.height)

print("\n=== Available date partitions ===")
print(len(paths))