from pathlib import Path
import polars as pl

path = Path("data/analytics/weather/stop_region_mapping.parquet")
df = pl.read_parquet(path)

# Open-Meteoの地域代表地点
regions = {
    "central": (35.0050, 135.7650),
    "arashiyama": (35.0152, 135.6777),
}

historical = [
    {
        "stop_id": "113_3",
        "stop_name": "東山三条（地下鉄東山駅）",
        "stop_lat": 35.009395,
        "stop_lon": 135.777050,
        "region_id": "central",
        "region_name": "四条河原町/京都駅周辺（市街地）",
    },
    {
        "stop_id": "128_3",
        "stop_name": "四条京阪前",
        "stop_lat": 35.003912,
        "stop_lon": 135.772520,
        "region_id": "central",
        "region_name": "四条河原町/京都駅周辺（市街地）",
    },
    {
        "stop_id": "425_9",
        "stop_name": "嵯峨小学校前",
        "stop_lat": 35.020721,
        "stop_lon": 135.677479,
        "region_id": "arashiyama",
        "region_name": "嵐山/嵯峨野（西部観光エリア）",
    },
]

def haversine_km(lat1, lon1, lat2, lon2):
    import math
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = (
        math.sin(dp / 2) ** 2
        + math.cos(p1) * math.cos(p2)
        * math.sin(dl / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(a))

rows = []
for item in historical:
    lat, lon = regions[item["region_id"]]
    item["distance_to_region_center_km"] = haversine_km(
        item["stop_lat"], item["stop_lon"], lat, lon
    )
    rows.append(item)

extra = pl.DataFrame(rows).select(df.columns)

# 重複を避けて追加
extra = extra.join(
    df.select("stop_id"),
    on="stop_id",
    how="anti",
)

updated = pl.concat([df, extra], how="vertical")

assert updated["stop_id"].n_unique() == updated.height
assert updated.height == df.height + extra.height

# バックアップを作成してから保存
backup = path.with_suffix(".parquet.bak")
if not backup.exists():
    df.write_parquet(backup)

updated.write_parquet(path)

print("Before:", df.height)
print("Added:", extra.height)
print("After:", updated.height)
print(updated.filter(
    pl.col("stop_id").is_in(["113_3", "128_3", "425_9"])
))
