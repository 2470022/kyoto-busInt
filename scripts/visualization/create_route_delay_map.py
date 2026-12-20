from pathlib import Path
import math
import polars as pl
import folium
from folium import FeatureGroup
from branca.element import Template, MacroElement

DATA_PATH = Path(
    "data/analytics/ml/vehicle_stop_delay_dataset/"
    "stop_delay_dataset.parquet"
)
ROUTES_PATH = Path(
    "data/processed/static_gtfs/current/routes.txt"
)
OUTPUT_PATH = Path(
    "data/analytics/visualization/route_delay_map.html"
)

MAX_DISTANCE_M = 500
TOP_ROUTES = 20
MAX_SEGMENTS_PER_ROUTE = 300

def haversine(lat1, lon1, lat2, lon2):
    r = 6371000
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    a = (
        math.sin(dp / 2) ** 2
        + math.cos(p1) * math.cos(p2)
        * math.sin(dl / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(a))


print("Loading dataset...")
df = pl.read_parquet(DATA_PATH)

print("Loading GTFS routes...")
routes = pl.read_csv(
    ROUTES_PATH,
    infer_schema=False
).select([
    "route_id",
    "route_short_name",
    "route_long_name",
])

# static_route_id をGTFS route_idに結合する
summary = (
    df.group_by("static_route_id")
    .agg([
        pl.len().alias("rows"),
        pl.col("delay_seconds").mean().alias("mean_delay"),
        pl.col("delay_seconds").median().alias("median_delay"),
    ])
    .filter(pl.col("rows") >= 500)
    .sort("rows", descending=True)
    .head(TOP_ROUTES)
    .join(
        routes,
        left_on="static_route_id",
        right_on="route_id",
        how="left",
    )
)

print("\n===== ROUTES TO DISPLAY =====")
print(summary)

route_ids = summary["static_route_id"].to_list()

# 表示対象路線のGPS区間を抽出
gps = (
    df.filter(pl.col("static_route_id").is_in(route_ids))
    .select([
        "static_route_id",
        "latitude",
        "longitude",
        "next_latitude",
        "next_longitude",
        "delay_seconds",
    ])
    .drop_nulls()
)

segments = []

for row in gps.iter_rows(named=True):
    lat1 = row["latitude"]
    lon1 = row["longitude"]
    lat2 = row["next_latitude"]
    lon2 = row["next_longitude"]

    distance = haversine(lat1, lon1, lat2, lon2)

    if distance > MAX_DISTANCE_M:
        continue

    segments.append({
        "route": row["static_route_id"],
        "lat1": lat1,
        "lon1": lon1,
        "lat2": lat2,
        "lon2": lon2,
        "delay": row["delay_seconds"],
    })

print("\nGPS segments after distance filtering:", len(segments))

# 地図の中心
center_lat = gps["latitude"].median()
center_lon = gps["longitude"].median()

m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=12,
    tiles=None,  # ← デフォルトのOpenStreetMapを読み込まないようにする（重要）
)

folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    attr="Tiles &copy; Esri",
    name="Esri World Street Map",
    max_zoom=19,
).add_to(m)

def delay_style(delay):
    if delay < 60:
        return "#2ca25f", 2
    elif delay < 180:
        return "#fec44f", 3
    elif delay < 300:
        return "#fe9929", 4
    else:
        return "#de2d26", 5

# 路線ごとにレイヤーを作成
for route in summary.iter_rows(named=True):
    route_id = route["static_route_id"]
    route_name = route["route_short_name"] or ""
    long_name = route["route_long_name"] or ""
    mean_delay = route["mean_delay"]
    median_delay = route["median_delay"]
    count = route["rows"]

    display_name = (
        f"{route_name} / {route_id}"
        if route_name.strip()
        else str(route_id)
    )

    group = FeatureGroup(
        name=(
            f"{display_name} "
            f"(平均{mean_delay / 60:.1f}分)"
        ),
        show=True,
    )

    # この路線のGPS区間を取得
    route_segments = [
        s for s in segments
        if s["route"] == route_id
    ]

    # 多すぎる場合は均等間隔でサンプリング
    if len(route_segments) > MAX_SEGMENTS_PER_ROUTE:
        step = len(route_segments) / MAX_SEGMENTS_PER_ROUTE
        route_segments = [
            route_segments[int(i * step)]
            for i in range(MAX_SEGMENTS_PER_ROUTE)
        ]

    color, weight = delay_style(mean_delay)

    for s in route_segments:
        folium.PolyLine(
            locations=[
                [s["lat1"], s["lon1"]],
                [s["lat2"], s["lon2"]],
            ],
            color=color,
            weight=weight,
            opacity=0.55,
            tooltip=(
                f"路線: {display_name}<br>"
                f"遅延: {s['delay'] / 60:.1f}分"
            ),
        ).add_to(group)

    popup_html = f"""
    <b>{display_name}</b><br>
    路線名: {long_name}<br>
    データ件数: {count:,}<br>
    平均遅延: {mean_delay / 60:.2f}分<br>
    遅延中央値: {median_delay / 60:.2f}分
    """

    # 路線の代表情報を地図上に表示
    folium.Marker(
        location=[center_lat, center_lon],
        popup=folium.Popup(popup_html, max_width=300),
        icon=folium.Icon(
            color="blue",
            icon="info-sign",
        ),
        tooltip=display_name,
    ).add_to(group)

    group.add_to(m)

folium.LayerControl(collapsed=False).add_to(m)

legend = """
{% macro html(this, kwargs) %}
<div style="
position: fixed;
bottom: 30px;
left: 30px;
z-index: 9999;
background: white;
padding: 12px;
border: 1px solid #888;
border-radius: 5px;
font-size: 13px;">
<b>路線平均遅延</b><br>
<span style="color:#2ca25f;">●</span> 1分未満<br>
<span style="color:#fec44f;">●</span> 1～3分未満<br>
<span style="color:#fe9929;">●</span> 3～5分未満<br>
<span style="color:#de2d26;">●</span> 5分以上
</div>
{% endmacro %}
"""

macro = MacroElement()
macro._template = Template(legend)
m.get_root().add_child(macro)

css = """
<style>
.leaflet-tile-pane {
    filter: grayscale(100%) opacity(0.6);
}
</style>
"""
m.get_root().header.add_child(folium.Element(css))

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
m.save(str(OUTPUT_PATH))

print("\n===== COMPLETE =====")
print("Output:", OUTPUT_PATH)
print("Routes:", len(route_ids))
print("GPS segments:", len(segments))
print("Open this HTML file in your browser.")
