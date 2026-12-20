from pathlib import Path
import math
import unicodedata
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
    "data/analytics/visualization/segment_delay_map.html"
)

MIN_ROUTE_ROWS = 500
TOP_ROUTES = 20
MAX_SEGMENTS_PER_ROUTE = 500
MAX_DISTANCE_M = 500


def haversine(lat1, lon1, lat2, lon2):
    r = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = (
        math.sin(dp / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(a))


def clean_text(value):
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).split())


def truncate_text(text, max_len=10):
    if not text:
        return ""
    return text if len(text) <= max_len else text[:max_len] + "…"


def style_for_delay(delay):
    if delay < 0:
        return "#2ca25f", 3
    elif delay < 60:
        return "#fec44f", 3
    elif delay < 180:
        return "#fe9929", 4
    return "#de2d26", 5


print("Loading dataset...")
df = pl.read_parquet(DATA_PATH)

print("Loading Japanese GTFS route names...")
routes = pl.read_csv(
    ROUTES_PATH,
    infer_schema=False,
).select([
    "route_id",
    "route_short_name",
    "route_long_name",
])

route_name_by_id = {}

for row in routes.iter_rows(named=True):
    route_id = row["route_id"]
    short_name = clean_text(row["route_short_name"])
    long_name = clean_text(row["route_long_name"])

    if short_name:
        if short_name == "臨時":
            display_name = f"臨時系統｜{long_name}"
        else:
            display_name = f"{short_name}系統｜{long_name}"
    else:
        display_name = long_name or f"路線（ID: {route_id}）"

    route_name_by_id[route_id] = {
        "display_name": display_name,
        "short_name": short_name,
        "long_name": long_name,
    }

# 路線別の集計
summary = (
    df.group_by("static_route_id")
    .agg([
        pl.len().alias("rows"),
        pl.col("delay_seconds").mean().alias("mean_delay"),
        pl.col("delay_seconds").median().alias("median_delay"),
    ])
    .filter(pl.col("rows") >= MIN_ROUTE_ROWS)
    .sort("rows", descending=True)
    .head(TOP_ROUTES)
)

route_ids = summary["static_route_id"].to_list()
print("Selected routes:", len(route_ids))

gps = (
    df.filter(pl.col("static_route_id").is_in(route_ids))
    .select([
        "static_route_id",
        "trip_id",
        "stop_id",
        "event_type",
        "latitude",
        "longitude",
        "next_latitude",
        "next_longitude",
        "delay_seconds",
    ])
    .drop_nulls()
)

segments_by_route = {route_id: [] for route_id in route_ids}

print("Filtering GPS segments...")
for row in gps.iter_rows(named=True):
    lat1, lon1 = row["latitude"], row["longitude"]
    lat2, lon2 = row["next_latitude"], row["next_longitude"]

    if haversine(lat1, lon1, lat2, lon2) > MAX_DISTANCE_M:
        continue

    segments_by_route[row["static_route_id"]].append(row)

center = [
    gps["latitude"].median(),
    gps["longitude"].median(),
]

m = folium.Map(
    location=center,
    zoom_start=12,
    tiles=None,
)

folium.TileLayer(
    tiles=(
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Street_Map/MapServer/tile/{z}/{y}/{x}"
    ),
    attr="Tiles &copy; Esri",
    name="Esri World Street Map",
    max_zoom=19,
).add_to(m)

displayed_segments = 0

print("\n===== ROUTE DISPLAY NAMES =====")

for route in summary.iter_rows(named=True):
    route_id = route["static_route_id"]
    rows = segments_by_route[route_id]

    route_info = route_name_by_id.get(route_id, {})
    display_name = route_info.get(
        "display_name",
        f"路線（ID: {route_id}）"
    )
    short_name = route_info.get("short_name", "")
    long_name = route_info.get("long_name", "")

    if len(rows) > MAX_SEGMENTS_PER_ROUTE:
        step = len(rows) / MAX_SEGMENTS_PER_ROUTE
        rows = [
            rows[int(i * step)]
            for i in range(MAX_SEGMENTS_PER_ROUTE)
        ]

    mean_min = route["mean_delay"] / 60
    median_min = route["median_delay"] / 60

    # 右上パネル用にラベルを短縮（フルネームはマウスオーバー/クリック時に表示）
    if short_name:
        head = "臨時" if short_name == "臨時" else f"{short_name}系統"
        short_long = truncate_text(long_name, 10)
        layer_name = f"{head}｜{short_long} ({mean_min:.1f}分)"
    else:
        layer_name = f"{truncate_text(display_name, 14)} ({mean_min:.1f}分)"

    print(f"{layer_name}  [Full: {display_name} / {len(rows)}区間]")

    group = FeatureGroup(
        name=layer_name,
        show=True,
    )

    for row in rows:
        delay = row["delay_seconds"]
        color, weight = style_for_delay(delay)

        popup = (
            f"<b>{display_name}</b><br>"
            f"路線名: {long_name}<br>"
            f"内部路線ID: {route_id}<br>"
            f"便ID: {row['trip_id']}<br>"
            f"停留所ID: {row['stop_id']}<br>"
            f"イベント: {row['event_type']}<br>"
            f"観測遅延: {delay}秒（{delay / 60:.1f}分）<br>"
            f"路線平均遅延: {mean_min:.2f}分<br>"
            f"路線遅延中央値: {median_min:.2f}分"
        )

        folium.PolyLine(
            locations=[
                [row["latitude"], row["longitude"]],
                [row["next_latitude"], row["next_longitude"]],
            ],
            color=color,
            weight=weight,
            opacity=0.75,
            tooltip=f"{display_name}｜{delay / 60:.1f}分",
            popup=folium.Popup(popup, max_width=380),
        ).add_to(group)

        displayed_segments += 1

    group.add_to(m)

folium.LayerControl(collapsed=False).add_to(m)

# 凡例（スライド掲載時に見やすいデザインに調整）
legend = """
{% macro html(this, kwargs) %}
<div style="
position: fixed; bottom: 24px; left: 24px;
z-index: 9999; background: rgba(255, 255, 255, 0.94);
padding: 12px 14px; border: 1px solid #ccc;
border-radius: 8px; box-shadow: 0 2px 10px rgba(0, 0, 0, 0.12);
font-size: 13px; line-height: 1.5;
font-family: 'Meiryo', 'Hiragino Kaku Gothic ProN', sans-serif;">
<b style="font-size: 13.5px;">観測レコードの遅延時間</b><br>
<span style="color:#2ca25f;">●</span> 定刻以前<br>
<span style="color:#fec44f;">●</span> 0～1分未満<br>
<span style="color:#fe9929;">●</span> 1～3分未満<br>
<span style="color:#de2d26;">●</span> 3分以上<br>
<hr style="margin: 6px 0; border: none; border-top: 1px solid #ddd;">
<span style="font-size: 11px; color: #555;">
各線はGPS位置と次のGPS位置を結んだ区間
</span>
</div>
{% endmacro %}
"""

macro = MacroElement()
macro._template = Template(legend)
m.get_root().add_child(macro)

# スタイル設定（背景地図のグレースケール化＋右上パネルのコンパクト化）
css = """
<style>
.leaflet-tile-pane {
    filter: grayscale(100%) opacity(0.55);
}
.leaflet-control-layers-expanded {
    max-width: 270px;
    max-height: 68vh;
    overflow-y: auto;
    overflow-x: hidden;
    font-size: 12px;
    line-height: 1.45;
    white-space: normal;
    border-radius: 8px;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.15);
    padding: 8px 10px;
    font-family: 'Meiryo', 'Hiragino Kaku Gothic ProN', sans-serif;
}
.slide-toolbar {
    position: fixed;
    top: 12px;
    left: 56px;
    z-index: 9999;
    display: flex;
    gap: 6px;
    background: rgba(255, 255, 255, 0.94);
    padding: 6px 8px;
    border-radius: 8px;
    border: 1px solid #ccc;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
    font-family: 'Meiryo', 'Hiragino Kaku Gothic ProN', sans-serif;
}
.slide-toolbar button {
    border: 1px solid #ccc;
    background: #fff;
    color: #333;
    font-size: 12px;
    font-weight: bold;
    padding: 4px 10px;
    border-radius: 5px;
    cursor: pointer;
}
.slide-toolbar button:hover {
    background: #f0f4f8;
    border-color: #888;
}
</style>
"""
m.get_root().header.add_child(folium.Element(css))

# スライド作成・発表用の操作バー（全路線ON/OFF、右上パネルの表示切替）
toolbar_html = """
<div class="slide-toolbar">
    <button onclick="toggleAllLayers(true)">全路線 ON</button>
    <button onclick="toggleAllLayers(false)">全路線 OFF</button>
    <button id="panel-toggle-btn" onclick="toggleLayerPanel()">一覧を隠す</button>
</div>

<script>
function toggleAllLayers(check) {
    const checkboxes = document.querySelectorAll('.leaflet-control-layers-overlays input[type="checkbox"]');
    checkboxes.forEach(cb => {
        if (cb.checked !== check) {
            cb.click();
        }
    });
}

function toggleLayerPanel() {
    const panel = document.querySelector('.leaflet-control-layers');
    const btn = document.getElementById('panel-toggle-btn');
    if (!panel) return;
    if (panel.style.display === 'none') {
        panel.style.display = 'block';
        btn.textContent = '一覧を隠す';
    } else {
        panel.style.display = 'none';
        btn.textContent = '一覧を表示';
    }
}
</script>
"""
m.get_root().html.add_child(folium.Element(toolbar_html))

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
m.save(str(OUTPUT_PATH))

print("\n===== COMPLETE =====")
print("Output:", OUTPUT_PATH)
print("Routes:", len(route_ids))
print("Displayed GPS segments:", displayed_segments)