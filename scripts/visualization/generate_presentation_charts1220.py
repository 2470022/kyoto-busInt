
from pathlib import Path
import json
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter
import joblib


# ============================================================
# Paths: 現行LightGBM成果物のみを使用
# ============================================================

ROOT = Path(".")
DATA_PATH = ROOT / "data/analytics/ml/vehicle_stop_delay_dataset/stop_delay_dataset.parquet"
MODEL_PATH = ROOT / "data/analytics/ml/future_delay_model_lightgbm/future_delay_model.joblib"
PRED_PATH = ROOT / "data/analytics/ml/future_delay_model_lightgbm/test_predictions.parquet"
METRICS_PATH = ROOT / "data/analytics/ml/future_delay_model_lightgbm/evaluation_metrics.json"
METADATA_PATH = ROOT / "data/analytics/ml/future_delay_model_lightgbm/model_metadata.json"
ONNX_REPORT_PATH = ROOT / "data/analytics/ml/future_delay_model_lightgbm/onnx_export_report.json"
ROUTE_MAPPING_PATH = ROOT / "data/exports/future_delay_model_v1/route_mapping.json"
GTFS_ROUTES_PATH = ROOT / "data/processed/static_gtfs/current/routes.txt"

OUT = ROOT / "outputs/presentation_charts"

EXPECTED_TRAIN_ROWS = 236_115
EXPECTED_TEST_ROWS = 68_292
TRAIN_END = pd.Timestamp("2026-12-07")
TEST_START = pd.Timestamp("2026-12-08")

FEATURES = [
    "route_id", "static_route_id", "stop_id", "event_type",
    "stop_sequence_int", "weekday", "hour", "minute",
    "month", "is_weekend",
]
CATEGORICAL_FEATURES = [
    "route_id", "static_route_id", "stop_id", "event_type"
]
NUMERIC_FEATURES = [
    "stop_sequence_int", "weekday", "hour",
    "minute", "month", "is_weekend"
]

NAVY = "#263B5A"
BLUE = "#4776A8"
TEAL = "#4D908E"
ORANGE = "#E39A45"
RED = "#C85C5C"
GREY = "#7C8795"
LIGHT = "#E9EEF3"
DARK = "#263238"


# ============================================================
# Common helpers
# ============================================================

def require_files():
    required = [
        DATA_PATH, MODEL_PATH, PRED_PATH,
        METRICS_PATH, METADATA_PATH,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Required files missing:\n" + "\n".join(missing))


def configure_font():
    candidates = [
        "Noto Sans CJK JP",
        "Noto Sans JP",
        "IPAexGothic",
        "IPAGothic",
        "Yu Gothic",
        "Hiragino Sans",
        "Meiryo",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    selected = next((name for name in candidates if name in available), None)

    if selected:
        plt.rcParams["font.family"] = selected
        print("Japanese font:", selected)
    else:
        print("WARNING: Japanese font not detected.")
        print("Install Noto Sans CJK JP or IPAexGothic if Japanese text is garbled.")

    plt.rcParams.update({
        "axes.unicode_minus": False,
        "font.size": 12,
        "axes.titlesize": 17,
        "axes.labelsize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 18,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#C8D0D8",
        "axes.linewidth": 0.8,
        "grid.color": "#DCE2E8",
        "grid.alpha": 0.65,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def save_chart(fig, filename):
    # 1ファイルにつきFigureは1つ、Axesも1つだけ
    if len(fig.axes) != 1:
        raise RuntimeError(
            f"{filename}: expected exactly 1 Axes, got {len(fig.axes)}"
        )
    fig.savefig(
        OUT / filename,
        dpi=230,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print("Saved:", OUT / filename)


def new_fig():
    return plt.subplots(figsize=(10, 5.8))


def minutes_axis(ax, axis="y"):
    formatter = FuncFormatter(lambda x, _: f"{x:.0f}")
    if axis == "y":
        ax.yaxis.set_major_formatter(formatter)
    else:
        ax.xaxis.set_major_formatter(formatter)


def add_note(ax, text, loc=(0.99, 0.98)):
    ax.text(
        loc[0], loc[1], text,
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=9,
        color=DARK,
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="white",
            edgecolor="#D5DCE3",
            alpha=0.94,
        ),
    )


def quantile_summary(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "n": int(len(s)),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "p25": float(s.quantile(0.25)),
        "p75": float(s.quantile(0.75)),
        "p90": float(s.quantile(0.90)),
        "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
    }


def fmt_minutes(seconds):
    return f"{seconds / 60:.2f}分"


def safe_json(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def to_datetime(series):
    # timezone-aware / timezone-naiveの両方を許容
    return pd.to_datetime(series, errors="coerce")


# ============================================================
# Load and validate sources
# ============================================================

require_files()
OUT.mkdir(parents=True, exist_ok=True)
configure_font()

print("Loading full dataset...")
df = pd.read_parquet(DATA_PATH)

print("Loading test predictions...")
pred = pd.read_parquet(PRED_PATH)

metrics = safe_json(METRICS_PATH)
metadata = safe_json(METADATA_PATH)
onnx_report = safe_json(ONNX_REPORT_PATH)
route_mapping = safe_json(ROUTE_MAPPING_PATH) or {}

if metrics is None:
    raise FileNotFoundError(METRICS_PATH)

required_data_cols = {
    "file_date", "start_date", "scheduled_event_datetime",
    "route_id", "static_route_id", "stop_id", "event_type",
    "stop_sequence_int", "delay_seconds",
}
required_pred_cols = {
    "file_date", "route_id", "static_route_id", "stop_id",
    "stop_sequence_int", "event_type", "scheduled_event_datetime",
    "delay_seconds", "baseline_prediction_seconds",
    "model_prediction_seconds", "model_error_seconds",
    "baseline_error_seconds",
}
if not required_data_cols.issubset(df.columns):
    raise ValueError(f"Dataset missing columns: {required_data_cols - set(df.columns)}")
if not required_pred_cols.issubset(pred.columns):
    raise ValueError(f"Prediction file missing columns: {required_pred_cols - set(pred.columns)}")

df["file_date_dt"] = pd.to_datetime(df["file_date"], errors="coerce").dt.normalize()
df["scheduled_dt"] = to_datetime(df["scheduled_event_datetime"])
pred["scheduled_dt"] = to_datetime(pred["scheduled_event_datetime"])

if df["file_date_dt"].isna().any():
    raise ValueError("file_date contains unparseable values.")
if df["scheduled_dt"].isna().any() or pred["scheduled_dt"].isna().any():
    raise ValueError("scheduled_event_datetime contains unparseable values.")

# Features are derived from the scheduled event datetime in Japan local time.
# The source timestamps are Asia/Tokyo; preserve their local clock fields.
for frame in [df, pred]:
    frame["hour"] = frame["scheduled_dt"].dt.hour
    frame["weekday"] = frame["scheduled_dt"].dt.weekday
    frame["minute"] = frame["scheduled_dt"].dt.minute
    frame["month"] = frame["scheduled_dt"].dt.month
    frame["is_weekend"] = (frame["weekday"] >= 5).astype(int)

# Verify file_date split exactly matches model metadata.
train_mask = df["file_date_dt"] <= TRAIN_END
test_mask = df["file_date_dt"] >= TEST_START
train = df.loc[train_mask].copy()
test = df.loc[test_mask].copy()

if (df["file_date_dt"] > TRAIN_END).any() and (df["file_date_dt"] < TEST_START).any():
    raise AssertionError("Unexpected rows between train and test split.")

assert len(train) == EXPECTED_TRAIN_ROWS, (
    f"Train rows mismatch: {len(train)} != {EXPECTED_TRAIN_ROWS}"
)
assert len(test) == EXPECTED_TEST_ROWS, (
    f"Test rows mismatch: {len(test)} != {EXPECTED_TEST_ROWS}"
)
assert len(pred) == EXPECTED_TEST_ROWS, (
    f"Prediction rows mismatch: {len(pred)} != {EXPECTED_TEST_ROWS}"
)

# Confirm prediction error sign and values for every test row.
model_error = (
    pred["model_prediction_seconds"].to_numpy(dtype=float)
    - pred["delay_seconds"].to_numpy(dtype=float)
)
baseline_error = (
    pred["baseline_prediction_seconds"].to_numpy(dtype=float)
    - pred["delay_seconds"].to_numpy(dtype=float)
)
assert np.allclose(
    model_error,
    pred["model_error_seconds"].to_numpy(dtype=float),
    atol=1e-6,
    equal_nan=True,
), "model_error_seconds is not prediction - actual."
assert np.allclose(
    baseline_error,
    pred["baseline_error_seconds"].to_numpy(dtype=float),
    atol=1e-6,
    equal_nan=True,
), "baseline_error_seconds is not prediction - actual."

# Verify the date ranges and record file_date/start_date mismatch.
date_min = df["file_date_dt"].min()
date_max = df["file_date_dt"].max()
assert date_min == pd.Timestamp("2026-10-28")
assert date_max == pd.Timestamp("2026-12-18")

file_date_string = df["file_date_dt"].dt.strftime("%Y%m%d")
start_date_string = (
    df["start_date"].astype(str).str.replace("-", "", regex=False)
)
date_mismatch_mask = file_date_string != start_date_string
date_mismatch_rows = int(date_mismatch_mask.sum())

print("Full rows:", len(df))
print("Train rows:", len(train))
print("Test rows:", len(test))
print("file_date/start_date mismatches:", date_mismatch_rows)
print("Metrics:", json.dumps(metrics, ensure_ascii=False, indent=2))


# ============================================================
# Metrics and baseline validation
# ============================================================

required_metric_groups = ["lightgbm", "historical_median_baseline"]
for group in required_metric_groups:
    if group not in metrics:
        raise ValueError(f"Missing metric group: {group}")

for group in required_metric_groups:
    for key in [
        "mae_seconds", "rmse_seconds",
        "within_5_minutes", "within_10_minutes",
        "mean_error_seconds",
    ]:
        if key not in metrics[group]:
            raise ValueError(f"Missing {group}.{key}")

# Verify the metrics in JSON against the prediction parquet.
def calc_metrics(actual, predicted):
    error = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    absolute = np.abs(error)
    return {
        "mae_seconds": float(np.mean(absolute)),
        "rmse_seconds": float(np.sqrt(np.mean(error ** 2))),
        "within_5_minutes": float(np.mean(absolute <= 300)),
        "within_10_minutes": float(np.mean(absolute <= 600)),
        "mean_error_seconds": float(np.mean(error)),
    }

model_calc = calc_metrics(
    pred["delay_seconds"], pred["model_prediction_seconds"]
)
baseline_calc = calc_metrics(
    pred["delay_seconds"], pred["baseline_prediction_seconds"]
)

for group, calculated in [
    ("lightgbm", model_calc),
    ("historical_median_baseline", baseline_calc),
]:
    for key, value in calculated.items():
        stored = float(metrics[group][key])
        # JSON values are rounded; allow small rounding difference.
        if not math.isclose(stored, value, abs_tol=0.02, rel_tol=0.001):
            raise AssertionError(
                f"{group}.{key} mismatch: JSON={stored}, parquet={value}"
            )


# ============================================================
# Common summaries
# ============================================================

delay = df["delay_seconds"].astype(float)
delay_min = delay / 60.0
pred_actual_min = pred["delay_seconds"].astype(float) / 60.0
pred_model_min = pred["model_prediction_seconds"].astype(float) / 60.0
pred_error_min = pred["model_error_seconds"].astype(float) / 60.0

overall = quantile_summary(delay)
train_dist = quantile_summary(train["delay_seconds"])
test_dist = quantile_summary(test["delay_seconds"])

train_days = int(train["file_date_dt"].nunique())
test_days = int(test["file_date_dt"].nunique())
all_days = int(df["file_date_dt"].nunique())

train_share = len(train) / len(df) * 100
test_share = len(test) / len(df) * 100

# Weather is deliberately not used: no weather feature exists in this dataset.
weather_note = (
    "天候データは対象データセットに含まれないため、本分析には使用していない。"
)


# ============================================================
# 01. Delay distribution
# ============================================================

fig, ax = new_fig()
lower, upper = -10, 25
inside = delay_min[(delay_min >= lower) & (delay_min <= upper)]
outside_count = int(len(delay_min) - len(inside))

ax.hist(
    inside, bins=70, color=BLUE, alpha=0.82,
    edgecolor="white", linewidth=0.25,
)
ax.set_xlim(lower, upper)
ax.set_xlabel("実測遅延（分）")
ax.set_ylabel("観測件数")
ax.set_title("平均値だけでは見えない、遅延の長い裾と早着")
ax.grid(axis="y")

stats_lines = [
    ("平均", delay.mean(), RED, "-"),
    ("中央値", delay.median(), TEAL, "--"),
    ("90%点", delay.quantile(0.90), ORANGE, "-."),
    ("95%点", delay.quantile(0.95), NAVY, ":"),
]
for label, value, color, style in stats_lines:
    ax.axvline(value / 60, color=color, linestyle=style, linewidth=2,
               label=f"{label} {value / 60:.1f}分")

early_counts = {
    threshold: int((delay < threshold).sum())
    for threshold in [-600, -1800, -3600]
}
shares = {
    "早着・定刻（0以下）": float((delay <= 0).mean() * 100),
    "+5分以内": float((delay <= 300).mean() * 100),
    "+10分以内": float((delay <= 600).mean() * 100),
    "+15分超": float((delay > 900).mean() * 100),
}
note = (
    f"表示範囲外: {outside_count:,}件\n"
    f"早着<-10分: {early_counts[-600]:,}件\n"
    f"早着<-30分: {early_counts[-1800]:,}件\n"
    f"早着<-60分: {early_counts[-3600]:,}件\n"
    + "\n".join(f"{k}: {v:.1f}%" for k, v in shares.items())
)
add_note(ax, note)
ax.legend(loc="upper left", frameon=False, ncol=2)
save_chart(fig, "01_delay_distribution.png")


# ============================================================
# 02. Hour trend: weekday vs weekend
# ============================================================

fig, ax = new_fig()
colors = {0: BLUE, 1: ORANGE}
labels = {0: "平日", 1: "土日祝相当（is_weekend）"}
for weekend in [0, 1]:
    part = df[df["is_weekend"] == weekend]
    grouped = part.groupby("hour")["delay_seconds"].agg(
        median="median",
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75),
        p90=lambda x: x.quantile(0.90),
        count="count",
    ).sort_index()
    x = grouped.index.to_numpy()
    ax.fill_between(
        x, grouped["q25"].to_numpy() / 60,
        grouped["q75"].to_numpy() / 60,
        color=colors[weekend], alpha=0.15,
    )
    ax.plot(
        x, grouped["median"].to_numpy() / 60,
        color=colors[weekend], linewidth=2.5,
        marker="o", markersize=4, label=f"{labels[weekend]} 中央値",
    )
    ax.plot(
        x, grouped["p90"].to_numpy() / 60,
        color=colors[weekend], linewidth=1.6,
        linestyle="--", label=f"{labels[weekend]} 90%点",
    )

ax.set_xlabel("予定時刻の時間帯")
ax.set_ylabel("遅延（分）")
ax.set_title("時間帯によって遅延の中心と必要な余裕時間は変わる")
ax.set_xticks(range(24))
ax.grid(axis="y")
ax.legend(frameon=False, ncol=2)
save_chart(fig, "02_delay_by_hour_trend.png")


# ============================================================
# 03/04. Weekday x hour heatmaps, one Axes each
# ============================================================

weekday_labels = ["月", "火", "水", "木", "金", "土", "日"]

def draw_heatmap(pivot, filename, title, value_label, cmap, fmt):
    fig, ax = new_fig()
    arr = pivot.reindex(index=range(7), columns=range(24)).to_numpy(dtype=float)
    masked = np.ma.masked_invalid(arr)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("#E5E8EB")
    image = ax.imshow(
        masked, aspect="auto", interpolation="nearest",
        cmap=cmap_obj,
    )
    # Color scale is conveyed in the title/labels; avoid colorbar so
    # each PNG contains exactly one Axes.
    ax.set_yticks(range(7), weekday_labels)
    ax.set_xticks(range(24))
    ax.set_xlabel("時間帯")
    ax.set_ylabel("曜日")
    ax.set_title(title)
    for y in range(7):
        for x in range(24):
            value = arr[y, x]
            if np.isfinite(value):
                text_color = "white" if value > np.nanmedian(arr) else DARK
                ax.text(
                    x, y, fmt.format(value),
                    ha="center", va="center",
                    fontsize=7, color=text_color,
                )
    ax.text(
        0.99, -0.17, f"セルの値: {value_label} / 灰色: 該当データなし",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
    )
    save_chart(fig, filename)


weekday_hour = df.groupby(["weekday", "hour"])["delay_seconds"]
p90_pivot = weekday_hour.quantile(0.90).unstack("hour") / 60
draw_heatmap(
    p90_pivot,
    "03_heatmap_weekday_hour_p90.png",
    "曜日×時間帯で異なる遅延の上位側（90パーセンタイル）",
    "遅延（分）", "YlOrRd", "{:.1f}",
)

q75 = weekday_hour.quantile(0.75).unstack("hour")
q25 = weekday_hour.quantile(0.25).unstack("hour")
iqr_pivot = (q75 - q25) / 60
draw_heatmap(
    iqr_pivot,
    "04_heatmap_weekday_hour_iqr.png",
    "曜日×時間帯で異なる遅延のばらつき（IQR）",
    "IQR（分）", "PuBu", "{:.1f}",
)


# ============================================================
# 05. Daily trend and train/test split
# ============================================================

fig, ax = new_fig()
daily = df.groupby("file_date_dt")["delay_seconds"].agg(
    mean="mean",
    median="median",
    p90=lambda x: x.quantile(0.90),
    count="count",
).sort_index()

dates = daily.index
for date in dates:
    if date.weekday() >= 5:
        ax.axvspan(
            date - pd.Timedelta(hours=12),
            date + pd.Timedelta(hours=12),
            color="#EEF1F4", alpha=0.65, linewidth=0,
        )

ax.plot(dates, daily["mean"] / 60, color=RED, linewidth=1.8,
        label="平均")
ax.plot(dates, daily["median"] / 60, color=BLUE, linewidth=2.2,
        label="中央値")
ax.plot(dates, daily["p90"] / 60, color=ORANGE, linewidth=1.8,
        linestyle="--", label="90%点")

boundary = pd.Timestamp("2026-12-08")
ax.axvline(boundary, color=NAVY, linestyle=":", linewidth=2)
ax.text(
    boundary, 0.98, 
    f"テスト開始\n{len(test):,}件",
    transform=ax.get_xaxis_transform(),
    ha="left", va="top", color=NAVY, fontsize=9,
)
ax.text(
    0.02, 0.97,
    f"学習期間 {len(train):,}件（{train_days}日）",
    transform=ax.transAxes, ha="left", va="top",
    fontsize=9, color=NAVY,
)
ax.set_xlabel("観測日（file_date）")
ax.set_ylabel("遅延（分）")
ax.set_title("日ごとの遅延変動と、学習・テスト期間の分割")
ax.grid(axis="y")
ax.legend(frameon=False)
fig.autofmt_xdate()
save_chart(fig, "05_daily_trend_and_split.png")


# ============================================================
# 06/07. Stop sequence fan charts for top arrival route_id
# ============================================================

arrival = df[df["event_type"] == "arrival"].copy()
route_counts = arrival.groupby("route_id").size().sort_values(ascending=False)
top_route_ids = route_counts.head(2).index.astype(str).tolist()

if len(top_route_ids) < 2:
    raise ValueError("Not enough route_id values for route fan charts.")

# Load GTFS route names if available.
gtfs_names = {}
if GTFS_ROUTES_PATH.exists():
    gtfs = pd.read_csv(GTFS_ROUTES_PATH, dtype=str, keep_default_na=False)
    if {"route_id", "route_short_name", "route_long_name"}.issubset(gtfs.columns):
        for row in gtfs.itertuples(index=False):
            short = str(row.route_short_name).strip()
            long = str(row.route_long_name).strip()
            gtfs_names[str(row.route_id)] = " / ".join(
                x for x in [short, long] if x
            )

def route_label(route_id, route_rows):
    mapped_static = route_mapping.get(str(route_id), [])
    observed_static = sorted(
        route_rows["static_route_id"].dropna().astype(str).unique().tolist()
    )
    candidates = []
    for sid in mapped_static:
        if sid in observed_static and sid in gtfs_names:
            candidates.append(f"{sid}: {gtfs_names[sid]}")
    for sid in observed_static:
        if sid in gtfs_names and sid not in mapped_static:
            candidates.append(f"{sid}: {gtfs_names[sid]}")
    if candidates:
        return f"route_id {route_id} | " + " ; ".join(dict.fromkeys(candidates))
    return f"route_id {route_id}（GTFS路線名未照合）"

route_fan_data = {}
for route_id in top_route_ids:
    part = arrival[arrival["route_id"].astype(str) == route_id].copy()
    part["stop_sequence_int"] = pd.to_numeric(
        part["stop_sequence_int"], errors="coerce"
    )
    part = part.dropna(subset=["stop_sequence_int", "delay_seconds"])
    grouped = part.groupby("stop_sequence_int")["delay_seconds"].agg(
        median="median",
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75),
        p90=lambda x: x.quantile(0.90),
        count="count",
    ).sort_index()
    route_fan_data[route_id] = (part, grouped)

# Shared vertical axis for comparison.
all_values = []
for _, grouped in route_fan_data.values():
    all_values.extend((grouped["q25"] / 60).tolist())
    all_values.extend((grouped["p90"] / 60).tolist())
shared_ymin = float(np.nanmin(all_values))
shared_ymax = float(np.nanmax(all_values))
pad = max(0.5, (shared_ymax - shared_ymin) * 0.06)
shared_ylim = (shared_ymin - pad, shared_ymax + pad)

for index, route_id in enumerate(top_route_ids, start=1):
    part, grouped = route_fan_data[route_id]
    fig, ax = new_fig()
    x = grouped.index.to_numpy(dtype=float)
    ax.fill_between(
        x, grouped["q25"].to_numpy() / 60,
        grouped["q75"].to_numpy() / 60,
        color=BLUE, alpha=0.18, label="25〜75%点（IQR）",
    )
    ax.plot(
        x, grouped["median"].to_numpy() / 60,
        color=BLUE, linewidth=2.5, marker="o",
        markersize=3, label="中央値",
    )
    ax.plot(
        x, grouped["p90"].to_numpy() / 60,
        color=ORANGE, linewidth=2, linestyle="--",
        label="90%点",
    )
    ax.set_ylim(shared_ylim)
    ax.set_xlabel("停留所順序（stop_sequence_int）")
    ax.set_ylabel("到着イベントの遅延（分）")
    ax.set_title(
        f"停留所順序に沿って遅延の広がりは変化する：{route_label(route_id, part)}"
    )
    ax.grid(axis="y")
    ax.legend(frameon=False)
    add_note(
        ax,
        f"対象: arrival のみ\n"
        f"route_id: {route_id}\n"
        f"件数: {len(part):,}件\n"
        f"系列数: {grouped.shape[0]}停留所順序",
    )
    save_chart(fig, f"0{5 + index}_stop_sequence_fan_route{index}.png")


# ============================================================
# 08/09. Baseline vs LightGBM
# ============================================================

baseline = metrics["historical_median_baseline"]
lightgbm = metrics["lightgbm"]

fig, ax = new_fig()
metric_names = ["MAE", "RMSE"]
baseline_values = [
    baseline["mae_seconds"], baseline["rmse_seconds"]
]
model_values = [
    lightgbm["mae_seconds"], lightgbm["rmse_seconds"]
]
x = np.arange(2)
width = 0.34
bars1 = ax.bar(
    x - width / 2, np.array(baseline_values) / 60,
    width, color=GREY, label="Historical median baseline",
)
bars2 = ax.bar(
    x + width / 2, np.array(model_values) / 60,
    width, color=BLUE, label="LightGBM",
)
for i, (bval, mval) in enumerate(zip(baseline_values, model_values)):
    reduction = bval - mval
    rate = reduction / bval * 100
    ax.text(
        i + width / 2, mval / 60 + 0.08,
        f"{mval:.1f}秒\n削減 {reduction:.1f}秒（{rate:.1f}%）",
        ha="center", va="bottom", fontsize=8,
    )
for bar, val in zip(bars1, baseline_values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.08,
        f"{val:.1f}秒",
        ha="center", va="bottom", fontsize=9,
    )
ax.set_xticks(x, metric_names)
ax.set_ylabel("誤差（分）")
ax.set_title("LightGBMは中央値ベースラインより予測誤差を低減")
ax.legend(frameon=False)
ax.grid(axis="y")
save_chart(fig, "08_model_comparison_error.png")


fig, ax = new_fig()
accuracy_names = ["5分以内", "10分以内"]
baseline_acc = [
    baseline["within_5_minutes"] * 100,
    baseline["within_10_minutes"] * 100,
]
model_acc = [
    lightgbm["within_5_minutes"] * 100,
    lightgbm["within_10_minutes"] * 100,
]
x = np.arange(2)
bars1 = ax.bar(
    x - width / 2, baseline_acc, width,
    color=GREY, label="Historical median baseline",
)
bars2 = ax.bar(
    x + width / 2, model_acc, width,
    color=TEAL, label="LightGBM",
)
for i, (bval, mval) in enumerate(zip(baseline_acc, model_acc)):
    ax.text(
        i + width / 2, mval + 0.6,
        f"{mval:.2f}%\n+{mval - bval:.2f}pt",
        ha="center", va="bottom", fontsize=9,
    )
for bar, val in zip(bars1, baseline_acc):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.6,
        f"{val:.2f}%",
        ha="center", va="bottom", fontsize=9,
    )
ax.set_xticks(x, accuracy_names)
ax.set_ylabel("絶対誤差が基準以内の割合（%）")
ax.set_ylim(0, 110)
ax.set_title("5分以内・10分以内の予測割合もLightGBMが上回る")
ax.legend(frameon=False)
ax.grid(axis="y")
save_chart(fig, "09_model_comparison_accuracy.png")


# ============================================================
# 10. Feature importance aggregated to original 10 features
# ============================================================

print("Loading current joblib model for feature importance...")
pipeline = joblib.load(MODEL_PATH)
if not hasattr(pipeline, "named_steps"):
    raise TypeError("Expected sklearn Pipeline with named_steps.")

preprocessor = pipeline.named_steps["preprocessing"]
regressor = pipeline.named_steps["regressor"]

expanded_names = list(preprocessor.get_feature_names_out())
booster = regressor.booster_
gain = np.asarray(booster.feature_importance(importance_type="gain"), dtype=float)
split = np.asarray(booster.feature_importance(importance_type="split"), dtype=float)

if len(expanded_names) != len(gain) or len(gain) != len(split):
    raise AssertionError(
        f"Feature length mismatch: names={len(expanded_names)}, "
        f"gain={len(gain)}, split={len(split)}"
    )

def original_feature(expanded_name):
    name = str(expanded_name)
    for feature in CATEGORICAL_FEATURES:
        prefix = f"categorical__{feature}_"
        if name.startswith(prefix):
            return feature
    for feature in NUMERIC_FEATURES:
        if name == f"numeric__{feature}" or name.endswith(f"__{feature}"):
            return feature
    raise ValueError(f"Cannot map transformed feature: {name}")

mapped_features = [original_feature(name) for name in expanded_names]
if len(mapped_features) != len(expanded_names):
    raise AssertionError("Not all expanded features were mapped.")

importance = pd.DataFrame({
    "expanded_feature": expanded_names,
    "original_feature": mapped_features,
    "gain": gain,
    "split": split,
})
gain_sum = importance.groupby("original_feature")["gain"].sum()
split_sum = importance.groupby("original_feature")["split"].sum()

gain_sum = gain_sum.reindex(FEATURES, fill_value=0)
split_sum = split_sum.reindex(FEATURES, fill_value=0)
total_gain = float(gain_sum.sum())
if total_gain <= 0:
    raise ValueError("Total gain importance is zero.")

importance_summary = pd.DataFrame({
    "feature": FEATURES,
    "gain": gain_sum.values,
    "gain_percent": gain_sum.values / total_gain * 100,
    "split": split_sum.values,
})
importance_summary = importance_summary.sort_values("gain", ascending=True)

importance_summary.to_csv(
    OUT / "feature_importance_gain_split.csv",
    index=False,
    encoding="utf-8-sig",
)

fig, ax = new_fig()
bars = ax.barh(
    importance_summary["feature"],
    importance_summary["gain_percent"],
    color=BLUE,
)
for bar, value in zip(bars, importance_summary["gain_percent"]):
    ax.text(
        bar.get_width() + max(0.2, importance_summary["gain_percent"].max() * 0.01),
        bar.get_y() + bar.get_height() / 2,
        f"{value:.1f}%",
        va="center", fontsize=9,
    )
ax.set_xlabel("Gain重要度の構成比（%）")
ax.set_title("予測への寄与は元の10特徴量単位で集約して比較")
ax.grid(axis="x")
save_chart(fig, "10_feature_importance_gain.png")


# ============================================================
# 11. Actual vs predicted density (hexbin)
# ============================================================

fig, ax = new_fig()
x_all = pred_actual_min.to_numpy()
y_all = pred_model_min.to_numpy()
plot_min, plot_max = -10, 25
inside_mask = (
    (x_all >= plot_min) & (x_all <= plot_max)
    & (y_all >= plot_min) & (y_all <= plot_max)
)
inside_n = int(inside_mask.sum())
outside_n = int(len(pred) - inside_n)

hb = ax.hexbin(
    x_all[inside_mask], y_all[inside_mask],
    gridsize=45, mincnt=1, bins="log",
    cmap="Blues", linewidths=0.15,
)
ax.plot(
    [plot_min, plot_max], [plot_min, plot_max],
    color=RED, linestyle="--", linewidth=2,
    label="理想線 y = x",
)
ax.set_xlim(plot_min, plot_max)
ax.set_ylim(plot_min, plot_max)
ax.set_xlabel("実測遅延（分）")
ax.set_ylabel("予測遅延（分）")
ax.set_title("実測と予測の対応：対角線に近いほど予測が正確")
ax.legend(frameon=False)
ax.grid(alpha=0.25)
add_note(
    ax,
    f"全テスト件数: {len(pred):,}件\n"
    f"表示範囲内: {inside_n:,}件\n"
    f"範囲外: {outside_n:,}件",
)
save_chart(fig, "11_error_actual_vs_pred.png")


# ============================================================
# 12. Prediction error histogram
# ============================================================

fig, ax = new_fig()
err = pred_error_min.dropna()
ax.hist(
    err, bins=75, color=TEAL, alpha=0.85,
    edgecolor="white", linewidth=0.25,
)
mean_err = float(err.mean())
median_err = float(err.median())
ax.axvline(
    mean_err, color=RED, linewidth=2,
    label=f"平均誤差 {mean_err:.2f}分",
)
ax.axvline(
    median_err, color=NAVY, linewidth=2,
    linestyle="--", label=f"中央値 {median_err:.2f}分",
)
ax.axvline(0, color=DARK, linewidth=1, alpha=0.7)
ax.set_xlabel("予測誤差（分）")
ax.set_ylabel("テスト件数")
ax.set_title("予測誤差の分布：正の値は遅延を過大予測")
ax.text(
    0.02, 0.97,
    "誤差の定義：予測 − 実測\n正：過大予測 ／ 負：過小予測",
    transform=ax.transAxes, ha="left", va="top",
    fontsize=10,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
              edgecolor="#D5DCE3"),
)
ax.legend(frameon=False)
ax.grid(axis="y")
save_chart(fig, "12_error_histogram.png")


# ============================================================
# 13. MAE by hour: weekday vs weekend
# ============================================================

fig, ax = new_fig()
pred["abs_error_seconds"] = np.abs(pred["model_error_seconds"])
for weekend, color, label in [
    (0, BLUE, "平日"),
    (1, ORANGE, "土日"),
]:
    part = pred[pred["is_weekend"] == weekend]
    hourly = part.groupby("hour")["abs_error_seconds"].mean() / 60
    ax.plot(
        hourly.index, hourly.values,
        color=color, linewidth=2.4, marker="o",
        markersize=4, label=label,
    )
ax.set_xticks(range(24))
ax.set_xlabel("予定時刻の時間帯")
ax.set_ylabel("MAE（分）")
ax.set_title("予測誤差も時間帯・平日休日によって変化する")
ax.grid(axis="y")
ax.legend(frameon=False)
save_chart(fig, "13_error_mae_by_hour.png")


# ============================================================
# 14. MAE by actual delay band
# ============================================================

fig, ax = new_fig()
actual = pred["delay_seconds"].astype(float)
error = pred["model_error_seconds"].astype(float)
bands = [
    ("早着", actual < 0),
    ("0〜2分", (actual >= 0) & (actual < 120)),
    ("2〜5分", (actual >= 120) & (actual < 300)),
    ("5〜10分", (actual >= 300) & (actual < 600)),
    ("10分超", actual >= 600),
]
band_labels = []
band_mae = []
band_bias = []
band_counts = []
for label, mask in bands:
    subset_error = error[mask]
    band_labels.append(label)
    band_counts.append(int(mask.sum()))
    band_mae.append(float(subset_error.abs().mean() / 60) if mask.any() else np.nan)
    band_bias.append(float(subset_error.mean() / 60) if mask.any() else np.nan)

x = np.arange(len(band_labels))
bars = ax.bar(x, band_mae, color=[GREY, BLUE, BLUE, ORANGE, RED], width=0.65)
for i, bar in enumerate(bars):
    if not np.isfinite(band_mae[i]):
        continue
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.08,
        f"{band_mae[i]:.2f}分\n(n={band_counts[i]:,})\n"
        f"平均誤差 {band_bias[i]:+.2f}分",
        ha="center", va="bottom", fontsize=8,
    )
ax.set_xticks(x, band_labels)
ax.set_ylabel("MAE（分）")
ax.set_title("実測遅延が大きい帯で、予測誤差がどう変わるか")
ax.grid(axis="y")
save_chart(fig, "14_error_mae_by_delay_band.png")


# ============================================================
# Unknown categories: train-only vs test-only values
# ============================================================

def feature_values(frame):
    result = {}
    for feature in FEATURES:
        if feature not in frame.columns:
            raise ValueError(f"Feature missing for unknown audit: {feature}")
        result[feature] = frame[feature]
    return result

train_values = feature_values(train)
test_values = feature_values(test)

unknown_records = []
unknown_details = {}

for feature in FEATURES:
    train_set = set(train_values[feature].dropna().astype(str).unique())
    test_series = test_values[feature].astype("string")
    unknown_mask = test_series.notna() & ~test_series.astype(str).isin(train_set)
    unknown_rows = int(unknown_mask.sum())
    unknown_unique = sorted(
        test_series[unknown_mask].dropna().astype(str).unique().tolist()
    )
    unknown_records.append({
        "feature": feature,
        "unknown_test_rows": unknown_rows,
        "unknown_test_share_percent": unknown_rows / len(test) * 100,
        "unknown_unique_values": len(unknown_unique),
        "examples": " | ".join(unknown_unique[:30]),
    })
    unknown_details[feature] = {
        "rows": unknown_rows,
        "share": unknown_rows / len(test) * 100,
        "unique": len(unknown_unique),
        "examples": unknown_unique[:30],
    }

unknown_df = pd.DataFrame(unknown_records)
unknown_df.to_csv(
    OUT / "unknown_test_categories.csv",
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# Additional descriptive summaries for slide_summary.md
# ============================================================

def distribution_line(label, values):
    s = quantile_summary(values)
    return (
        f"- {label}: n={s['n']:,}, 平均={s['mean']/60:.2f}分, "
        f"中央値={s['median']/60:.2f}分, "
        f"90%点={s['p90']/60:.2f}分, "
        f"IQR={s['iqr']/60:.2f}分"
    )

outside_hist = int(((delay_min < -10) | (delay_min > 25)).sum())
early_600 = int((delay < -600).sum())
early_1800 = int((delay < -1800).sum())
early_3600 = int((delay < -3600).sum())

# Daily train/test date ranges and shares.
date_rows = (
    df.groupby("file_date_dt").size()
)
train_date_rows = date_rows[date_rows.index <= TRAIN_END]
test_date_rows = date_rows[date_rows.index >= TEST_START]

# Route fan-chart labels and sample sizes.
route_lines = []
for i, route_id in enumerate(top_route_ids, start=1):
    part, grouped = route_fan_data[route_id]
    route_lines.append(
        f"- route{i}: route_id={route_id}, arrival件数={len(part):,}, "
        f"停留所順序数={len(grouped)}, "
        f"路線表記={route_label(route_id, part)}"
    )

# Route mapping references for selected route IDs.
mapping_lines = []
for route_id in top_route_ids:
    mapping_lines.append(
        f"- route_id {route_id} -> static_route_id候補: "
        f"{route_mapping.get(str(route_id), [])}"
    )

# Feature importance ranking.
importance_rank = importance_summary.sort_values(
    "gain_percent", ascending=False
)
importance_lines = [
    f"- {row.feature}: gain構成比 {row.gain_percent:.2f}%"
    for row in importance_rank.itertuples(index=False)
]

# Baseline exact definition from training source inspection:
# predict_hierarchical_median(train, test), using BASELINE_GROUPS.
# The group hierarchy is recorded from the source file at runtime.
train_script = ROOT / "scripts/train_future_delay_model_lightgbm.py"
baseline_source_note = (
    "学習スクリプトの predict_hierarchical_median(train, test) による"
    "階層的中央値ベースライン。各段階で学習データの delay_seconds の中央値を"
    "グループ別に求め、テスト行に適用する。"
)
baseline_groups_note = "BASELINE_GROUPSの定義は学習スクリプトを参照。"
if train_script.exists():
    source = train_script.read_text(encoding="utf-8")
    import re
    match = re.search(
        r"BASELINE_GROUPS\s*=\s*(\[[\s\S]*?\])",
        source,
    )
    if match:
        baseline_groups_note = "BASELINE_GROUPS = " + match.group(1)

model_mean_error = float(metrics["lightgbm"]["mean_error_seconds"])
baseline_mean_error = float(metrics["historical_median_baseline"]["mean_error_seconds"])

summary = []
summary.append("# KyotoBusInt 最終発表用 分析グラフ・数値サマリー")
summary.append("")
summary.append("作成対象: 2026-12-23 最終発表")
summary.append("")
summary.append("## データと分割の確認")
summary.append(f"- 全体: {len(df):,}件、{date_min.date()}〜{date_max.date()}、{all_days}日")
summary.append(
    f"- 学習: {len(train):,}件（{train_share:.2f}%）、"
    f"{train_days}日、2026-10-28〜2026-12-07"
)
summary.append(
    f"- テスト: {len(test):,}件（{test_share:.2f}%）、"
    f"{test_days}日、2026-12-08〜2026-12-18"
)
summary.append(
    f"- file_date/start_dateが一致しない行: {date_mismatch_rows:,}件 "
    f"（start_dateはYYYYMMDDに正規化して比較）"
)
summary.append(
    f"- 学習/テスト件数assert: PASS（{EXPECTED_TRAIN_ROWS:,} / {EXPECTED_TEST_ROWS:,}）"
)
summary.append("")
summary.append("### 遅延分布の学習・テスト差")
summary.append(distribution_line("全体", df["delay_seconds"]))
summary.append(distribution_line("学習", train["delay_seconds"]))
summary.append(distribution_line("テスト", test["delay_seconds"]))
summary.append("")
summary.append("## Baselineの定義と平均誤差の符号")
summary.append(f"- Baseline名: `historical_median_baseline`")
summary.append(f"- 定義: {baseline_source_note}")
summary.append(f"- グループ階層: `{baseline_groups_note}`")
summary.append("- 評価誤差の符号: `予測値 − 実測値`。学習スクリプトの `errors = y_pred - y_true` およびテスト予測列との全件assertで確認。")
summary.append(
    f"- LightGBM平均誤差: {model_mean_error:+.2f}秒 "
    f"（{model_mean_error/60:+.3f}分）。正なので平均的に過大予測。"
)
summary.append(
    f"- Baseline平均誤差: {baseline_mean_error:+.2f}秒 "
    f"（{baseline_mean_error/60:+.3f}分）。"
)
summary.append("")
summary.append("## 評価指標")
for group in required_metric_groups:
    m = metrics[group]
    summary.append(
        f"- {group}: MAE={m['mae_seconds']:.2f}秒, "
        f"RMSE={m['rmse_seconds']:.2f}秒, "
        f"5分以内={m['within_5_minutes']*100:.2f}%, "
        f"10分以内={m['within_10_minutes']*100:.2f}%, "
        f"平均誤差={m['mean_error_seconds']:+.2f}秒"
    )
summary.append("")
summary.append("## 未知カテゴリ・未知値")
summary.append(
    "学習期間の各特徴量のユニーク値集合に存在せず、テスト期間に出現した値を未知値として数えた。"
    "数値特徴量も同じ値集合方式で確認している。"
)
for row in unknown_records:
    summary.append(
        f"- {row['feature']}: {row['unknown_test_rows']:,}件 "
        f"（{row['unknown_test_share_percent']:.3f}%）、"
        f"未知ユニーク値={row['unknown_unique_values']:,}。"
        f"例: {row['examples'] or 'なし'}"
    )
summary.append("")
summary.append("## 路線別停留所順序グラフ")
summary.extend(route_lines)
summary.extend(mapping_lines)
summary.append(
    "- 路線順位は全体データの `event_type == 'arrival'` における `route_id` 件数順。"
)
summary.append(
    "- 日本語路線名はroute_mappingのroute_id→static_route_id候補と、"
    "観測行のstatic_route_idを照合したうえでGTFS routes.txtに結合。"
)
summary.append("")
summary.append("## 特徴量重要度（gain）")
summary.extend(importance_lines)
summary.append(
    "- OneHotEncoder展開後の718列を元の10特徴量へ集約。"
    "gainとsplitの両方を `feature_importance_gain_split.csv` に保存。"
)
summary.append("")
summary.append("## 14枚のグラフ一覧・発表メッセージ案")
chart_notes = [
    ("01_delay_distribution.png",
     f"表示範囲外{outside_hist:,}件。<-10分={early_600:,}件、"
     f"<-30分={early_1800:,}件、<-60分={early_3600:,}件。"
     f"平均{overall['mean']/60:.2f}分、中央値{overall['median']/60:.2f}分、"
     f"90%点{overall['p90']/60:.2f}分。",
     "平均だけでは、遅延の長い裾や早着の存在を捉えきれない。"),
    ("02_delay_by_hour_trend.png",
     "平日・休日別に時間帯ごとの中央値、IQR、90%点を比較。",
     "時間帯と曜日によって、必要な余裕時間は一様ではない。"),
    ("03_heatmap_weekday_hour_p90.png",
     "曜日×時間帯ごとの90パーセンタイル遅延。空白は該当データなし。",
     "遅延の上位側が大きくなる曜日・時間帯を特定できる。"),
    ("04_heatmap_weekday_hour_iqr.png",
     "曜日×時間帯ごとのIQR。空白は該当データなし。",
     "遅延水準だけでなく、ばらつきが大きい時間帯も異なる。"),
    ("05_daily_trend_and_split.png",
     f"日別平均・中央値・90%点。学習{len(train):,}件、テスト{len(test):,}件。",
     "日ごとの変動を踏まえ、時系列順に分けたテストで性能を評価した。"),
    ("06_stop_sequence_fan_route1.png",
     route_lines[0],
     "同一路線でも停留所順序によって遅延の広がり方が異なる。"),
    ("07_stop_sequence_fan_route2.png",
     route_lines[1],
     "路線ごとに停留所順序別の遅延傾向を比較できる。"),
    ("08_model_comparison_error.png",
     f"MAE {baseline['mae_seconds']:.2f}→{lightgbm['mae_seconds']:.2f}秒、"
     f"RMSE {baseline['rmse_seconds']:.2f}→{lightgbm['rmse_seconds']:.2f}秒。",
     "LightGBMは階層的中央値ベースラインより誤差を低減した。"),
    ("09_model_comparison_accuracy.png",
     f"5分以内 {baseline['within_5_minutes']*100:.2f}→{lightgbm['within_5_minutes']*100:.2f}%。",
     "一定の誤差範囲に収まる割合もベースラインを上回った。"),
    ("10_feature_importance_gain.png",
     "元の10特徴量単位に集約したgain重要度。",
     "モデルが利用した情報の相対的な寄与を確認できる。"),
    ("11_error_actual_vs_pred.png",
     f"表示範囲内{inside_n:,}件、範囲外{outside_n:,}件。",
     "理想線からのずれが、予測の誤差を示す。"),
    ("12_error_histogram.png",
     f"予測−実測。平均誤差{mean_err:.2f}分、中央値{median_err:.2f}分。",
     "誤差の符号と分布を確認し、過大・過小予測の偏りを把握する。"),
    ("13_error_mae_by_hour.png",
     "テストデータの平日・休日別、時間帯別MAE。",
     "予測精度にも時間帯・曜日による違いがある。"),
    ("14_error_mae_by_delay_band.png",
     "実測遅延帯別MAE、件数、平均誤差。",
     "大きな遅延帯での予測誤差と偏りを確認する。"),
]
for filename, fact, message in chart_notes:
    summary.append(f"### {filename}")
    summary.append(f"- 読み取れる事実: {fact}")
    summary.append(f"- 発表メッセージ案: {message}")

summary.append("")
summary.append("## データ上の制約・注意")
summary.append(f"- {weather_note}")
summary.append("- `file_date`を学習・テスト分割と日別集計に使用。`start_date`は別項目として不一致件数を記録。")
summary.append("- 停留所順序グラフは到着イベントのみ。route_idとstatic_route_idは別IDとして扱った。")
summary.append("- 特徴量重要度はモデル内のgainに基づく相対値であり、因果効果を意味しない。")
summary.append("- 予測性能は指定されたテスト期間の評価であり、将来の全期間で同じ性能を保証するものではない。")
summary.append("")
summary.append("## ONNX検証情報")
if onnx_report:
    summary.append("```json")
    summary.append(json.dumps(onnx_report, ensure_ascii=False, indent=2))
    summary.append("```")
else:
    summary.append("- onnx_export_report.jsonは見つからなかった。")
summary.append("")
summary.append("## 出力ファイル")
summary.append("- PNG 14枚（各ファイル1図・1 Axes）")
summary.append("- `feature_importance_gain_split.csv`")
summary.append("- `unknown_test_categories.csv`")
summary.append("- `slide_summary.md`")

(OUT / "slide_summary.md").write_text(
    "\n".join(summary) + "\n",
    encoding="utf-8",
)

print("\n" + "=" * 72)
print("GENERATION COMPLETE")
print("=" * 72)
print("Output directory:", OUT)
print("PNG count:", len(list(OUT.glob("*.png"))))
print("Train/test:", len(train), len(test))
print("Date mismatch rows:", date_mismatch_rows)
print("Top arrival route IDs:", top_route_ids)
print("Summary:", OUT / "slide_summary.md")
