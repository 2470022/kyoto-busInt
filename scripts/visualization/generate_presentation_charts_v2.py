from __future__ import annotations

import ast
import json
import re
import warnings
from pathlib import Path

import matplotlib_fontja  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.colors import Normalize


# ============================================================
# 0. Paths and configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data/analytics/ml/vehicle_stop_delay_dataset/"
    "stop_delay_dataset.parquet"
)
MODEL_DIR = ROOT / "data/analytics/ml/future_delay_model_lightgbm"

MODEL_PATH = MODEL_DIR / "future_delay_model.joblib"
PREDICTIONS_PATH = MODEL_DIR / "test_predictions.parquet"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
ONNX_REPORT_PATH = MODEL_DIR / "onnx_export_report.json"

ROUTE_MAPPING_PATH = (
    ROOT / "data/exports/future_delay_model_v1/route_mapping.json"
)
ROUTES_PATH = ROOT / "data/processed/static_gtfs/current/routes.txt"

TRAIN_SCRIPT_PATH = ROOT / "scripts/train_future_delay_model_lightgbm.py"

# 既存の outputs/presentation_charts は使用しない
OUT_DIR = ROOT / "outputs/presentation_charts_20261223"

TRAIN_END = pd.Timestamp("2026-12-07")
TEST_START = pd.Timestamp("2026-12-08")

EXPECTED_TRAIN_ROWS = 236_115
EXPECTED_TEST_ROWS = 68_292

FEATURES = [
    "route_id",
    "static_route_id",
    "stop_id",
    "event_type",
    "stop_sequence_int",
    "weekday",
    "hour",
    "minute",
    "month",
    "is_weekend",
]

CATEGORICAL_FEATURES = [
    "route_id",
    "static_route_id",
    "stop_id",
    "event_type",
]

WEEKDAY_LABELS = ["月", "火", "水", "木", "金", "土", "日"]

COLORS = {
    "blue": "#3568A8",
    "orange": "#E58B35",
    "green": "#3A9675",
    "red": "#D9534F",
    "purple": "#8172B3",
    "gray": "#777777",
    "light_blue": "#A9C5E8",
    "light_orange": "#F3D0A6",
}

DPI = 220
FIGSIZE = (10, 5.8)

warnings.filterwarnings("ignore", category=FutureWarning)

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 17,
    "axes.labelsize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 17,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


# ============================================================
# 1. Utility functions
# ============================================================

def require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"{description} が見つかりません: {path}"
        )


def save_figure(fig: plt.Figure, filename: str) -> None:
    path = OUT_DIR / filename
    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"[PNG] {path.relative_to(ROOT)}")


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linestyle="--")
    ax.set_axisbelow(True)


def minutes(seconds):
    return np.asarray(seconds, dtype=float) / 60.0


def fmt_minutes(value: float) -> str:
    return f"{value:.1f}分"


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def safe_json(path: Path) -> dict:
    require_file(path, path.name)
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def parse_date_column(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    scheduled_event_datetime からモデルの時間特徴量を生成する。
    """
    dt = pd.to_datetime(df["scheduled_event_datetime"])

    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert("Asia/Tokyo")

    result = df.copy()
    result["weekday"] = dt.dt.weekday
    result["hour"] = dt.dt.hour
    result["minute"] = dt.dt.minute
    result["month"] = dt.dt.month
    result["is_weekend"] = (dt.dt.weekday >= 5).astype(int)

    return result


def route_name_for(route_id: str, static_ids: list[str], routes_df):
    """
    route_id と static_route_id を混同せず、
    static_route_id を GTFS routes.route_id と照合する。
    """
    if routes_df is None:
        return f"route_id {route_id}"

    names = []

    for sid in sorted(set(str(x) for x in static_ids if pd.notna(x))):
        matched = routes_df[routes_df["route_id"].astype(str) == sid]

        if matched.empty:
            continue

        row = matched.iloc[0]
        short_name = str(row.get("route_short_name", "")).strip()
        long_name = str(row.get("route_long_name", "")).strip()

        if short_name and short_name not in ["nan", "　"]:
            names.append(f"{short_name}（{long_name}）")
        elif long_name and long_name != "nan":
            names.append(long_name)

    names = list(dict.fromkeys(names))

    if names:
        return " / ".join(names)

    return f"route_id {route_id}（GTFS名称なし）"


def get_baseline_definition() -> str:
    """
    学習スクリプトから BASELINE_GROUPS を読み取る。
    """
    if not TRAIN_SCRIPT_PATH.exists():
        return (
            "historical_median_baseline。"
            "学習データのみを用いる階層的中央値Baseline。"
            "具体的なグループキーはソース未確認。"
        )

    source = TRAIN_SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    groups = None

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "BASELINE_GROUPS":
                    try:
                        groups = ast.literal_eval(node.value)
                    except Exception:
                        groups = None

    if groups is not None:
        return (
            "historical_median_baseline。"
            "学習データ内で BASELINE_GROUPS の順に中央値を計算する"
            f"階層的中央値Baseline。グループキー: {groups}"
        )

    return (
        "historical_median_baseline。"
        "学習データのみを使った階層的中央値Baseline。"
        "BASELINE_GROUPS の自動読み取りはできませんでした。"
    )


# ============================================================
# 2. Load and audit actual files
# ============================================================

def main():
    print("===== INPUT FILE CHECK =====")

    for path, label in [
        (DATA_PATH, "全体データ"),
        (MODEL_PATH, "学習済みモデル"),
        (PREDICTIONS_PATH, "テスト予測"),
        (METRICS_PATH, "評価指標"),
        (METADATA_PATH, "メタデータ"),
        (ONNX_REPORT_PATH, "ONNX検証"),
        (ROUTE_MAPPING_PATH, "路線対応表"),
    ]:
        require_file(path, label)
        print(f"[OK] {label}: {path.relative_to(ROOT)}")

    # 既存の出力先があれば停止する
    if OUT_DIR.exists():
        raise FileExistsError(
            f"出力先が既に存在します。既存データを保護するため停止します: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    print("\n===== LOAD DATA =====")

    df = pl.read_parquet(DATA_PATH).to_pandas()
    predictions = pl.read_parquet(PREDICTIONS_PATH).to_pandas()

    metrics = safe_json(METRICS_PATH)
    metadata = safe_json(METADATA_PATH)
    onnx_report = safe_json(ONNX_REPORT_PATH)

    with ROUTE_MAPPING_PATH.open(encoding="utf-8") as f:
        route_mapping = json.load(f)

    routes_df = None
    if ROUTES_PATH.exists():
        routes_df = pd.read_csv(
            ROUTES_PATH,
            dtype=str,
            encoding="utf-8",
        )

    print("Dataset:", df.shape)
    print("Predictions:", predictions.shape)
    print("Metrics:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    print("\nDataset columns:")
    print(df.dtypes.to_string())

    print("\nPrediction columns:")
    print(predictions.dtypes.to_string())

    assert len(df) == 304_407, f"Unexpected dataset rows: {len(df)}"
    assert len(predictions) == EXPECTED_TEST_ROWS

    # 日付列
    df["file_date"] = parse_date_column(df["file_date"]).dt.normalize()
    df["start_date_parsed"] = pd.to_datetime(
        df["start_date"].astype(str),
        format="%Y%m%d",
        errors="coerce",
    ).dt.normalize()

    df["scheduled_event_datetime"] = pd.to_datetime(
        df["scheduled_event_datetime"]
    )

    # file_date 基準で学習・テストを再構成
    train_mask = df["file_date"] <= TRAIN_END
    test_mask = df["file_date"] >= TEST_START

    train = df.loc[train_mask].copy()
    test = df.loc[test_mask].copy()

    assert len(train) == EXPECTED_TRAIN_ROWS, (
        f"Train rows mismatch: {len(train)}"
    )
    assert len(test) == EXPECTED_TEST_ROWS, (
        f"Test rows mismatch: {len(test)}"
    )
    assert len(train) + len(test) == len(df)

    # 期間の重複・欠落がないこと
    assert not (train["file_date"] >= TEST_START).any()
    assert not (test["file_date"] <= TRAIN_END).any()

    # file_date と start_date のズレ
    date_mismatch = (
        df["file_date"].notna()
        & df["start_date_parsed"].notna()
        & (df["file_date"] != df["start_date_parsed"])
    )
    mismatch_count = int(date_mismatch.sum())

    print("\n===== DATE SPLIT AUDIT =====")
    print("Train rows:", len(train))
    print("Test rows:", len(test))
    print("file_date/start_date mismatch:", mismatch_count)

    # 時間特徴量生成
    df = derive_features(df)
    train = derive_features(train)
    test = derive_features(test)

    # 予測結果の誤差符号を検証
    pred = predictions.copy()
    pred["scheduled_event_datetime"] = pd.to_datetime(
        pred["scheduled_event_datetime"]
    )

    actual = pred["delay_seconds"].to_numpy(dtype=float)
    model_pred = pred["model_prediction_seconds"].to_numpy(dtype=float)
    baseline_pred = pred["baseline_prediction_seconds"].to_numpy(dtype=float)

    model_error = pred["model_error_seconds"].to_numpy(dtype=float)
    baseline_error = pred["baseline_error_seconds"].to_numpy(dtype=float)

    assert np.allclose(model_error, model_pred - actual, atol=1e-5)
    assert np.allclose(baseline_error, baseline_pred - actual, atol=1e-5)

    print("[OK] model_error_seconds = prediction - actual")
    print("[OK] baseline_error_seconds = prediction - actual")

    # メタデータ件数との照合
    assert int(metadata["train_rows"]) == len(train)
    assert int(metadata["test_rows"]) == len(test)

    # 評価指標の確認
    model_metrics = metrics["lightgbm"]
    baseline_metrics = metrics["historical_median_baseline"]

    print("\n===== METRICS =====")
    print("LightGBM:", model_metrics)
    print("Baseline:", baseline_metrics)
    print("ONNX:", onnx_report)

    # 共通集計用のデータ
    df["delay_minutes"] = minutes(df["delay_seconds"])
    train["delay_minutes"] = minutes(train["delay_seconds"])
    test["delay_minutes"] = minutes(test["delay_seconds"])

    pred["actual_minutes"] = minutes(actual)
    pred["model_minutes"] = minutes(model_pred)
    pred["baseline_minutes"] = minutes(baseline_pred)
    pred["error_minutes"] = minutes(model_error)

    pred["hour"] = pred["scheduled_event_datetime"].dt.hour
    pred["weekday"] = pred["scheduled_event_datetime"].dt.weekday
    pred["is_weekend"] = (pred["weekday"] >= 5).astype(int)

    # route_mapping は route_id -> [static_route_id, ...]
    print("\n===== ROUTE MAPPING =====")
    print("Mapping entries:", len(route_mapping))

    # ========================================================
    # 3. Unknown categories / values
    # ========================================================

    unknown_rows = []

    for feature in FEATURES:
        train_values = set(train[feature].dropna().unique().tolist())
        test_values = test[feature]

        unknown_mask = (
            test_values.notna()
            & ~test_values.isin(train_values)
        )

        count = int(unknown_mask.sum())
        unique_values = test_values[unknown_mask].astype(str).unique().tolist()

        unknown_rows.append({
            "feature": feature,
            "unknown_test_rows": count,
            "unknown_test_ratio": count / len(test),
            "unknown_unique_values": len(unique_values),
            "unknown_values_sample": " | ".join(unique_values[:30]),
        })

    unknown_df = pd.DataFrame(unknown_rows)
    unknown_df.to_csv(
        OUT_DIR / "unknown_test_categories.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # 4. 01 Delay distribution
    # ========================================================

    delay = df["delay_seconds"].to_numpy(dtype=float)
    delay_min = minutes(delay)

    mean_val = float(np.mean(delay_min))
    median_val = float(np.median(delay_min))
    p90 = float(np.percentile(delay_min, 90))
    p95 = float(np.percentile(delay_min, 95))

    in_range = (delay_min >= -10) & (delay_min <= 25)
    outside_count = int((~in_range).sum())

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.hist(
        delay_min[in_range],
        bins=70,
        color=COLORS["blue"],
        alpha=0.85,
        edgecolor="white",
    )

    for value, label, color, linestyle in [
        (mean_val, f"平均 {mean_val:.1f}分", COLORS["red"], "-"),
        (median_val, f"中央値 {median_val:.1f}分", COLORS["green"], "-"),
        (p90, f"90%点 {p90:.1f}分", COLORS["orange"], "--"),
        (p95, f"95%点 {p95:.1f}分", COLORS["purple"], "--"),
    ]:
        ax.axvline(
            value,
            color=color,
            linestyle=linestyle,
            linewidth=2,
            label=label,
        )

    early = int((delay <= 0).sum())
    within5 = int(((delay > 0) & (delay <= 300)).sum())
    within10 = int(((delay > 0) & (delay <= 600)).sum())
    over15 = int((delay > 900).sum())

    extreme_600 = int((delay < -600).sum())
    extreme_1800 = int((delay < -1800).sum())
    extreme_3600 = int((delay < -3600).sum())

    note = (
        f"早着・定刻（0以下）: {pct(early / len(delay))}\n"
        f"0超〜+5分: {pct(within5 / len(delay))}\n"
        f"+5超〜+10分: {pct((within10 - within5) / len(delay))}\n"
        f"+15分超: {pct(over15 / len(delay))}\n\n"
        f"表示範囲外: {outside_count:,}件\n"
        f"早着<-10分: {extreme_600:,}件\n"
        f"早着<-30分: {extreme_1800:,}件\n"
        f"早着<-60分: {extreme_3600:,}件"
    )

    ax.text(
        0.98, 0.97, note,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.92),
    )

    ax.set_title("平均だけでは見えない、遅延時間の大きなばらつき")
    ax.set_xlabel("遅延時間（分）")
    ax.set_ylabel("観測件数")
    ax.set_xlim(-10, 25)
    ax.legend(loc="upper left")
    style_axis(ax)

    save_figure(fig, "01_delay_distribution.png")

    # ========================================================
    # 5. 02 Hourly trend: weekday vs weekend
    # ========================================================

    fig, ax = plt.subplots(figsize=FIGSIZE)

    for weekend, label, color in [
        (0, "平日", COLORS["blue"]),
        (1, "土日", COLORS["orange"]),
    ]:
        subset = df[df["is_weekend"] == weekend]

        grouped = subset.groupby("hour")["delay_minutes"]

        stats = grouped.agg(
            median="median",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
            p90=lambda x: x.quantile(0.90),
        )

        x = stats.index.to_numpy()

        ax.plot(
            x,
            stats["median"],
            color=color,
            linewidth=2.3,
            marker="o",
            markersize=4,
            label=f"{label} 中央値",
        )

        ax.fill_between(
            x,
            stats["q25"],
            stats["q75"],
            color=color,
            alpha=0.16,
            label=f"{label} IQR（25〜75%）",
        )

        ax.plot(
            x,
            stats["p90"],
            color=color,
            linestyle="--",
            linewidth=1.5,
            alpha=0.9,
            label=f"{label} 90%点",
        )

    ax.set_title("時間帯によって遅延の中央値とばらつきは変わる")
    ax.set_xlabel("時刻（時）")
    ax.set_ylabel("遅延時間（分）")
    ax.set_xticks(range(5, 24))
    ax.legend(ncol=2)
    style_axis(ax)

    save_figure(fig, "02_delay_by_hour_trend.png")

    # ========================================================
    # 6. 03 / 04 Heatmaps
    # ========================================================

    heat = (
        df.groupby(["weekday", "hour"])["delay_minutes"]
        .agg(
            p90=lambda x: x.quantile(0.90),
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )
    heat["iqr"] = heat["q75"] - heat["q25"]

    def draw_heatmap(value_col: str, title: str, filename: str, cbar_label: str):
        matrix = heat.pivot(
            index="weekday",
            columns="hour",
            values=value_col,
        ).reindex(index=range(7), columns=range(24))

        values = matrix.to_numpy(dtype=float)
        masked = np.ma.masked_invalid(values)

        fig, ax = plt.subplots(figsize=FIGSIZE)

        cmap = plt.get_cmap("YlOrRd").copy()
        cmap.set_bad("#E5E5E5")

        im = ax.imshow(
            masked,
            aspect="auto",
            cmap=cmap,
            interpolation="nearest",
        )

        ax.set_title(title)
        ax.set_xlabel("時刻（時）")
        ax.set_ylabel("曜日")
        ax.set_yticks(range(7))
        ax.set_yticklabels(WEEKDAY_LABELS)
        ax.set_xticks(range(24))
        ax.set_xticklabels([str(x) for x in range(24)])

        for i in range(7):
            for j in range(24):
                value = values[i, j]
                if np.isfinite(value):
                    ax.text(
                        j, i, f"{value:.1f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="#222222",
                    )

        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label(cbar_label)

        save_figure(fig, filename)

    draw_heatmap(
        "p90",
        "曜日・時間帯によって遅延の大きさは異なる",
        "03_heatmap_weekday_hour_p90.png",
        "90パーセンタイル遅延（分）",
    )

    draw_heatmap(
        "iqr",
        "遅延のばらつきが大きい曜日・時間帯を特定する",
        "04_heatmap_weekday_hour_iqr.png",
        "IQR（分）",
    )

    # ========================================================
    # 7. 05 Daily trend and split
    # ========================================================

    daily = (
        df.groupby("file_date")["delay_minutes"]
        .agg(
            mean="mean",
            median="median",
            p90=lambda x: x.quantile(0.90),
        )
        .reset_index()
        .sort_values("file_date")
    )

    fig, ax = plt.subplots(figsize=FIGSIZE)

    for date in daily["file_date"]:
        if date.weekday() >= 5:
            ax.axvspan(
                date,
                date + pd.Timedelta(days=1),
                color="#E8EEF5",
                alpha=0.45,
                linewidth=0,
            )

    ax.plot(
        daily["file_date"],
        daily["mean"],
        label="平均",
        color=COLORS["blue"],
        linewidth=1.8,
    )
    ax.plot(
        daily["file_date"],
        daily["median"],
        label="中央値",
        color=COLORS["green"],
        linewidth=1.8,
    )
    ax.plot(
        daily["file_date"],
        daily["p90"],
        label="90%点",
        color=COLORS["red"],
        linewidth=1.8,
    )

    boundary = pd.Timestamp("2026-12-08")
    ax.axvline(
        boundary,
        color="#333333",
        linestyle="--",
        linewidth=2,
    )

    ymax = ax.get_ylim()[1]
    ax.text(
        pd.Timestamp("2026-11-15"),
        ymax * 0.94,
        f"学習期間\n{len(train):,}件",
        ha="center",
        va="top",
        fontsize=10,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
    )
    ax.text(
        pd.Timestamp("2026-12-13"),
        ymax * 0.94,
        f"テスト期間\n{len(test):,}件",
        ha="center",
        va="top",
        fontsize=10,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
    )

    ax.set_title("日ごとに遅延状況は変化し、テスト期間を分離して評価")
    ax.set_xlabel("日付")
    ax.set_ylabel("遅延時間（分）")
    ax.legend()
    fig.autofmt_xdate()
    style_axis(ax)

    save_figure(fig, "05_daily_trend_and_split.png")

    # ========================================================
    # 8. 06 / 07 Stop sequence fan charts
    # ========================================================

    arrival = df[df["event_type"] == "arrival"].copy()

    route_counts = (
        arrival.groupby("route_id")
        .size()
        .sort_values(ascending=False)
    )

    selected_route_ids = route_counts.head(2).index.astype(str).tolist()

    if len(selected_route_ids) < 2:
        raise ValueError("arrival の route_id が2路線未満です。")

    route_stats = {}

    for route_id in selected_route_ids:
        subset = arrival[arrival["route_id"].astype(str) == route_id]

        stats = (
            subset.groupby("stop_sequence_int")["delay_minutes"]
            .agg(
                median="median",
                q25=lambda x: x.quantile(0.25),
                q75=lambda x: x.quantile(0.75),
                p90=lambda x: x.quantile(0.90),
                count="count",
            )
            .reset_index()
            .sort_values("stop_sequence_int")
        )

        route_stats[route_id] = (stats, subset)

    common_ymin = min(
        float(x[0]["q25"].min())
        for x in route_stats.values()
    )
    common_ymax = max(
        float(x[0]["p90"].max())
        for x in route_stats.values()
    )

    padding = max(1.0, (common_ymax - common_ymin) * 0.08)
    common_ylim = (common_ymin - padding, common_ymax + padding)

    for index, route_id in enumerate(selected_route_ids, start=1):
        stats, subset = route_stats[route_id]

        static_ids = (
            subset["static_route_id"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        name = route_name_for(route_id, static_ids, routes_df)

        fig, ax = plt.subplots(figsize=FIGSIZE)

        x = stats["stop_sequence_int"].to_numpy()

        ax.fill_between(
            x,
            stats["q25"],
            stats["q75"],
            color=COLORS["light_blue"],
            alpha=0.55,
            label="IQR（25〜75%）",
        )

        ax.plot(
            x,
            stats["median"],
            color=COLORS["blue"],
            linewidth=2.3,
            marker="o",
            markersize=3,
            label="中央値",
        )

        ax.plot(
            x,
            stats["p90"],
            color=COLORS["red"],
            linestyle="--",
            linewidth=1.8,
            label="90%点",
        )

        ax.set_ylim(common_ylim)
        ax.set_title(
            f"停留所順序に沿って遅延の広がりを確認\n"
            f"route_id={route_id}｜{name}"
        )
        ax.set_xlabel("停留所順序（stop_sequence_int）")
        ax.set_ylabel("到着遅延（分）")
        ax.legend()

        ax.text(
            0.98, 0.03,
            f"arrivalのみ｜{len(subset):,}件\n"
            f"static_route_id: {', '.join(static_ids)}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
        )

        style_axis(ax)

        filename = (
            "06_stop_sequence_fan_route1.png"
            if index == 1
            else "07_stop_sequence_fan_route2.png"
        )
        save_figure(fig, filename)

    # ========================================================
    # 9. 08 Model error comparison
    # ========================================================

    metric_names = ["MAE", "RMSE"]
    baseline_values = [
        baseline_metrics["mae_seconds"],
        baseline_metrics["rmse_seconds"],
    ]
    model_values = [
        model_metrics["mae_seconds"],
        model_metrics["rmse_seconds"],
    ]

    x = np.arange(2)
    width = 0.34

    fig, ax = plt.subplots(figsize=FIGSIZE)

    b1 = ax.bar(
        x - width / 2,
        baseline_values,
        width,
        color=COLORS["gray"],
        label="階層的中央値Baseline",
    )
    b2 = ax.bar(
        x + width / 2,
        model_values,
        width,
        color=COLORS["blue"],
        label="LightGBM",
    )

    for i, (base, model) in enumerate(zip(baseline_values, model_values)):
        reduction = base - model
        reduction_pct = reduction / base * 100

        ax.text(
            i + width / 2,
            model + max(baseline_values) * 0.025,
            f"{model:.1f}秒\n"
            f"削減 {reduction:.1f}秒（{reduction_pct:.1f}%）",
            ha="center",
            va="bottom",
            fontsize=9,
        )

        ax.text(
            i - width / 2,
            base + max(baseline_values) * 0.025,
            f"{base:.1f}秒",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylabel("誤差（秒）")
    ax.set_title("LightGBMはBaselineより予測誤差を小さくした")
    ax.legend()
    style_axis(ax)

    save_figure(fig, "08_model_comparison_error.png")

    # ========================================================
    # 10. 09 Model accuracy comparison
    # ========================================================

    labels = ["誤差5分以内", "誤差10分以内"]

    baseline_acc = [
        baseline_metrics["within_5_minutes"] * 100,
        baseline_metrics["within_10_minutes"] * 100,
    ]
    model_acc = [
        model_metrics["within_5_minutes"] * 100,
        model_metrics["within_10_minutes"] * 100,
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE)

    x = np.arange(2)
    width = 0.34

    ax.bar(
        x - width / 2,
        baseline_acc,
        width,
        color=COLORS["gray"],
        label="階層的中央値Baseline",
    )
    ax.bar(
        x + width / 2,
        model_acc,
        width,
        color=COLORS["green"],
        label="LightGBM",
    )

    for i in range(2):
        improvement = model_acc[i] - baseline_acc[i]

        ax.text(
            i - width / 2,
            baseline_acc[i] + 0.8,
            f"{baseline_acc[i]:.2f}%",
            ha="center",
            fontsize=9,
        )
        ax.text(
            i + width / 2,
            model_acc[i] + 0.8,
            f"{model_acc[i]:.2f}%\n"
            f"+{improvement:.2f}ポイント",
            ha="center",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("割合（%）")
    ax.set_ylim(0, 110)
    ax.set_title("許容誤差内に収まる割合もLightGBMが上回る")
    ax.legend()
    style_axis(ax)

    save_figure(fig, "09_model_comparison_accuracy.png")

    # ========================================================
    # 11. 10 Feature importance: gain and split
    # ========================================================

    import joblib

    pipeline = joblib.load(MODEL_PATH)

    preprocessing = pipeline.named_steps["preprocessing"]
    regressor = pipeline.named_steps["regressor"]
    booster = regressor.booster_

    feature_names = preprocessing.get_feature_names_out()
    gain_values = booster.feature_importance(importance_type="gain")
    split_values = booster.feature_importance(importance_type="split")

    assert len(feature_names) == len(gain_values)
    assert len(feature_names) == 718, (
        f"想定外の展開特徴量数: {len(feature_names)}"
    )

    aggregated = {
        feature: {"gain": 0.0, "split": 0.0}
        for feature in FEATURES
    }

    def original_feature(name: str):
        for feature in FEATURES:
            if (
                name.startswith(f"categorical__{feature}_")
                or name == f"numeric__{feature}"
                or name.startswith(f"numeric__{feature}_")
                or name == feature
                or name.startswith(f"{feature}_")
            ):
                return feature
        return None

    unmapped = []

    for name, gain, split in zip(
        feature_names,
        gain_values,
        split_values,
    ):
        original = original_feature(str(name))

        if original is None:
            unmapped.append(str(name))
            continue

        aggregated[original]["gain"] += float(gain)
        aggregated[original]["split"] += float(split)

    if unmapped:
        raise ValueError(
            "元特徴量に対応付けできない展開列があります: "
            + ", ".join(unmapped[:20])
        )

    gain_total = sum(x["gain"] for x in aggregated.values())
    split_total = sum(x["split"] for x in aggregated.values())

    assert np.isclose(
        gain_total,
        float(np.sum(gain_values)),
        rtol=1e-6,
        atol=1e-4,
    )
    assert np.isclose(
        split_total,
        float(np.sum(split_values)),
        rtol=1e-6,
        atol=1e-4,
    )

    importance_df = pd.DataFrame([
        {
            "feature": feature,
            "gain": values["gain"],
            "gain_ratio": (
                values["gain"] / gain_total if gain_total else 0
            ),
            "split": values["split"],
            "split_ratio": (
                values["split"] / split_total if split_total else 0
            ),
        }
        for feature, values in aggregated.items()
    ]).sort_values("gain", ascending=False)

    importance_df.to_csv(
        OUT_DIR / "feature_importance_gain_split.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ordered = importance_df.sort_values("gain", ascending=True)

    bars = ax.barh(
        ordered["feature"],
        ordered["gain"],
        color=COLORS["blue"],
    )

    for bar, ratio in zip(bars, ordered["gain_ratio"]):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f"  {ratio * 100:.1f}%",
            va="center",
            fontsize=9,
        )

    ax.set_title("予測に使われた情報の重要度（Gain）")
    ax.set_xlabel("Gain重要度（合計に対する割合を右側に表示）")
    style_axis(ax)

    save_figure(fig, "10_feature_importance_gain.png")

    # ========================================================
    # 12. 11 Actual vs predicted
    # ========================================================

    x = pred["actual_minutes"].to_numpy()
    y = pred["model_minutes"].to_numpy()

    # 外れ値による圧縮を避けるため表示範囲を固定
    lower = -10
    upper = 30

    visible = (
        (x >= lower) & (x <= upper)
        & (y >= lower) & (y <= upper)
    )

    out_count = int((~visible).sum())

    fig, ax = plt.subplots(figsize=FIGSIZE)

    hb = ax.hexbin(
        x[visible],
        y[visible],
        gridsize=55,
        mincnt=1,
        cmap="Blues",
        bins="log",
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        color=COLORS["red"],
        linestyle="--",
        linewidth=2,
        label="理想線（予測＝実測）",
    )

    fig.colorbar(hb, ax=ax, label="件数（対数表示）")

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("実測遅延（分）")
    ax.set_ylabel("予測遅延（分）")
    ax.set_title("予測値は実測値にどの程度近いか")
    ax.legend()

    ax.text(
        0.02, 0.98,
        f"テスト件数: {len(pred):,}件\n"
        f"表示範囲外: {out_count:,}件",
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox=dict(facecolor="white", alpha=0.9, edgecolor="none"),
    )

    style_axis(ax)
    save_figure(fig, "11_error_actual_vs_pred.png")

    # ========================================================
    # 13. 12 Error histogram
    # ========================================================

    errors = pred["error_minutes"].to_numpy()

    error_mean = float(np.mean(errors))
    error_median = float(np.median(errors))

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.hist(
        errors,
        bins=70,
        range=(-15, 15),
        color=COLORS["blue"],
        alpha=0.85,
        edgecolor="white",
    )

    ax.axvline(
        error_mean,
        color=COLORS["red"],
        linewidth=2,
        label=f"平均誤差 {error_mean:.2f}分",
    )
    ax.axvline(
        error_median,
        color=COLORS["green"],
        linewidth=2,
        linestyle="--",
        label=f"中央値誤差 {error_median:.2f}分",
    )
    ax.axvline(0, color="#333333", linewidth=1)

    ax.set_title("予測誤差の分布：正の値は遅延を過大評価")
    ax.set_xlabel("予測誤差（予測 − 実測、分）")
    ax.set_ylabel("件数")
    ax.legend()
    style_axis(ax)

    save_figure(fig, "12_error_histogram.png")

    # ========================================================
    # 14. 13 MAE by hour, weekday vs weekend
    # ========================================================

    fig, ax = plt.subplots(figsize=FIGSIZE)

    for weekend, label, color in [
        (0, "平日", COLORS["blue"]),
        (1, "土日", COLORS["orange"]),
    ]:
        subset = pred[pred["is_weekend"] == weekend].copy()
        subset["absolute_error"] = np.abs(
            subset["model_error_seconds"]
        ) / 60.0

        mae = subset.groupby("hour")["absolute_error"].mean()

        ax.plot(
            mae.index,
            mae.values,
            marker="o",
            linewidth=2,
            color=color,
            label=label,
        )

    ax.set_title("時間帯によってモデルの予測誤差も変化する")
    ax.set_xlabel("時刻（時）")
    ax.set_ylabel("MAE（分）")
    ax.set_xticks(range(5, 24))
    ax.legend()
    style_axis(ax)

    save_figure(fig, "13_error_mae_by_hour.png")

    # ========================================================
    # 15. 14 MAE by actual delay band
    # ========================================================

    pred["delay_band"] = pd.cut(
        pred["actual_minutes"],
        bins=[-np.inf, 0, 2, 5, 10, np.inf],
        labels=[
            "早着・定刻",
            "0〜2分",
            "2〜5分",
            "5〜10分",
            "10分超",
        ],
        right=True,
        include_lowest=True,
    )

    band = (
        pred.groupby("delay_band", observed=False)
        .agg(
            count=("error_minutes", "size"),
            mae=("error_minutes", lambda x: np.abs(x).mean()),
            mean_error=("error_minutes", "mean"),
        )
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=FIGSIZE)

    x = np.arange(len(band))

    bars = ax.bar(
        x,
        band["mae"],
        color=[
            COLORS["green"],
            COLORS["blue"],
            COLORS["light_blue"],
            COLORS["orange"],
            COLORS["red"],
        ],
    )

    for i, row in band.iterrows():
        ax.text(
            i,
            row["mae"] + max(band["mae"]) * 0.025,
            f"MAE {row['mae']:.1f}分\n"
            f"n={int(row['count']):,}\n"
            f"平均誤差 {row['mean_error']:+.1f}分",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(band["delay_band"].astype(str))
    ax.set_ylabel("MAE（分）")
    ax.set_title("実際の遅延が大きいケースで予測誤差はどう変わるか")
    style_axis(ax)

    save_figure(fig, "14_error_mae_by_delay_band.png")

    # ========================================================
    # 16. Summary statistics
    # ========================================================

    def distribution_summary(series: pd.Series):
        return {
            "count": int(series.notna().sum()),
            "mean_minutes": float(series.mean()),
            "median_minutes": float(series.median()),
            "p90_minutes": float(series.quantile(0.90)),
            "iqr_minutes": float(
                series.quantile(0.75) - series.quantile(0.25)
            ),
        }

    train_distribution = distribution_summary(train["delay_minutes"])
    test_distribution = distribution_summary(test["delay_minutes"])

    train_days = int(train["file_date"].nunique())
    test_days = int(test["file_date"].nunique())

    train_ratio = len(train) / len(df)
    test_ratio = len(test) / len(df)

    baseline_definition = get_baseline_definition()

    # route1 / route2 summary
    route_summary_lines = []

    for i, route_id in enumerate(selected_route_ids, start=1):
        stats, subset = route_stats[route_id]
        static_ids = (
            subset["static_route_id"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        name = route_name_for(route_id, static_ids, routes_df)

        route_summary_lines.append(
            f"- Route{i}: route_id={route_id}, "
            f"arrival件数={len(subset):,}, "
            f"static_route_id={static_ids}, "
            f"路線名={name}"
        )

    # 全体の対象範囲
    date_min = df["file_date"].min()
    date_max = df["file_date"].max()

    # 日別の曜日数
    all_days = pd.date_range(date_min, date_max, freq="D")
    weekday_count = int(sum(d.weekday() < 5 for d in all_days))
    weekend_count = int(sum(d.weekday() >= 5 for d in all_days))

    summary_lines = [
        "# KyotoBusInt 最終発表グラフ集計サマリー",
        "",
        "## データ・分割の確認",
        "",
        f"- 全体データ: {len(df):,}件",
        f"- 全体期間: {date_min.date()} 〜 {date_max.date()}",
        f"- 学習期間: {train['file_date'].min().date()} 〜 {train['file_date'].max().date()}",
        f"- 学習件数: {len(train):,}件（{pct(train_ratio)}）",
        f"- テスト期間: {test['file_date'].min().date()} 〜 {test['file_date'].max().date()}",
        f"- テスト件数: {len(test):,}件（{pct(test_ratio)}）",
        f"- 学習日数: {train_days}日",
        f"- テスト日数: {test_days}日",
        f"- 全期間の暦日数: {len(all_days)}日（平日{weekday_count}日・土日{weekend_count}日）",
        f"- file_date と start_date が異なる行: {mismatch_count:,}件",
        "",
        "## 学習・テスト期間の遅延分布",
        "",
        "| 指標 | 学習 | テスト |",
        "|---|---:|---:|",
        f"| 平均 | {train_distribution['mean_minutes']:.2f}分 | {test_distribution['mean_minutes']:.2f}分 |",
        f"| 中央値 | {train_distribution['median_minutes']:.2f}分 | {test_distribution['median_minutes']:.2f}分 |",
        f"| 90%点 | {train_distribution['p90_minutes']:.2f}分 | {test_distribution['p90_minutes']:.2f}分 |",
        f"| IQR | {train_distribution['iqr_minutes']:.2f}分 | {test_distribution['iqr_minutes']:.2f}分 |",
        "",
        "## Baselineの定義と誤差の符号",
        "",
        f"- Baseline: {baseline_definition}",
        "- `mean_error_seconds` の符号定義: 予測値 − 実測値。",
        "- 正の誤差は実際より遅延を大きく予測（過大評価）。",
        "- 負の誤差は実際より遅延を小さく予測（過小評価）。",
        f"- LightGBM平均誤差: {model_metrics['mean_error_seconds']:+.2f}秒。",
        f"- Baseline平均誤差: {baseline_metrics['mean_error_seconds']:+.2f}秒。",
        "",
        "## モデル評価",
        "",
        "| 指標 | Baseline | LightGBM |",
        "|---|---:|---:|",
        f"| MAE | {baseline_metrics['mae_seconds']:.2f}秒 | {model_metrics['mae_seconds']:.2f}秒 |",
        f"| RMSE | {baseline_metrics['rmse_seconds']:.2f}秒 | {model_metrics['rmse_seconds']:.2f}秒 |",
        f"| 5分以内 | {pct(baseline_metrics['within_5_minutes'])} | {pct(model_metrics['within_5_minutes'])} |",
        f"| 10分以内 | {pct(baseline_metrics['within_10_minutes'])} | {pct(model_metrics['within_10_minutes'])} |",
        "",
        "## 路線別の停留所順序グラフ",
        "",
        "選定条件: `event_type == 'arrival'`。route_id の到着レコード件数上位2路線。",
        "",
        *route_summary_lines,
        "",
        "## 未知カテゴリ・未知値",
        "",
        "学習期間に存在せず、テスト期間にのみ出現した値を特徴量ごとに集計。",
        "",
        "| 特徴量 | 未知値のテスト件数 | テスト全体に占める割合 | 未知値種類数 |",
        "|---|---:|---:|---:|",
    ]

    for row in unknown_rows:
        summary_lines.append(
            f"| {row['feature']} | {row['unknown_test_rows']:,} | "
            f"{pct(row['unknown_test_ratio'])} | "
            f"{row['unknown_unique_values']:,} |"
        )

    summary_lines += [
        "",
        "## 14枚のグラフ：事実と発表メッセージ案",
        "",
        "| ファイル名 | 読み取れる事実・発表メッセージ案 |",
        "|---|---|",
        f"| 01_delay_distribution.png | 平均 {mean_val:.1f}分に対して中央値は {median_val:.1f}分。遅延の分布には裾があり、平均だけでは余裕時間を決めにくい。 |",
        "| 02_delay_by_hour_trend.png | 平日・土日で時間帯別の中央値とIQRが異なる。時間帯に応じたバッファ設定が必要。 |",
        "| 03_heatmap_weekday_hour_p90.png | 曜日・時間帯によって90%点が異なる。遅延の大きい時間帯を把握できる。 |",
        "| 04_heatmap_weekday_hour_iqr.png | IQRの大きい時間帯は遅延のばらつきが大きい。平均値だけではリスクを捉えきれない。 |",
        "| 05_daily_trend_and_split.png | 日別の平均・中央値・90%点は変化する。学習期間とテスト期間を時系列で分離して評価した。 |",
        f"| 06_stop_sequence_fan_route1.png | route_id={selected_route_ids[0]} の到着遅延を停留所順序別に比較できる。 |",
        f"| 07_stop_sequence_fan_route2.png | route_id={selected_route_ids[1]} の到着遅延を同じ縦軸で比較できる。 |",
        "| 08_model_comparison_error.png | MAE・RMSEをBaselineと比較し、LightGBMの誤差低減を確認できる。 |",
        "| 09_model_comparison_accuracy.png | 5分以内・10分以内の割合をBaselineと比較できる。 |",
        "| 10_feature_importance_gain.png | モデルがどの特徴量を予測に利用したか、Gain重要度で比較できる。重要度は因果関係を意味しない。 |",
        "| 11_error_actual_vs_pred.png | 実測値と予測値の一致度・偏りを確認できる。 |",
        f"| 12_error_histogram.png | 予測−実測の平均誤差は {error_mean:+.2f}分、中央値は {error_median:+.2f}分。 |",
        "| 13_error_mae_by_hour.png | 時間帯別のMAEを平日・土日で比較し、予測が難しい時間帯を確認できる。 |",
        "| 14_error_mae_by_delay_band.png | 実測遅延帯別にMAEと平均誤差を比較し、大幅遅延時の弱点を確認できる。 |",
        "",
        "## 重要な解釈上の注意",
        "",
        "- `is_weekend` は土日判定であり、祝日判定ではない。",
        "- このデータには天候特徴量が確認されていないため、天候別の分析は行っていない。",
        "- 路線06・07は arrival レコードの route_id で選定し、路線名は static_route_id を介してGTFS routes.txtと照合した。",
        "- `route_id` と `static_route_id` は別のIDであり、同一視していない。",
        "- 特徴量重要度はモデル内部の寄与指標であり、遅延の原因を示すものではない。",
        "- GPS位置や道路形状を使った地図分析は今回の14枚には含めていない。",
        "",
        "## ONNX検証",
        "",
        f"- 検証成功: {onnx_report.get('validation_passed')}",
        f"- 検証行数: {onnx_report.get('validation_rows')}",
        f"- 最大予測差: {onnx_report.get('max_abs_prediction_difference_seconds')}秒",
        "",
        "## 追加出力",
        "",
        "- `feature_importance_gain_split.csv`: 10特徴量単位のGain / Split重要度",
        "- `unknown_test_categories.csv`: 未知カテゴリ・未知値の詳細",
    ]

    (OUT_DIR / "slide_summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    # ========================================================
    # 17. Final checks
    # ========================================================

    png_files = sorted(OUT_DIR.glob("*.png"))

    assert len(png_files) == 14, (
        f"PNG枚数が14枚ではありません: {len(png_files)}"
    )

    for path in png_files:
        assert path.stat().st_size > 10_000, (
            f"PNGファイルが小さすぎます: {path.name}"
        )

    assert (OUT_DIR / "slide_summary.md").exists()
    assert (OUT_DIR / "feature_importance_gain_split.csv").exists()
    assert (OUT_DIR / "unknown_test_categories.csv").exists()

    print("\n========================================")
    print("PRESENTATION CHARTS GENERATED")
    print("========================================")
    print("Output:", OUT_DIR)
    print("PNG count:", len(png_files))
    print("Train rows:", len(train))
    print("Test rows:", len(test))
    print("Date mismatch rows:", mismatch_count)
    print("Unknown category report: OK")
    print("Feature importance aggregation: OK")
    print("Prediction error sign validation: OK")
    print("Summary: OK")

    for path in png_files:
        print(f"  {path.name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()