
from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib_fontja
import polars as pl


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "data/analytics/ml/vehicle_stop_delay_dataset/stop_delay_dataset.parquet"
WEATHER_DIR = ROOT / "data/analytics/weather_enriched_observations/trip_updates"
ROUTES_PATH = ROOT / "data/processed/static_gtfs/current/routes.txt"
MODEL_DIR = ROOT / "data/analytics/ml/future_delay_model_lightgbm"
PREDICTIONS_PATH = MODEL_DIR / "test_predictions.parquet"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

OUTPUT_DIR = ROOT / "reports/figures"

FIGSIZE = (12, 6.75)
DPI = 200

HOLIDAYS = {"2026-11-03", "2026-11-23"}
MIN_ROUTE_ROWS_DEFAULT = 500


def require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description}が見つかりません: {path}")


def save_figure(fig: plt.Figure, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {OUTPUT_DIR / filename}")


def format_seconds(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:.1f}秒（{value / 60:.2f}分）"


def format_percent(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value * 100:.2f}%"


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(str(x) for x in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def load_delay_dataset() -> pl.DataFrame:
    require_file(DATASET_PATH, "遅延データセット")
    df = pl.read_parquet(DATASET_PATH)

    required = {
        "file_date",
        "trip_id",
        "static_route_id",
        "stop_id",
        "stop_sequence_int",
        "event_type",
        "event_estimated_at",
        "scheduled_event_datetime",
        "delay_seconds",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"遅延データセットに必要な列がありません: {sorted(missing)}")

    return df.filter(
        pl.col("delay_seconds").is_not_null()
        & pl.col("scheduled_event_datetime").is_not_null()
    )


def load_route_names() -> dict[str, str]:
    require_file(ROUTES_PATH, "GTFS routes.txt")
    routes = pl.read_csv(
        ROUTES_PATH,
        infer_schema_length=1000,
        encoding="utf8-lossy",
    )

    required = {"route_id", "route_short_name", "route_long_name"}
    missing = required - set(routes.columns)
    if missing:
        raise ValueError(f"routes.txtに必要な列がありません: {sorted(missing)}")

    result: dict[str, str] = {}

    for row in routes.select(
        ["route_id", "route_short_name", "route_long_name"]
    ).iter_rows(named=True):
        route_id = str(row["route_id"])
        short_name = (row["route_short_name"] or "").strip()
        long_name = (row["route_long_name"] or "").strip()

        if short_name and long_name and short_name != long_name:
            name = f"{short_name}（{long_name}）"
        else:
            name = short_name or long_name or route_id

        result[route_id] = name

    return result


def load_weather_lookup() -> pl.DataFrame:
    files = sorted(WEATHER_DIR.glob("date=*/data.parquet"))
    if not files:
        raise FileNotFoundError(f"天候データが見つかりません: {WEATHER_DIR}")

    columns = [
        "file_date",
        "trip_id",
        "stop_id",
        "stop_sequence_int",
        "weather_hour",
        "precipitation",
        "temperature_2m",
        "weather_code",
    ]

    frames: list[pl.DataFrame] = []

    print(f"[INFO] Weather partitions: {len(files)}")

    for index, path in enumerate(files, start=1):
        weather = pl.read_parquet(path, columns=columns)

        # 同一停留所・同一時刻に複数スナップショットがある場合、
        # 天候値を1レコードに集約してから遅延イベントに結合する。
        weather = (
            weather
            .filter(
                pl.col("file_date").is_not_null()
                & pl.col("trip_id").is_not_null()
                & pl.col("stop_id").is_not_null()
                & pl.col("stop_sequence_int").is_not_null()
                & pl.col("weather_hour").is_not_null()
                & pl.col("precipitation").is_not_null()
            )
            .group_by([
                "file_date",
                "trip_id",
                "stop_id",
                "stop_sequence_int",
                "weather_hour",
            ])
            .agg([
                pl.col("precipitation").mean().alias("precipitation"),
                pl.col("temperature_2m").mean().alias("temperature_2m"),
                pl.col("weather_code").first().alias("weather_code"),
            ])
        )

        frames.append(weather)
        print(f"[INFO] Weather {index}/{len(files)}: {path.parent.name}")

    lookup = pl.concat(frames, how="vertical")

    # weather_hour単位で雨・雨なしを判定する。
    return lookup.with_columns(
        pl.when(pl.col("precipitation") > 0)
        .then(pl.lit("雨"))
        .otherwise(pl.lit("降水なし"))
        .alias("weather_category")
    )


def attach_calendar_columns(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        pl.col("scheduled_event_datetime")
        .dt.strftime("%Y-%m-%d")
        .alias("event_date"),
        pl.col("scheduled_event_datetime")
        .dt.hour()
        .alias("hour"),
        pl.col("scheduled_event_datetime")
        .dt.weekday()
        .alias("weekday_num"),
    ]).with_columns([
        (
            (pl.col("weekday_num") >= 6)
            | pl.col("event_date").is_in(sorted(HOLIDAYS))
        ).alias("is_non_workday"),
    ]).with_columns(
        pl.when(pl.col("is_non_workday"))
        .then(pl.lit("土日祝"))
        .otherwise(pl.lit("平日"))
        .alias("day_type")
    )


def attach_weather(
    delay: pl.DataFrame,
    weather_lookup: pl.DataFrame,
) -> pl.DataFrame:
    # イベント推定時刻を1時間単位にしてweather_hourと対応させる。
    events = delay.with_columns(
        pl.col("event_estimated_at")
        .dt.truncate("1h")
        .alias("weather_hour")
    )

    join_keys = [
        "file_date",
        "trip_id",
        "stop_id",
        "stop_sequence_int",
        "weather_hour",
    ]

    enriched = events.join(
        weather_lookup,
        on=join_keys,
        how="left",
    )

    matched = enriched.filter(pl.col("precipitation").is_not_null())
    print(
        "[INFO] Weather match: "
        f"{matched.height:,}/{enriched.height:,} "
        f"({matched.height / max(enriched.height, 1) * 100:.2f}%)"
    )

    return enriched


def make_hourly_chart(df: pl.DataFrame) -> dict[str, object]:
    hourly = (
        df.group_by(["day_type", "hour"])
        .agg([
            pl.col("delay_seconds").mean().alias("mean_delay"),
            pl.len().alias("row_count"),
        ])
        .sort(["day_type", "hour"])
    )

    fig, ax = plt.subplots(figsize=FIGSIZE)

    for day_type in ["平日", "土日祝"]:
        subset = hourly.filter(pl.col("day_type") == day_type)
        values = {int(r["hour"]): r["mean_delay"] / 60 for r in subset.iter_rows(named=True)}
        x = list(range(24))
        y = [values.get(hour, float("nan")) for hour in x]
        ax.plot(x, y, marker="o", linewidth=2, markersize=4, label=day_type)

    ax.set_title("時間帯別平均遅延（平日・土日祝）", fontsize=16)
    ax.set_xlabel("時刻（時）")
    ax.set_ylabel("平均遅延（分）")
    ax.set_xticks(range(24))
    ax.grid(True, alpha=0.3)
    ax.legend()
    save_figure(fig, "01_hourly_average_delay.png")

    peaks: dict[str, dict[str, object]] = {}
    for day_type in ["平日", "土日祝"]:
        subset = hourly.filter(pl.col("day_type") == day_type)
        if subset.height == 0:
            peaks[day_type] = {"hour": None, "mean_delay": None}
            continue
        peak = subset.sort("mean_delay", descending=True).row(0, named=True)
        peaks[day_type] = {
            "hour": int(peak["hour"]),
            "mean_delay": float(peak["mean_delay"]),
        }

    return peaks


def make_route_chart(
    df: pl.DataFrame,
    route_names: dict[str, str],
    min_route_rows: int,
) -> pl.DataFrame:
    route_stats = (
        df.filter(pl.col("static_route_id").is_not_null())
        .group_by("static_route_id")
        .agg([
            pl.len().alias("count"),
            pl.col("delay_seconds").mean().alias("mean_delay"),
            pl.col("delay_seconds").median().alias("median_delay"),
            (pl.col("delay_seconds") > 300).mean().alias("over_5min_rate"),
        ])
        .filter(pl.col("count") >= min_route_rows)
        .sort("mean_delay", descending=True)
        .head(10)
    )

    if route_stats.height == 0:
        print("[WARN] 路線別集計で最低件数を満たす路線がありません。")
        return route_stats

    route_stats = route_stats.with_columns(
        pl.col("static_route_id")
        .map_elements(
            lambda value: route_names.get(str(value), str(value)),
            return_dtype=pl.String,
        )
        .alias("route_name")
    )

    chart_data = route_stats.sort("mean_delay")

    fig, ax = plt.subplots(figsize=FIGSIZE)
    labels = chart_data["route_name"].to_list()
    values = [v / 60 for v in chart_data["mean_delay"].to_list()]

    bars = ax.barh(labels, values)
    ax.set_title(
        f"平均遅延が大きい路線 上位10路線（各路線{min_route_rows:,}件以上）",
        fontsize=15,
    )
    ax.set_xlabel("平均遅延（分）")
    ax.set_ylabel("路線")
    ax.grid(axis="x", alpha=0.3)

    for bar, row in zip(bars, chart_data.iter_rows(named=True)):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f"  {bar.get_width():.1f}分 / 5分超 {row['over_5min_rate'] * 100:.1f}%",
            va="center",
            fontsize=8,
        )

    save_figure(fig, "02_worst_10_routes.png")
    return route_stats


def make_weather_charts(weather_df: pl.DataFrame) -> dict[str, object]:
    usable = weather_df.filter(
        pl.col("precipitation").is_not_null()
        & pl.col("weather_category").is_not_null()
    )

    stats = (
        usable.group_by("weather_category")
        .agg([
            pl.len().alias("count"),
            pl.col("delay_seconds").mean().alias("mean_delay"),
            (pl.col("delay_seconds") >= 300).mean().alias("over_5min_rate"),
            (pl.col("delay_seconds") >= 600).mean().alias("over_10min_rate"),
        ])
    )

    categories = ["降水なし", "雨"]
    stats_by_category = {
        row["weather_category"]: row
        for row in stats.iter_rows(named=True)
    }

    means = [
        stats_by_category.get(category, {}).get("mean_delay")
        for category in categories
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    values = [
        value / 60 if value is not None else 0
        for value in means
    ]
    bars = ax.bar(categories, values)
    ax.set_title("天候別平均遅延", fontsize=16)
    ax.set_xlabel("天候（降水量による分類）")
    ax.set_ylabel("平均遅延（分）")
    ax.grid(axis="y", alpha=0.3)

    for bar, category in zip(bars, categories):
        row = stats_by_category.get(category)
        if row:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{bar.get_height():.2f}分\nn={row['count']:,}",
                ha="center",
                va="bottom",
            )

    save_figure(fig, "03_average_delay_by_weather.png")

    rate_5 = [
        stats_by_category.get(category, {}).get("over_5min_rate")
        for category in categories
    ]
    rate_10 = [
        stats_by_category.get(category, {}).get("over_10min_rate")
        for category in categories
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    x = list(range(len(categories)))
    width = 0.35

    ax.bar(
        [v - width / 2 for v in x],
        [v * 100 if v is not None else 0 for v in rate_5],
        width,
        label="5分以上",
    )
    ax.bar(
        [v + width / 2 for v in x],
        [v * 100 if v is not None else 0 for v in rate_10],
        width,
        label="10分以上",
    )

    ax.set_title("天候別の大幅遅延発生率", fontsize=16)
    ax.set_xlabel("天候（降水量による分類）")
    ax.set_ylabel("発生率（%）")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    save_figure(fig, "04_major_delay_rate_by_weather.png")

    return {
        "stats": stats,
        "usable_rows": usable.height,
        "rainy_rows": usable.filter(pl.col("weather_category") == "雨").height,
        "no_rain_rows": usable.filter(pl.col("weather_category") == "降水なし").height,
        "rainy_days": (
            usable.filter(pl.col("weather_category") == "雨")
            .select(pl.col("event_date").n_unique())
            .item()
        ),
        "no_rain_days": (
            usable.filter(pl.col("weather_category") == "降水なし")
            .select(pl.col("event_date").n_unique())
            .item()
        ),
    }


def make_prediction_error_chart() -> dict[str, object] | None:
    if not PREDICTIONS_PATH.exists():
        print("[INFO] test_predictions.parquetがないため誤差分布図をスキップします。")
        return None

    predictions = pl.read_parquet(PREDICTIONS_PATH)

    if "model_error_seconds" not in predictions.columns:
        print("[WARN] model_error_seconds列がないため誤差分布図をスキップします。")
        return None

    errors = (
        predictions
        .select("model_error_seconds")
        .drop_nulls()
        .to_series()
        .to_list()
    )

    if not errors:
        print("[WARN] 予測誤差データが空です。")
        return None

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.hist(errors, bins=80, edgecolor="white", alpha=0.85)
    ax.axvline(0, color="black", linewidth=1.5, label="誤差0秒")
    ax.axvline(300, color="orange", linestyle="--", label="±5分")
    ax.axvline(-300, color="orange", linestyle="--")
    ax.axvline(600, color="red", linestyle=":", label="±10分")
    ax.axvline(-600, color="red", linestyle=":")

    lower = sorted(errors)[max(0, int(len(errors) * 0.005))]
    upper = sorted(errors)[min(len(errors) - 1, int(len(errors) * 0.995))]
    x_min = min(lower, -650)
    x_max = max(upper, 650)
    ax.set_xlim(x_min, x_max)

    ax.set_title("LightGBMテストデータの予測誤差分布", fontsize=16)
    ax.set_xlabel("予測誤差（秒：予測値 − 実測値）")
    ax.set_ylabel("件数")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    save_figure(fig, "05_lightgbm_prediction_error_distribution.png")

    abs_errors = [abs(value) for value in errors]
    return {
        "rows": len(errors),
        "mean_error": sum(errors) / len(errors),
        "mae": sum(abs_errors) / len(abs_errors),
        "within_5min": sum(value <= 300 for value in abs_errors) / len(abs_errors),
        "within_10min": sum(value <= 600 for value in abs_errors) / len(abs_errors),
    }


def load_json(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def count_partition_rows(directory: Path) -> int | None:
    if not directory.exists():
        return None

    files = sorted(directory.glob("date=*/data.parquet"))
    if not files:
        return None

    total = 0
    for path in files:
        total += pl.scan_parquet(path).select(pl.len()).collect().item()
    return total


def build_summary(
    df: pl.DataFrame,
    route_stats: pl.DataFrame,
    weather_info: dict[str, object],
    hourly_peaks: dict[str, object],
    prediction_info: dict[str, object] | None,
    min_route_rows: int,
) -> None:
    metrics = load_json(METRICS_PATH)
    metadata = load_json(METADATA_PATH)

    dates = sorted(df["event_date"].drop_nulls().unique().to_list())
    start_date = dates[0] if dates else "N/A"
    end_date = dates[-1] if dates else "N/A"

    arrival_rows = df.filter(pl.col("event_type") == "arrival").height
    route_count = df["static_route_id"].drop_nulls().n_unique()

    weekday_holiday = (
        df.join(
            df.select(["event_date", "day_type"]).unique(),
            on=["event_date", "day_type"],
            how="left",
        )
    )

    weather_cross = (
        weekday_holiday
        .filter(pl.col("weather_category").is_not_null())
        .group_by(["day_type", "weather_category"])
        .agg([
            pl.len().alias("count"),
            pl.col("delay_seconds").mean().alias("mean_delay"),
            (pl.col("delay_seconds") >= 300).mean().alias("over_5min_rate"),
        ])
        .sort(["day_type", "weather_category"])
    )

    cross_rows = []
    for row in weather_cross.iter_rows(named=True):
        cross_rows.append([
            row["day_type"],
            row["weather_category"],
            f"{row['count']:,}",
            format_seconds(row["mean_delay"]),
            format_percent(row["over_5min_rate"]),
        ])

    route_rows = []
    for row in route_stats.iter_rows(named=True):
        route_rows.append([
            row["route_name"],
            f"{row['count']:,}",
            format_seconds(row["mean_delay"]),
            format_seconds(row["median_delay"]),
            format_percent(row["over_5min_rate"]),
        ])

    weather_rows = []
    weather_stats = weather_info["stats"]
    for row in weather_stats.iter_rows(named=True):
        weather_rows.append([
            row["weather_category"],
            f"{row['count']:,}",
            format_seconds(row["mean_delay"]),
            format_percent(row["over_5min_rate"]),
            format_percent(row["over_10min_rate"]),
        ])

    lightgbm_metrics = None
    baseline_metrics = None
    if metrics:
        lightgbm_metrics = metrics.get("lightgbm")
        baseline_metrics = metrics.get("historical_median_baseline")

    def metric_rows(source: dict[str, object] | None) -> list[object]:
        if not source:
            return ["N/A", "N/A", "N/A", "N/A", "N/A"]
        return [
            format_seconds(source.get("mae_seconds")),
            format_seconds(source.get("rmse_seconds")),
            format_percent(source.get("within_5_minutes")),
            format_percent(source.get("within_10_minutes")),
            format_seconds(source.get("mean_error_seconds")),
        ]

    collection_trip_updates = count_partition_rows(
        ROOT / "data/analytics/stop_observations/trip_updates"
    )
    collection_vehicle_positions = count_partition_rows(
        ROOT / "data/analytics/normalized/vehicle_positions"
    )

    lines = [
        "# 最終発表会用 分析サマリー",
        "",
        "## 1. データ概要",
        "",
        f"- 対象期間（イベント予定日時基準）: {start_date} ～ {end_date}",
        f"- 遅延イベント総数: {df.height:,}行",
        f"- 到着イベント数: {arrival_rows:,}行",
        f"- 出発イベント数: {df.filter(pl.col('event_type') == 'departure').height:,}行",
        f"- 路線数（static_route_idのユニーク数）: {route_count:,}路線",
        f"- 路線別集計の最低サンプル数: {min_route_rows:,}件",
        "",
        "### 収集データ数（参考）",
        "",
        f"- Trip Updates: {collection_trip_updates:,}行" if collection_trip_updates is not None else "- Trip Updates: 集計対象データなし",
        f"- Vehicle Positions: {collection_vehicle_positions:,}行" if collection_vehicle_positions is not None else "- Vehicle Positions: 集計対象データなし",
        "",
        "※上記は保存済みの観測データ行数であり、遅延イベント数とは異なる。",
        "",
        "## 2. 時間帯別の遅延",
        "",
        markdown_table(
            ["区分", "平均遅延が最大の時間帯", "その時間帯の平均遅延"],
            [
                [
                    day_type,
                    f"{value['hour']}時" if value["hour"] is not None else "N/A",
                    format_seconds(value["mean_delay"]),
                ]
                for day_type, value in hourly_peaks.items()
            ],
        ),
        "",
        "※平日は月～金、土日祝は土日および2026-11-03・2026-11-23として分類。",
        "",
        "## 3. 遅延が大きい路線 上位10路線",
        "",
        f"平均遅延の降順。対象はイベント数が{min_route_rows:,}件以上の路線。",
        "",
        markdown_table(
            ["路線名", "イベント数", "平均遅延", "中央値", "5分超の割合"],
            route_rows,
        ),
        "",
        "※5分超は delay_seconds > 300 として計算。",
        "",
        "## 4. 天候別の遅延",
        "",
        f"- 天候を対応付けられたイベント: {weather_info['usable_rows']:,}行",
        f"- 雨として分類されたイベント: {weather_info['rainy_rows']:,}行",
        f"- 降水なしとして分類されたイベント: {weather_info['no_rain_rows']:,}行",
        f"- 雨を観測した日数: {weather_info['rainy_days']}日",
        f"- 降水なしを観測した日数: {weather_info['no_rain_days']}日",
        "",
        "※雨は precipitation > 0、降水なしは precipitation = 0 として分類。",
        "同じ日に雨と降水なしの時間帯がある場合、その日は両方の日数に含まれる。",
        "天候はイベント推定時刻の1時間単位とweather_hourを対応させた。",
        "",
        markdown_table(
            ["天候", "イベント数", "平均遅延", "5分以上の割合", "10分以上の割合"],
            weather_rows,
        ),
        "",
        "### 平日・土日祝 × 天候",
        "",
        markdown_table(
            ["曜日区分", "天候", "イベント数", "平均遅延", "5分以上の割合"],
            cross_rows,
        ),
        "",
        "※天候データが対応付けられたイベントのみで集計。",
        "この表で平日・土日祝の構成差を確認し、天候の影響と曜日構成の偏りを区別する。",
        "",
        "## 5. LightGBMモデルの評価",
        "",
    ]

    if metadata:
        lines.extend([
            f"- 学習データ: {metadata.get('train_rows', 'N/A'):,}行",
            f"- テストデータ: {metadata.get('test_rows', 'N/A'):,}行",
            f"- 学習期間: {metadata.get('train_start_date', 'N/A')} ～ {metadata.get('train_end_date', 'N/A')}",
            f"- テスト期間: {metadata.get('test_start_date', 'N/A')} ～ {metadata.get('test_end_date', 'N/A')}",
            "",
        ])

    lines.extend([
        markdown_table(
            ["モデル", "MAE", "RMSE", "5分以内", "10分以内", "平均誤差"],
            [
                ["LightGBM", *metric_rows(lightgbm_metrics)],
                ["過去中央値ベースライン", *metric_rows(baseline_metrics)],
            ],
        ),
        "",
        "※評価値は既存のevaluation_metrics.jsonを使用。5分以内・10分以内は絶対誤差に対する割合。",
        "",
    ])

    if prediction_info:
        lines.extend([
            "### テスト予測誤差ファイルからの再集計",
            "",
            f"- 対象行数: {prediction_info['rows']:,}行",
            f"- MAE: {format_seconds(prediction_info['mae'])}",
            f"- 平均誤差: {format_seconds(prediction_info['mean_error'])}",
            f"- 5分以内: {format_percent(prediction_info['within_5min'])}",
            f"- 10分以内: {format_percent(prediction_info['within_10min'])}",
            "",
            "※予測誤差は model_prediction_seconds - delay_seconds。",
            "既存のテスト予測ファイルを用いた評価であり、ONNX Runtimeで再推論した値ではない。",
            "",
        ])
    else:
        lines.extend([
            "- test_predictions.parquetが存在しない、または誤差列がないため、予測誤差分布は未出力。",
            "",
        ])

    lines.extend([
        "## 6. 図の一覧",
        "",
        "- `01_hourly_average_delay.png`: 時間帯別平均遅延",
        "- `02_worst_10_routes.png`: 遅延が大きい路線上位10",
        "- `03_average_delay_by_weather.png`: 天候別平均遅延",
        "- `04_major_delay_rate_by_weather.png`: 天候別の大幅遅延発生率",
        "- `05_lightgbm_prediction_error_distribution.png`: LightGBMテスト予測誤差分布（予測ファイルがある場合）",
        "",
        "## 7. 集計上の注意",
        "",
        "- 遅延時間は秒単位。負の値（早着）もそのまま含める。",
        "- 時間帯別・路線別・天候別の集計は、遅延データセットのイベント行を対象とする。",
        "- 祝日は2026-11-03および2026-11-23を指定。",
        "- 路線名はGTFS Staticのroutes.txtをstatic_route_idとroute_idで対応付けた。",
        "- 天候は降水量による分類であり、晴天・曇天などの天気コード分類ではない。",
        "- 天候の結合率と、天候が対応付けられた行数を確認してから解釈する。",
        "- 既存のモデル評価値はテストデータに対する値であり、学習データの評価値ではない。",
        "",
    ])

    output_path = OUTPUT_DIR / "presentation_summary.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="最終発表会用の分析グラフとサマリーを生成する"
    )
    parser.add_argument(
        "--min-route-rows",
        type=int,
        default=MIN_ROUTE_ROWS_DEFAULT,
        help=f"路線別ランキングに含める最低イベント数（default: {MIN_ROUTE_ROWS_DEFAULT}）",
    )
    args = parser.parse_args()

    if args.min_route_rows <= 0:
        raise ValueError("--min-route-rowsは1以上を指定してください。")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Loading delay dataset ===")
    delay = load_delay_dataset()
    delay = attach_calendar_columns(delay)

    print(f"Delay rows: {delay.height:,}")
    print(f"Date range: {delay['event_date'].min()} to {delay['event_date'].max()}")
    print(f"Arrival rows: {delay.filter(pl.col('event_type') == 'arrival').height:,}")
    print(f"Departure rows: {delay.filter(pl.col('event_type') == 'departure').height:,}")

    print("\n=== Loading GTFS route names ===")
    route_names = load_route_names()
    print(f"GTFS routes: {len(route_names):,}")

    print("\n=== Generating hourly chart ===")
    hourly_peaks = make_hourly_chart(delay)

    print("\n=== Generating route chart ===")
    route_stats = make_route_chart(
        delay,
        route_names,
        args.min_route_rows,
    )

    print("\n=== Loading and joining weather ===")
    weather_lookup = load_weather_lookup()
    enriched = attach_weather(delay, weather_lookup)

    print("\n=== Generating weather charts ===")
    weather_info = make_weather_charts(enriched)

    print("\n=== Generating prediction error chart ===")
    prediction_info = make_prediction_error_chart()

    print("\n=== Writing presentation summary ===")
    build_summary(
        enriched,
        route_stats,
        weather_info,
        hourly_peaks,
        prediction_info,
        args.min_route_rows,
    )

    print("\n=== Completed ===")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
