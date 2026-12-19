from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib_fontja
import polars as pl


ROOT = Path(__file__).resolve().parents[1]

DELAY_PATH = ROOT / "data/analytics/ml/vehicle_stop_delay_dataset/stop_delay_dataset.parquet"
PREDICTIONS_PATH = ROOT / "data/analytics/ml/future_delay_model_lightgbm/test_predictions.parquet"
WEATHER_DIR = ROOT / "data/analytics/weather_enriched_observations/trip_updates"
OUTPUT_DIR = ROOT / "reports/figures"

HOLIDAYS = {"2026-11-03", "2026-11-23"}
EXCLUDED_DIRS = {".git", ".venv", "node_modules", "__pycache__", "reports"}

plt.rcParams["figure.figsize"] = (12, 6.75)
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["axes.unicode_minus"] = False


def log(message: str) -> None:
    print(message, flush=True)


def require_columns(df: pl.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"{label}に必要な列がありません: {missing}\n"
            f"実際の列: {df.columns}"
        )


def discover_routes_file() -> Path:
    candidates = [
        path
        for path in ROOT.rglob("routes.txt")
        if not any(part in EXCLUDED_DIRS for part in path.parts)
    ]

    if not candidates:
        raise FileNotFoundError(
            "GTFS Staticのroutes.txtが見つかりません。"
            "プロジェクト内にroutes.txtを配置してください。"
        )

    if len(candidates) == 1:
        return candidates[0]

    preferred = [
        path for path in candidates
        if any(token in str(path).lower() for token in ("gtfs", "static"))
    ]

    if len(preferred) == 1:
        return preferred[0]

    raise RuntimeError(
        "routes.txtが複数見つかりました。使用するファイルを一意に特定できません。\n"
        + "\n".join(str(path) for path in candidates)
    )


def load_routes() -> tuple[pl.DataFrame, Path]:
    routes_path = discover_routes_file()
    routes = pl.read_csv(
        routes_path,
        infer_schema_length=0,
        encoding="utf8-lossy",
        null_values=["", "null", "NULL"],
    )

    require_columns(
        routes,
        ["route_id", "route_short_name", "route_long_name"],
        "GTFS routes.txt",
    )

    routes = routes.with_columns(
        pl.col("route_id").cast(pl.String).str.strip_chars().alias("static_route_id"),
        pl.col("route_short_name").cast(pl.String).str.strip_chars(),
        pl.col("route_long_name").cast(pl.String).str.strip_chars(),
    ).with_columns(
        pl.when(
            pl.col("route_short_name").is_not_null()
            & (pl.col("route_short_name") != "")
        )
        .then(pl.col("route_short_name"))
        .otherwise(pl.col("route_long_name"))
        .fill_null("路線名不明")
        .alias("route_name")
    )

    routes = routes.unique(subset=["static_route_id"], keep="first")

    return routes.select(["static_route_id", "route_name"]), routes_path


def add_calendar_columns(df: pl.DataFrame, datetime_column: str) -> pl.DataFrame:
    require_columns(df, [datetime_column], "日時データ")

    date_expr = pl.col(datetime_column).dt.strftime("%Y-%m-%d")

    return df.with_columns(
        date_expr.alias("_event_date"),
        pl.col(datetime_column).dt.hour().alias("_hour"),
        pl.when(
            (pl.col(datetime_column).dt.weekday() >= 6)
            | date_expr.is_in(sorted(HOLIDAYS))
        )
        .then(pl.lit("土日祝"))
        .otherwise(pl.lit("平日"))
        .alias("_day_type"),
    )


def save_figure(fig: Any, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"[OK] {path}")


def format_minutes(seconds: float | None) -> str:
    if seconds is None:
        return "N/A"
    return f"{seconds / 60:.2f}分"


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def load_delay_data() -> pl.DataFrame:
    if not DELAY_PATH.exists():
        raise FileNotFoundError(f"遅延データがありません: {DELAY_PATH}")

    log("=== Loading delay dataset ===")
    df = pl.read_parquet(DELAY_PATH)

    required = [
        "file_date",
        "trip_id",
        "stop_id",
        "stop_sequence_int",
        "static_route_id",
        "event_type",
        "event_estimated_at",
        "scheduled_event_datetime",
        "delay_seconds",
    ]
    require_columns(df, required, "遅延データ")

    df = df.with_columns(
        pl.col("static_route_id").cast(pl.String).str.strip_chars(),
        pl.col("delay_seconds").cast(pl.Float64),
    ).filter(
        pl.col("delay_seconds").is_not_null()
        & pl.col("scheduled_event_datetime").is_not_null()
    )

    df = add_calendar_columns(df, "scheduled_event_datetime")

    log(f"Delay rows: {df.height:,}")
    log(
        "Date range: "
        f"{df.get_column('_event_date').min()} to "
        f"{df.get_column('_event_date').max()}"
    )

    return df


def audit_route_mapping(
    delay: pl.DataFrame,
    routes: pl.DataFrame,
    routes_path: Path,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    log("=== Auditing route ID mapping ===")

    delay_route_counts = (
        delay.group_by("static_route_id")
        .agg(pl.len().alias("event_count"))
    )

    audit = delay_route_counts.join(
        routes,
        on="static_route_id",
        how="left",
    ).with_columns(
        pl.when(pl.col("route_name").is_null())
        .then(pl.lit("GTFS未対応"))
        .otherwise(pl.lit("対応済み"))
        .alias("mapping_status")
    ).sort("event_count", descending=True)

    total_ids = audit.height
    matched_ids = audit.filter(pl.col("mapping_status") == "対応済み").height
    unmatched = audit.filter(pl.col("mapping_status") == "GTFS未対応")
    unmatched_rows = (
        unmatched.get_column("event_count").sum() if unmatched.height else 0
    )

    audit_path = OUTPUT_DIR / "06_route_id_mapping_audit.csv"
    audit.write_csv(audit_path)

    stats = {
        "delay_route_count": total_ids,
        "gtfs_route_count": routes.height,
        "matched_route_count": matched_ids,
        "unmatched_route_count": unmatched.height,
        "unmatched_event_count": int(unmatched_rows or 0),
        "routes_path": str(routes_path.relative_to(ROOT)),
        "unmatched_ids": unmatched.to_dicts(),
    }

    log(f"Delay route IDs: {total_ids}")
    log(f"GTFS route IDs: {routes.height}")
    log(f"Matched route IDs: {matched_ids}")
    log(f"Unmatched route IDs: {unmatched.height}")
    log(f"[OK] {audit_path}")

    return audit, stats


def analyze_route_weekday(
    delay: pl.DataFrame,
    routes: pl.DataFrame,
    min_route_rows: int,
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    log("=== Analyzing route and day type ===")

    route_counts = (
        delay.group_by("static_route_id")
        .agg(pl.len().alias("total_count"))
    )

    eligible = route_counts.filter(
        pl.col("total_count") >= min_route_rows
    ).select("static_route_id")

    grouped = (
        delay.join(eligible, on="static_route_id", how="inner")
        .group_by(["static_route_id", "_day_type"])
        .agg(
            pl.len().alias("event_count"),
            pl.col("delay_seconds").mean().alias("mean_delay"),
            pl.col("delay_seconds").median().alias("median_delay"),
            (pl.col("delay_seconds") >= 300)
            .mean()
            .alias("over_5min_rate"),
        )
    )

    route_totals = (
        delay.join(eligible, on="static_route_id", how="inner")
        .group_by("static_route_id")
        .agg(
            pl.len().alias("total_count"),
            pl.col("delay_seconds").mean().alias("overall_mean_delay"),
        )
    )

    top_routes = (
        route_totals.sort("overall_mean_delay", descending=True)
        .head(15)
        .join(routes, on="static_route_id", how="left")
        .with_columns(
            pl.col("route_name").fill_null(
                pl.concat_str(
                    [pl.lit("ID "), pl.col("static_route_id")]
                )
            )
        )
    )

    top_ids = top_routes.get_column("static_route_id").to_list()
    chart_data = (
        grouped.filter(pl.col("static_route_id").is_in(top_ids))
        .join(routes, on="static_route_id", how="left")
        .sort("mean_delay", descending=True)
    )

    names = {
        row["static_route_id"]: row["route_name"]
        for row in top_routes.to_dicts()
    }

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
    positions = list(range(len(top_ids)))
    width = 0.36

    for offset, day_type, color in [
        (-width / 2, "平日", None),
        (width / 2, "土日祝", None),
    ]:
        subset = chart_data.filter(pl.col("_day_type") == day_type)
        values_by_id = {
            row["static_route_id"]: row["mean_delay"] / 60
            for row in subset.to_dicts()
        }
        values = [values_by_id.get(route_id, 0) for route_id in top_ids]
        ax.bar(
            [position + offset for position in positions],
            values,
            width=width,
            label=day_type,
        )

    ax.set_title("路線別・曜日区分別の平均遅延")
    ax.set_xlabel("路線")
    ax.set_ylabel("平均遅延（分）")
    ax.set_xticks(positions)
    ax.set_xticklabels(
        [names.get(route_id, route_id) for route_id in top_ids],
        rotation=35,
        ha="right",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, "07_route_delay_by_day_type.png")

    rows = []
    for row in chart_data.sort(
        ["static_route_id", "_day_type"]
    ).to_dicts():
        rows.append(row)

    return chart_data, rows


def analyze_hourly_delay(delay: pl.DataFrame) -> list[dict[str, Any]]:
    log("=== Analyzing hourly delay by day type ===")

    grouped = (
        delay.group_by(["_day_type", "_hour"])
        .agg(
            pl.len().alias("event_count"),
            pl.col("delay_seconds").mean().alias("mean_delay"),
            pl.col("delay_seconds").median().alias("median_delay"),
        )
        .sort(["_day_type", "_hour"])
    )

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)

    for day_type in ["平日", "土日祝"]:
        subset = grouped.filter(pl.col("_day_type") == day_type).sort("_hour")
        ax.plot(
            subset.get_column("_hour").to_list(),
            [value / 60 for value in subset.get_column("mean_delay").to_list()],
            marker="o",
            label=day_type,
        )

    ax.set_title("時間帯別平均遅延：平日・土日祝の比較")
    ax.set_xlabel("予定時刻の時間帯")
    ax.set_ylabel("平均遅延（分）")
    ax.set_xticks(range(24))
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "08_hourly_delay_by_day_type.png")

    return grouped.to_dicts()


def load_weather_joined(delay: pl.DataFrame) -> tuple[pl.DataFrame | None, dict[str, Any]]:
    log("=== Loading weather data ===")

    partitions = sorted(WEATHER_DIR.glob("date=*/data.parquet"))
    if not partitions:
        log("[WARN] Weather partitions not found. Weather analysis skipped.")
        return None, {"available": False}

    weather_frames: list[pl.DataFrame] = []
    required_weather = [
        "file_date",
        "trip_id",
        "stop_id",
        "stop_sequence_int",
        "weather_hour",
        "precipitation",
    ]

    for index, path in enumerate(partitions, start=1):
        log(f"[INFO] Weather {index}/{len(partitions)}: {path.parent.name}")

        schema = pl.read_parquet(path, n_rows=0).columns
        missing = [column for column in required_weather if column not in schema]
        if missing:
            raise ValueError(
                f"{path} に天候結合用の列がありません: {missing}\n"
                f"実際の列: {schema}"
            )

        part = pl.read_parquet(path, columns=required_weather)

        part = part.group_by(
            [
                "file_date",
                "trip_id",
                "stop_id",
                "stop_sequence_int",
                "weather_hour",
            ]
        ).agg(
            pl.col("precipitation").first().alias("precipitation")
        )

        weather_frames.append(part)

    weather = pl.concat(weather_frames, how="vertical_relaxed")

    weather = weather.rename({"weather_hour": "_event_hour"})

    weather = weather.with_columns(
        pl.col("file_date").cast(pl.String),
        pl.col("trip_id").cast(pl.String),
        pl.col("stop_id").cast(pl.String),
        pl.col("stop_sequence_int").cast(pl.Int64),
        pl.col("_event_hour").cast(
            pl.Datetime("us", time_zone="Asia/Tokyo")
        ),
    )

    events = delay.with_columns(
        pl.col("file_date").cast(pl.String),
        pl.col("trip_id").cast(pl.String),
        pl.col("stop_id").cast(pl.String),
        pl.col("stop_sequence_int").cast(pl.Int64),
        pl.col("event_estimated_at")
        .dt.truncate("1h")
        .cast(pl.Datetime("us", time_zone="Asia/Tokyo"))
        .alias("_event_hour"),
    )

    weather = weather.unique(
        subset=[
            "file_date",
            "trip_id",
            "stop_id",
            "stop_sequence_int",
            "_event_hour",
        ],
        keep="first",
    )

    joined = events.join(
        weather,
        on=[
            "file_date",
            "trip_id",
            "stop_id",
            "stop_sequence_int",
            "_event_hour",
        ],
        how="left",
    )

    matched_count = joined.get_column("precipitation").is_not_null().sum()
    total_count = joined.height
    match_rate = matched_count / total_count if total_count else 0.0

    log(
        f"[INFO] Weather match: {matched_count:,}/{total_count:,} "
        f"({match_rate:.2%})"
    )

    stats = {
        "available": True,
        "partition_count": len(partitions),
        "matched_count": int(matched_count),
        "unmatched_count": int(total_count - matched_count),
        "match_rate": match_rate,
    }

    return joined, stats


def analyze_precipitation(
    weather: pl.DataFrame | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if weather is None:
        return [], []

    log("=== Analyzing precipitation amount ===")

    matched = weather.filter(pl.col("precipitation").is_not_null())

    matched = matched.with_columns(
        pl.when(pl.col("precipitation") <= 0)
        .then(pl.lit("降水なし"))
        .when(pl.col("precipitation") <= 0.5)
        .then(pl.lit("弱い降水（0超～0.5）"))
        .when(pl.col("precipitation") <= 2)
        .then(pl.lit("中程度（0.5超～2）"))
        .otherwise(pl.lit("強い降水（2超）"))
        .alias("_precipitation_group"),
        (pl.col("precipitation") > 0).alias("_is_rain"),
    )

    grouped = (
        matched.group_by("_precipitation_group")
        .agg(
            pl.len().alias("event_count"),
            pl.col("precipitation").mean().alias("mean_precipitation"),
            pl.col("delay_seconds").mean().alias("mean_delay"),
            pl.col("delay_seconds").median().alias("median_delay"),
            (pl.col("delay_seconds") >= 300)
            .mean()
            .alias("over_5min_rate"),
            (pl.col("delay_seconds") >= 600)
            .mean()
            .alias("over_10min_rate"),
        )
    )

    order = [
        "降水なし",
        "弱い降水（0超～0.5）",
        "中程度（0.5超～2）",
        "強い降水（2超）",
    ]
    grouped = grouped.with_columns(
        pl.col("_precipitation_group")
        .replace_strict(
            {name: index for index, name in enumerate(order)},
            return_dtype=pl.Int64,
        )
        .alias("_sort")
    ).sort("_sort")

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
    rows = grouped.to_dicts()
    labels = [row["_precipitation_group"] for row in rows]
    values = [row["mean_delay"] / 60 for row in rows]

    bars = ax.bar(labels, values)
    ax.set_title("降水量区分別の平均遅延")
    ax.set_xlabel("降水量区分")
    ax.set_ylabel("平均遅延（分）")
    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}分",
            ha="center",
            va="bottom",
        )

    save_figure(fig, "09_delay_by_precipitation_amount.png")

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
    x_positions = list(range(len(rows)))
    width = 0.36
    rate_5 = [row["over_5min_rate"] * 100 for row in rows]
    rate_10 = [row["over_10min_rate"] * 100 for row in rows]

    ax.bar(
        [position - width / 2 for position in x_positions],
        rate_5,
        width=width,
        label="5分以上",
    )
    ax.bar(
        [position + width / 2 for position in x_positions],
        rate_10,
        width=width,
        label="10分以上",
    )
    ax.set_title("降水量区分別の大幅遅延発生率")
    ax.set_xlabel("降水量区分")
    ax.set_ylabel("遅延発生率（%）")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, "10_major_delay_rate_by_precipitation.png")

    day_weather = (
        matched.group_by(["_day_type", "_precipitation_group"])
        .agg(
            pl.len().alias("event_count"),
            pl.col("delay_seconds").mean().alias("mean_delay"),
            (pl.col("delay_seconds") >= 300)
            .mean()
            .alias("over_5min_rate"),
        )
        .sort(["_day_type", "_precipitation_group"])
    )

    return rows, day_weather.to_dicts()


def load_predictions() -> pl.DataFrame | None:
    if not PREDICTIONS_PATH.exists():
        log(f"[WARN] Prediction file not found: {PREDICTIONS_PATH}")
        return None

    log("=== Loading test predictions ===")
    predictions = pl.read_parquet(PREDICTIONS_PATH)

    require_columns(
        predictions,
        ["delay_seconds", "model_prediction_seconds"],
        "テスト予測データ",
    )

    route_column = (
        "static_route_id"
        if "static_route_id" in predictions.columns
        else "route_id"
    )

    require_columns(predictions, [route_column], "テスト予測データ")

    if "model_error_seconds" not in predictions.columns:
        predictions = predictions.with_columns(
            (
                pl.col("model_prediction_seconds")
                - pl.col("delay_seconds")
            ).alias("model_error_seconds")
        )

    predictions = predictions.with_columns(
        pl.col(route_column).cast(pl.String).str.strip_chars().alias("static_route_id"),
        pl.col("model_error_seconds").cast(pl.Float64),
    )

    if "scheduled_event_datetime" in predictions.columns:
        predictions = add_calendar_columns(
            predictions,
            "scheduled_event_datetime",
        )
    else:
        predictions = predictions.with_columns(
            pl.lit(None).cast(pl.Int64).alias("_hour"),
            pl.lit("不明").alias("_day_type"),
            pl.lit(None).cast(pl.String).alias("_event_date"),
        )

    return predictions.filter(
        pl.col("model_error_seconds").is_not_null()
    )


def calculate_error_metrics(df: pl.DataFrame) -> dict[str, Any]:
    if df.height == 0:
        return {
            "count": 0,
            "mae": None,
            "rmse": None,
            "mean_error": None,
            "within_5min": None,
            "within_10min": None,
        }

    error = pl.col("model_error_seconds")

    result = df.select(
        pl.len().alias("count"),
        error.abs().mean().alias("mae"),
        (error.pow(2).mean().sqrt()).alias("rmse"),
        error.mean().alias("mean_error"),
        (error.abs() <= 300).mean().alias("within_5min"),
        (error.abs() <= 600).mean().alias("within_10min"),
    ).to_dicts()[0]

    return result


def analyze_prediction_errors(
    predictions: pl.DataFrame | None,
    routes: pl.DataFrame,
    min_route_rows: int,
) -> dict[str, Any] | None:
    if predictions is None:
        return None

    log("=== Analyzing prediction errors ===")

    # 1. 路線別MAE
    route_metrics = (
        predictions.group_by("static_route_id")
        .agg(
            pl.len().alias("event_count"),
            pl.col("model_error_seconds")
            .abs()
            .mean()
            .alias("mae"),
            pl.col("model_error_seconds")
            .pow(2)
            .mean()
            .sqrt()
            .alias("rmse"),
            pl.col("model_error_seconds")
            .mean()
            .alias("mean_error"),
        )
        .filter(pl.col("event_count") >= min_route_rows)
        .join(routes, on="static_route_id", how="left")
        .with_columns(
            pl.col("route_name").fill_null(
                pl.concat_str(
                    [pl.lit("ID "), pl.col("static_route_id")]
                )
            )
        )
        .sort("mae", descending=True)
    )

    worst_routes = route_metrics.head(15)

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
    route_rows = worst_routes.to_dicts()
    labels = [row["route_name"] for row in route_rows]
    values = [row["mae"] for row in route_rows]

    ax.barh(labels[::-1], values[::-1])
    ax.set_title("路線別LightGBM予測誤差（MAE）")
    ax.set_xlabel("平均絶対誤差（秒）")
    ax.set_ylabel("路線")
    ax.grid(axis="x", alpha=0.3)
    save_figure(fig, "11_model_mae_by_route.png")

    # 2. 時間帯別MAE
    hourly = (
        predictions.filter(pl.col("_hour").is_not_null())
        .group_by("_hour")
        .agg(
            pl.len().alias("event_count"),
            pl.col("model_error_seconds")
            .abs()
            .mean()
            .alias("mae"),
            pl.col("model_error_seconds")
            .pow(2)
            .mean()
            .sqrt()
            .alias("rmse"),
        )
        .sort("_hour")
    )

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
    ax.plot(
        hourly.get_column("_hour").to_list(),
        hourly.get_column("mae").to_list(),
        marker="o",
        label="MAE",
    )
    ax.plot(
        hourly.get_column("_hour").to_list(),
        hourly.get_column("rmse").to_list(),
        marker="s",
        label="RMSE",
    )
    ax.set_title("時間帯別LightGBM予測誤差")
    ax.set_xlabel("予定時刻の時間帯")
    ax.set_ylabel("予測誤差（秒）")
    ax.set_xticks(range(24))
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "12_model_error_by_hour.png")

    # 3. 到着・出発別
    event_type_metrics: list[dict[str, Any]] = []
    if "event_type" in predictions.columns:
        event_type = (
            predictions.group_by("event_type")
            .agg(
                pl.len().alias("event_count"),
                pl.col("model_error_seconds")
                .abs()
                .mean()
                .alias("mae"),
                pl.col("model_error_seconds")
                .pow(2)
                .mean()
                .sqrt()
                .alias("rmse"),
                pl.col("model_error_seconds")
                .mean()
                .alias("mean_error"),
                (pl.col("model_error_seconds").abs() <= 300)
                .mean()
                .alias("within_5min"),
                (pl.col("model_error_seconds").abs() <= 600)
                .mean()
                .alias("within_10min"),
            )
            .sort("event_type")
        )
        event_type_metrics = event_type.to_dicts()

        fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
        event_rows = event_type.to_dicts()
        labels = [row["event_type"] for row in event_rows]
        values = [row["mae"] for row in event_rows]

        bars = ax.bar(labels, values)
        ax.set_title("到着・出発別LightGBM予測誤差")
        ax.set_xlabel("イベント種別")
        ax.set_ylabel("MAE（秒）")
        ax.grid(axis="y", alpha=0.3)

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.1f}秒",
                ha="center",
                va="bottom",
            )

        save_figure(fig, "13_model_error_by_event_type.png")

    overall = calculate_error_metrics(predictions)

    log(f"Prediction rows: {predictions.height:,}")
    log(f"MAE: {overall['mae']:.2f} sec")
    log(f"RMSE: {overall['rmse']:.2f} sec")

    return {
        "overall": overall,
        "route_metrics": route_metrics.to_dicts(),
        "hourly_metrics": hourly.to_dicts(),
        "event_type_metrics": event_type_metrics,
        "worst_routes": worst_routes.to_dicts(),
    }


def write_summary(
    route_stats: dict[str, Any],
    route_weekday_rows: list[dict[str, Any]],
    hourly_rows: list[dict[str, Any]],
    precipitation_rows: list[dict[str, Any]],
    day_weather_rows: list[dict[str, Any]],
    weather_stats: dict[str, Any],
    prediction_stats: dict[str, Any] | None,
    min_route_rows: int,
) -> None:
    log("=== Writing deep dive summary ===")

    lines: list[str] = [
        "# 最終発表会用 追加分析サマリー",
        "",
        "## 1. 路線ID対応監査",
        "",
        f"- 遅延データの路線ID数: {route_stats['delay_route_count']}",
        f"- GTFS routes.txtの路線ID数: {route_stats['gtfs_route_count']}",
        f"- GTFS対応済み路線ID数: {route_stats['matched_route_count']}",
        f"- GTFS未対応路線ID数: {route_stats['unmatched_route_count']}",
        f"- 未対応路線に属するイベント数: {route_stats['unmatched_event_count']:,}",
        f"- GTFSファイル: `{route_stats['routes_path']}`",
        "",
        "### GTFS未対応ID",
        "",
        "| static_route_id | イベント数 |",
        "|---|---:|",
    ]

    if route_stats["unmatched_ids"]:
        for row in route_stats["unmatched_ids"]:
            lines.append(
                f"| {row['static_route_id']} | {row['event_count']:,} |"
            )
    else:
        lines.append("| なし | 0 |")

    lines.extend(
        [
            "",
            "※遅延データのstatic_route_idとGTFS routes.txtのroute_idを文字列として照合した。",
            "",
            "## 2. 路線別・曜日区分別の遅延",
            "",
            f"- 路線別集計の最低サンプル数: {min_route_rows}件",
            "- 対象は最低サンプル数を満たす路線。",
            "",
            "| 路線ID | 路線名 | 曜日区分 | イベント数 | 平均遅延 | 中央値 | 5分以上の割合 |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )

    for row in route_weekday_rows:
        route_name = row.get("route_name") or row["static_route_id"]
        lines.append(
            f"| {row['static_route_id']} | {route_name} | {row['_day_type']} "
            f"| {row['event_count']:,} "
            f"| {row['mean_delay']:.1f}秒 "
            f"| {row['median_delay']:.1f}秒 "
            f"| {row['over_5min_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 3. 時間帯別・曜日区分別の遅延",
            "",
            "| 曜日区分 | 時間帯 | イベント数 | 平均遅延 | 中央値 |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for row in hourly_rows:
        lines.append(
            f"| {row['_day_type']} | {row['_hour']}時 "
            f"| {row['event_count']:,} "
            f"| {row['mean_delay']:.1f}秒 "
            f"| {row['median_delay']:.1f}秒 |"
        )

    lines.extend(
        [
            "",
            "## 4. 降水量別の遅延",
            "",
        ]
    )

    if not weather_stats.get("available"):
        lines.append("天候データが見つからなかったため、分析を実施していない。")
    else:
        lines.extend(
            [
                f"- 天候データ結合件数: {weather_stats['matched_count']:,}",
                f"- 天候データ未結合件数: {weather_stats['unmatched_count']:,}",
                f"- 天候データ結合率: {weather_stats['match_rate']:.2%}",
                "",
                "| 降水量区分 | イベント数 | 平均降水量 | 平均遅延 | 中央値 | 5分以上 | 10分以上 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )

        for row in precipitation_rows:
            lines.append(
                f"| {row['_precipitation_group']} "
                f"| {row['event_count']:,} "
                f"| {row['mean_precipitation']:.3f} "
                f"| {row['mean_delay']:.1f}秒 "
                f"| {row['median_delay']:.1f}秒 "
                f"| {row['over_5min_rate']:.2%} "
                f"| {row['over_10min_rate']:.2%} |"
            )

        lines.extend(
            [
                "",
                "### 曜日区分と降水量区分の組み合わせ",
                "",
                "| 曜日区分 | 降水量区分 | イベント数 | 平均遅延 | 5分以上の割合 |",
                "|---|---|---:|---:|---:|",
            ]
        )

        for row in day_weather_rows:
            lines.append(
                f"| {row['_day_type']} | {row['_precipitation_group']} "
                f"| {row['event_count']:,} "
                f"| {row['mean_delay']:.1f}秒 "
                f"| {row['over_5min_rate']:.2%} |"
            )

    lines.extend(
        [
            "",
            "## 5. LightGBM予測誤差の追加分析",
            "",
        ]
    )

    if prediction_stats is None:
        lines.append("テスト予測ファイルが存在しないため、予測誤差分析を実施していない。")
    else:
        overall = prediction_stats["overall"]
        lines.extend(
            [
                f"- 対象行数: {overall['count']:,}",
                f"- MAE: {overall['mae']:.2f}秒（{overall['mae'] / 60:.2f}分）",
                f"- RMSE: {overall['rmse']:.2f}秒（{overall['rmse'] / 60:.2f}分）",
                f"- 平均誤差: {overall['mean_error']:.2f}秒",
                f"- 5分以内: {overall['within_5min']:.2%}",
                f"- 10分以内: {overall['within_10min']:.2%}",
                "",
                "### 路線別MAE（上位15路線）",
                "",
                "| 路線ID | 路線名 | イベント数 | MAE | RMSE | 平均誤差 |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )

        for row in prediction_stats["worst_routes"]:
            lines.append(
                f"| {row['static_route_id']} | {row['route_name']} "
                f"| {row['event_count']:,} "
                f"| {row['mae']:.1f}秒 "
                f"| {row['rmse']:.1f}秒 "
                f"| {row['mean_error']:.1f}秒 |"
            )

        lines.extend(
            [
                "",
                "### 時間帯別MAE・RMSE",
                "",
                "| 時間帯 | イベント数 | MAE | RMSE |",
                "|---:|---:|---:|---:|",
            ]
        )

        for row in prediction_stats["hourly_metrics"]:
            lines.append(
                f"| {row['_hour']}時 | {row['event_count']:,} "
                f"| {row['mae']:.1f}秒 | {row['rmse']:.1f}秒 |"
            )

        lines.extend(
            [
                "",
                "### 到着・出発別の評価",
                "",
                "| イベント種別 | イベント数 | MAE | RMSE | 平均誤差 | 5分以内 | 10分以内 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )

        for row in prediction_stats["event_type_metrics"]:
            lines.append(
                f"| {row['event_type']} | {row['event_count']:,} "
                f"| {row['mae']:.1f}秒 "
                f"| {row['rmse']:.1f}秒 "
                f"| {row['mean_error']:.1f}秒 "
                f"| {row['within_5min']:.2%} "
                f"| {row['within_10min']:.2%} |"
            )

    lines.extend(
        [
            "",
            "## 6. 生成した追加グラフ",
            "",
            "- `07_route_delay_by_day_type.png`: 路線別・曜日区分別平均遅延",
            "- `08_hourly_delay_by_day_type.png`: 時間帯別・曜日区分別平均遅延",
            "- `09_delay_by_precipitation_amount.png`: 降水量区分別平均遅延",
            "- `10_major_delay_rate_by_precipitation.png`: 降水量区分別の大幅遅延率",
            "- `11_model_mae_by_route.png`: 路線別モデルMAE",
            "- `12_model_error_by_hour.png`: 時間帯別モデル誤差",
            "- `13_model_error_by_event_type.png`: 到着・出発別モデル誤差",
            "- `06_route_id_mapping_audit.csv`: 路線ID対応監査のCSV",
            "",
            "## 7. 集計上の注意",
            "",
            "- 遅延時間は秒単位。負の値（早着）もそのまま含める。",
            "- 曜日区分は予定イベント日時で判定し、土日と2026-11-03・2026-11-23を土日祝とした。",
            "- 路線別分析はイベント数が最低サンプル数以上の路線を対象とした。",
            "- 降水量区分は0、0超～0.5、0.5超～2、2超の4区分とした。",
            "- 降水量はweather_hourに対応する値であり、雨の原因や因果関係を示すものではない。",
            "- モデル誤差はmodel_prediction_seconds - delay_secondsとして扱う。",
            "- MAEとRMSEはテスト予測ファイルに基づく。ONNX Runtimeによる再推論結果ではない。",
            "- 路線別・時間帯別の結果はサンプル数の違いに注意して解釈する。",
            "",
        ]
    )

    output_path = OUTPUT_DIR / "presentation_deep_dive_summary.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    log(f"[OK] {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="最終発表会向けの追加分析と可視化を実行する。"
    )
    parser.add_argument(
        "--min-route-rows",
        type=int,
        default=500,
        help="路線別分析に使用する最低イベント数（default: 500）",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.min_route_rows < 1:
        raise ValueError("--min-route-rowsは1以上を指定してください。")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log("=== Loading delay dataset ===")
    delay = load_delay_data()

    log("=== Loading GTFS route names ===")
    routes, routes_path = load_routes()
    log(f"GTFS routes: {routes.height}")
    log(f"GTFS routes.txt: {routes_path}")

    _, route_stats = audit_route_mapping(
        delay,
        routes,
        routes_path,
    )

    _, route_weekday_rows = analyze_route_weekday(
        delay,
        routes,
        args.min_route_rows,
    )

    hourly_rows = analyze_hourly_delay(delay)

    weather, weather_stats = load_weather_joined(delay)
    precipitation_rows, day_weather_rows = analyze_precipitation(weather)

    predictions = load_predictions()
    prediction_stats = analyze_prediction_errors(
        predictions,
        routes,
        args.min_route_rows,
    )

    write_summary(
        route_stats=route_stats,
        route_weekday_rows=route_weekday_rows,
        hourly_rows=hourly_rows,
        precipitation_rows=precipitation_rows,
        day_weather_rows=day_weather_rows,
        weather_stats=weather_stats,
        prediction_stats=prediction_stats,
        min_route_rows=args.min_route_rows,
    )

    log("")
    log("=== Completed ===")
    log(f"Output directory: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        log(f"[ERROR] {type(exc).__name__}: {exc}")
        raise
