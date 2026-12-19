
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib_fontja
import numpy as np
import polars as pl


BASE_DIR = Path(__file__).resolve().parents[1]

DEFAULT_TRIP_UPDATES_DIR = (
    BASE_DIR / "data/analytics/stop_observations/trip_updates"
)
DEFAULT_VEHICLE_POSITIONS_DIR = (
    BASE_DIR / "data/analytics/normalized/vehicle_positions"
)
DEFAULT_DELAY_DATASET = (
    BASE_DIR
    / "data/analytics/ml/vehicle_stop_delay_dataset/stop_delay_dataset.parquet"
)
DEFAULT_EVENT_AUDIT = (
    BASE_DIR
    / "data/analytics/ml/vehicle_stop_event_labels/event_label_audit.parquet"
)
DEFAULT_OUTPUT_DIR = (
    BASE_DIR / "data/analytics/project_visualizations"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="京都市バス分析プロジェクト全体の可視化"
    )
    parser.add_argument(
        "--trip-updates-dir",
        type=Path,
        default=DEFAULT_TRIP_UPDATES_DIR,
    )
    parser.add_argument(
        "--vehicle-positions-dir",
        type=Path,
        default=DEFAULT_VEHICLE_POSITIONS_DIR,
    )
    parser.add_argument(
        "--delay-dataset",
        type=Path,
        default=DEFAULT_DELAY_DATASET,
    )
    parser.add_argument(
        "--event-audit",
        type=Path,
        default=DEFAULT_EVENT_AUDIT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--min-route-samples",
        type=int,
        default=100,
        help="路線別分析に必要な最小サンプル数",
    )
    parser.add_argument(
        "--top-n-routes",
        type=int,
        default=20,
        help="路線別グラフに表示する路線数",
    )
    return parser.parse_args()


def configure_plot_style() -> None:
    """日本語フォントとグラフの共通設定。"""
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.titlesize"] = 15
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 10


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {path.name}")


def count_daily_partitions(directory: Path, label: str) -> pl.DataFrame:
    """date=YYYY-MM-DD/data.parquetを走査して日別件数を集計する。"""
    if not directory.exists():
        warnings.warn(f"{label}のディレクトリがありません: {directory}")
        return pl.DataFrame(
            schema={
                "date": pl.String,
                "count": pl.Int64,
                "dataset": pl.String,
            }
        )

    rows = []

    for file_path in sorted(directory.glob("date=*/data.parquet")):
        date = file_path.parent.name.replace("date=", "")

        try:
            count = (
                pl.scan_parquet(file_path)
                .select(pl.len().alias("count"))
                .collect()
                .item()
            )
            rows.append({
                "date": date,
                "count": int(count),
                "dataset": label,
            })
        except Exception as exc:
            warnings.warn(
                f"読み込み失敗: {file_path} ({exc})"
            )

    return pl.DataFrame(
        rows,
        schema={
            "date": pl.String,
            "count": pl.Int64,
            "dataset": pl.String,
        },
    ) if rows else pl.DataFrame(
        schema={
            "date": pl.String,
            "count": pl.Int64,
            "dataset": pl.String,
        }
    )


def visualize_collection_counts(args: argparse.Namespace) -> None:
    """Trip UpdatesとVehicle Positionsの日別件数を可視化する。"""
    trip_updates = count_daily_partitions(
        args.trip_updates_dir,
        "Trip Updates観測",
    )
    vehicle_positions = count_daily_partitions(
        args.vehicle_positions_dir,
        "Vehicle Positions",
    )

    combined = pl.concat(
        [trip_updates, vehicle_positions],
        how="vertical",
    )

    if combined.is_empty():
        print("[SKIP] 日別データ収集件数")
        return

    combined.write_csv(
        args.output_dir / "collection_counts.csv"
    )

    pivot = combined.pivot(
        on="dataset",
        index="date",
        values="count",
        aggregate_function="sum",
    ).sort("date")

    dates = pivot["date"].to_list()

    fig, ax = plt.subplots(figsize=(14, 6))

    for column in pivot.columns:
        if column == "date":
            continue

        values = pivot[column].fill_null(0).to_list()
        ax.plot(
            dates,
            values,
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=column,
        )

    ax.set_title("36日間の日別データ収集件数")
    ax.set_xlabel("収集日")
    ax.set_ylabel("レコード数")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        args.output_dir / "01_collection_counts.png",
    )


def load_delay_dataset(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"遅延データセットがありません: {path}"
        )

    df = pl.read_parquet(path)

    required = [
        "delay_seconds",
        "event_type",
        "static_route_id",
        "scheduled_event_datetime",
    ]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            f"遅延データセットに必要な列がありません: {missing}"
        )

    df = df.with_columns(
        pl.col("delay_seconds").cast(pl.Float64, strict=False)
    ).filter(
        pl.col("delay_seconds").is_not_null()
        & pl.col("delay_seconds").is_finite()
    )

    if isinstance(
        df.schema["scheduled_event_datetime"],
        pl.String,
    ):
        df = df.with_columns(
            pl.col("scheduled_event_datetime")
            .str.to_datetime(strict=False)
        )

    df = df.with_columns(
        pl.col("scheduled_event_datetime")
        .dt.hour()
        .alias("hour")
    )

    return df


def visualize_delay_distribution(
    df: pl.DataFrame,
    output_dir: Path,
) -> None:
    """遅延時間全体の分布を可視化する。"""
    values = df["delay_seconds"].to_numpy()
    q01, q99 = np.percentile(values, [1, 99])

    clipped = values[
        (values >= q01) & (values <= q99)
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        clipped / 60,
        bins=80,
        alpha=0.8,
        density=True,
    )

    median = float(np.median(values))
    mean = float(np.mean(values))

    ax.axvline(
        median / 60,
        linestyle="--",
        linewidth=2,
        label=f"中央値: {median / 60:.1f}分",
    )
    ax.axvline(
        mean / 60,
        linestyle=":",
        linewidth=2,
        label=f"平均値: {mean / 60:.1f}分",
    )

    ax.set_title("京都市バスの遅延時間の分布")
    ax.set_xlabel("遅延時間（分）")
    ax.set_ylabel("確率密度")
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        output_dir / "02_delay_distribution.png",
    )

    summary = pl.DataFrame({
        "指標": [
            "件数",
            "平均値（秒）",
            "中央値（秒）",
            "標準偏差（秒）",
            "第1四分位数（秒）",
            "第3四分位数（秒）",
            "第90百分位数（秒）",
            "第95百分位数（秒）",
            "第99百分位数（秒）",
            "最小値（秒）",
            "最大値（秒）",
        ],
        "値": [
            float(len(values)),
            float(np.mean(values)),
            float(np.median(values)),
            float(np.std(values)),
            float(np.percentile(values, 25)),
            float(np.percentile(values, 75)),
            float(np.percentile(values, 90)),
            float(np.percentile(values, 95)),
            float(np.percentile(values, 99)),
            float(np.min(values)),
            float(np.max(values)),
        ],
    })

    summary.write_csv(
        output_dir / "delay_distribution_summary.csv"
    )


def visualize_route_delay(
    df: pl.DataFrame,
    output_dir: Path,
    min_samples: int,
    top_n: int,
) -> None:
    """路線ごとの遅延時間を比較する。"""
    grouped = (
        df.group_by("static_route_id")
        .agg([
            pl.len().alias("sample_count"),
            pl.col("delay_seconds").mean().alias("mean_delay"),
            pl.col("delay_seconds").median().alias("median_delay"),
            pl.col("delay_seconds").quantile(0.9).alias("p90_delay"),
        ])
        .filter(pl.col("sample_count") >= min_samples)
        .sort("median_delay", descending=True)
        .head(top_n)
    )

    if grouped.is_empty():
        print("[SKIP] 路線別遅延傾向")
        return

    grouped.write_csv(
        output_dir / "route_delay_summary.csv"
    )

    labels = grouped["static_route_id"].cast(pl.String).to_list()
    values = (
        grouped["median_delay"].to_numpy() / 60
    )
    counts = grouped["sample_count"].to_list()

    fig, ax = plt.subplots(
        figsize=(11, max(6, len(labels) * 0.35))
    )

    y = np.arange(len(labels))
    bars = ax.barh(y, values)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_title("路線別の遅延時間（中央値）")
    ax.set_xlabel("遅延時間（分）")
    ax.set_ylabel("GTFS Static 路線ID")
    ax.grid(axis="x", alpha=0.3)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f"  n={count:,}",
            va="center",
            fontsize=8,
        )

    save_figure(
        fig,
        output_dir / "03_route_delay.png",
    )


def visualize_hourly_delay(
    df: pl.DataFrame,
    output_dir: Path,
) -> None:
    """時間帯ごとの遅延時間を可視化する。"""
    grouped = (
        df.group_by("hour")
        .agg([
            pl.len().alias("sample_count"),
            pl.col("delay_seconds").median().alias("median_delay"),
            pl.col("delay_seconds").mean().alias("mean_delay"),
            pl.col("delay_seconds").quantile(0.9).alias("p90_delay"),
        ])
        .sort("hour")
    )

    grouped.write_csv(
        output_dir / "hourly_delay_summary.csv"
    )

    hours = grouped["hour"].to_list()

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        hours,
        grouped["median_delay"].to_numpy() / 60,
        marker="o",
        label="中央値",
    )
    ax.plot(
        hours,
        grouped["mean_delay"].to_numpy() / 60,
        marker="o",
        label="平均値",
    )
    ax.plot(
        hours,
        grouped["p90_delay"].to_numpy() / 60,
        marker="o",
        linestyle="--",
        label="90パーセンタイル",
    )

    ax.set_title("時間帯別の遅延傾向")
    ax.set_xlabel("時刻")
    ax.set_ylabel("遅延時間（分）")
    ax.set_xticks(range(24))
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        output_dir / "04_hourly_delay.png",
    )


def visualize_event_quality(
    path: Path,
    output_dir: Path,
) -> None:
    """イベント推定の採用率・除外理由を可視化する。"""
    if not path.exists():
        warnings.warn(f"イベント監査データがありません: {path}")
        return

    df = pl.read_parquet(path)

    required = [
        "event_type",
        "is_high_quality",
        "exclusion_reason",
    ]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            f"イベント監査データに必要な列がありません: {missing}"
        )

    quality = (
        df.group_by("event_type")
        .agg([
            pl.len().alias("total_count"),
            pl.col("is_high_quality")
            .cast(pl.Boolean)
            .sum()
            .alias("high_quality_count"),
        ])
        .with_columns(
            (
                pl.col("high_quality_count")
                / pl.col("total_count")
                * 100
            ).alias("quality_rate_percent")
        )
    )

    quality.write_csv(
        output_dir / "event_quality_summary.csv"
    )

    labels = quality["event_type"].to_list()
    rates = quality["quality_rate_percent"].to_numpy()
    counts = quality["total_count"].to_list()

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(labels, rates)

    ax.set_title("到着・出発イベントの推定品質")
    ax.set_xlabel("イベント種別")
    ax.set_ylabel("高品質イベントの割合（%）")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)

    for bar, rate, count in zip(bars, rates, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{rate:.1f}%\n(n={count:,})",
            ha="center",
            va="bottom",
        )

    save_figure(
        fig,
        output_dir / "05_event_quality.png",
    )

    # 除外理由別件数
    rejected = df.filter(
        pl.col("is_high_quality").cast(pl.Boolean) == False
    )

    if not rejected.is_empty():
        reason_counts = (
            rejected.group_by("exclusion_reason")
            .agg(pl.len().alias("count"))
            .sort("count", descending=True)
        )

        reason_counts.write_csv(
            output_dir / "event_exclusion_reasons.csv"
        )

        reason_counts = reason_counts.filter(
            pl.col("exclusion_reason").is_not_null()
        )

        if not reason_counts.is_empty():
            labels = [
                str(value)
                for value in reason_counts["exclusion_reason"].to_list()
            ]
            counts = reason_counts["count"].to_list()

            fig, ax = plt.subplots(figsize=(11, 6))
            y = np.arange(len(labels))

            ax.barh(y, counts)
            ax.set_yticks(y)
            ax.set_yticklabels(labels)
            ax.invert_yaxis()
            ax.set_title("イベント推定の除外理由")
            ax.set_xlabel("除外件数")
            ax.grid(axis="x", alpha=0.3)

            save_figure(
                fig,
                output_dir / "06_event_exclusion_reasons.png",
            )


def visualize_event_intervals(
    path: Path,
    output_dir: Path,
) -> None:
    """イベント推定時の観測間隔を可視化する。"""
    if not path.exists():
        warnings.warn(f"イベント監査データがありません: {path}")
        return

    df = pl.read_parquet(path)

    required = [
        "event_type",
        "event_interval_seconds",
        "is_high_quality",
    ]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            f"イベント監査データに必要な列がありません: {missing}"
        )

    df = df.with_columns(
        pl.col("event_interval_seconds")
        .cast(pl.Float64, strict=False)
    ).filter(
        pl.col("is_high_quality").cast(pl.Boolean)
        & pl.col("event_interval_seconds").is_not_null()
        & pl.col("event_interval_seconds").is_finite()
        & (pl.col("event_interval_seconds") >= 0)
    )

    if df.is_empty():
        print("[SKIP] イベント観測間隔")
        return

    event_types = df["event_type"].unique().to_list()

    fig, ax = plt.subplots(figsize=(10, 6))

    for event_type in event_types:
        values = (
            df.filter(pl.col("event_type") == event_type)
            ["event_interval_seconds"]
            .to_numpy()
        )

        ax.hist(
            values,
            bins=40,
            alpha=0.5,
            label=str(event_type),
            density=True,
        )

    ax.set_title("イベント推定に使用した観測間隔の分布")
    ax.set_xlabel("観測間隔（秒）")
    ax.set_ylabel("確率密度")
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        output_dir / "07_event_interval_distribution.png",
    )

    interval_summary = (
        df.group_by("event_type")
        .agg([
            pl.len().alias("sample_count"),
            pl.col("event_interval_seconds").median().alias("median_seconds"),
            pl.col("event_interval_seconds").quantile(0.9).alias("p90_seconds"),
            pl.col("event_interval_seconds").max().alias("max_seconds"),
        ])
    )

    interval_summary.write_csv(
        output_dir / "event_interval_summary.csv"
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    configure_plot_style()

    print("=== 京都市バス分析プロジェクト可視化 ===")

    print("\n[1] 日別データ収集件数")
    visualize_collection_counts(args)

    print("\n[2] 遅延データ読み込み")
    delay_df = load_delay_dataset(args.delay_dataset)
    print(f"遅延データ件数: {delay_df.height:,}")

    print("\n[3] 遅延時間の分布")
    visualize_delay_distribution(
        delay_df,
        args.output_dir,
    )

    print("\n[4] 路線別遅延傾向")
    visualize_route_delay(
        delay_df,
        args.output_dir,
        args.min_route_samples,
        args.top_n_routes,
    )

    print("\n[5] 時間帯別遅延傾向")
    visualize_hourly_delay(
        delay_df,
        args.output_dir,
    )

    print("\n[6] イベント推定品質")
    visualize_event_quality(
        args.event_audit,
        args.output_dir,
    )

    print("\n[7] イベント推定の観測間隔")
    visualize_event_intervals(
        args.event_audit,
        args.output_dir,
    )

    print("\n=== 可視化完了 ===")
    print(f"出力先: {args.output_dir.resolve()}")

    for path in sorted(args.output_dir.iterdir()):
        if path.is_file():
            print(f"  {path.name}")


if __name__ == "__main__":
    main()
