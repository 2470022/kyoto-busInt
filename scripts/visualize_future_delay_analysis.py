from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import matplotlib_fontja
import numpy as np
import polars as pl


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    BASE_DIR
    / "data/analytics/ml/future_delay_model_lightgbm/test_predictions.parquet"
)
DEFAULT_OUTPUT = (
    BASE_DIR
    / "data/analytics/ml/future_delay_model_lightgbm/visualizations"
)

REQUIRED_COLUMNS = [
    "delay_seconds",
    "model_prediction_seconds",
    "baseline_prediction_seconds",
    "event_type",
    "static_route_id",
    "scheduled_event_datetime",
    "file_date",
]


def configure_japanese_font() -> str:
    """利用可能な日本語フォントを検出してMatplotlibに設定する。"""
    candidates = [
        "Noto Sans CJK JP",
        "Noto Sans JP",
        "IPAexGothic",
        "IPAGothic",
        "Yu Gothic",
        "Meiryo",
        "Hiragino Sans",
        "TakaoGothic",
    ]

    available_fonts = {
        font.name for font in font_manager.fontManager.ttflist
    }

    for font_name in candidates:
        if font_name in available_fonts:
            plt.rcParams["font.family"] = font_name
            plt.rcParams["axes.unicode_minus"] = False
            print(f"[INFO] 日本語フォント: {font_name}")
            return font_name

    plt.rcParams["axes.unicode_minus"] = False
    warnings.warn(
        "日本語対応フォントが見つかりません。"
        "グラフの日本語が文字化けする可能性があります。"
        "Noto Sans CJK JPまたはIPAexGothicの導入を推奨します。"
    )
    return "default"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将来遅延予測モデルの評価結果を日本語で可視化する"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="予測結果Parquetファイル",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="グラフの出力先ディレクトリ",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="路線別グラフに表示する上位グループ数",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=30,
        help="グループ別評価に必要な最小サンプル数",
    )
    parser.add_argument(
        "--scatter-sample-size",
        type=int,
        default=20000,
        help="散布図に使用する最大サンプル数",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="散布図のサンプリング乱数シード",
    )
    return parser.parse_args()


def load_data(input_path: Path) -> pl.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(
            f"入力ファイルが見つかりません: {input_path}"
        )

    df = pl.read_parquet(input_path)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]
    if missing:
        raise ValueError(
            f"入力データに必要な列がありません: {missing}\n"
            f"実際の列: {df.columns}"
        )

    print("=== 入力データ ===")
    print(f"ファイル: {input_path}")
    print(f"行数: {df.height:,}")
    print(f"列数: {df.width}")

    return df


def prepare_data(df: pl.DataFrame) -> pl.DataFrame:
    """評価に必要な列を数値化し、誤差・時間帯を追加する。"""
    df = df.with_columns([
        pl.col("delay_seconds").cast(pl.Float64, strict=False),
        pl.col("model_prediction_seconds").cast(
            pl.Float64, strict=False
        ),
        pl.col("baseline_prediction_seconds").cast(
            pl.Float64, strict=False
        ),
    ])

    df = df.filter(
        pl.col("delay_seconds").is_not_null()
        & pl.col("model_prediction_seconds").is_not_null()
        & pl.col("baseline_prediction_seconds").is_not_null()
        & pl.col("delay_seconds").is_finite()
        & pl.col("model_prediction_seconds").is_finite()
        & pl.col("baseline_prediction_seconds").is_finite()
    )

    if df.is_empty():
        raise ValueError("有効な予測データがありません。")

    datetime_dtype = df.schema["scheduled_event_datetime"]

    if isinstance(datetime_dtype, pl.String):
        df = df.with_columns(
            pl.col("scheduled_event_datetime")
            .str.to_datetime(strict=False)
        )

    df = df.with_columns([
        (
            pl.col("model_prediction_seconds")
            - pl.col("delay_seconds")
        ).alias("__model_error"),
        (
            pl.col("baseline_prediction_seconds")
            - pl.col("delay_seconds")
        ).alias("__baseline_error"),
        pl.col("model_prediction_seconds")
        .sub(pl.col("delay_seconds"))
        .abs()
        .alias("__model_absolute_error"),
        pl.col("baseline_prediction_seconds")
        .sub(pl.col("delay_seconds"))
        .abs()
        .alias("__baseline_absolute_error"),
    ])

    df = df.with_columns(
        pl.col("scheduled_event_datetime")
        .dt.hour()
        .alias("__hour")
    )

    df = df.with_columns(
        pl.col("file_date").cast(pl.String).alias("__date")
    )

    print("\n=== 有効データ ===")
    print(f"有効行数: {df.height:,}")
    print(f"除外行数: {df.height if False else 0:,}")

    return df


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    errors = predicted - actual
    absolute_errors = np.abs(errors)

    return {
        "MAE": float(np.mean(absolute_errors)),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "平均誤差": float(np.mean(errors)),
        "5分以内の割合": float(
            np.mean(absolute_errors <= 300)
        ),
        "10分以内の割合": float(
            np.mean(absolute_errors <= 600)
        ),
    }


def save_model_comparison(
    df: pl.DataFrame,
    output_dir: Path,
) -> dict[str, dict[str, float]]:
    actual = df["delay_seconds"].to_numpy()
    model = df["model_prediction_seconds"].to_numpy()
    baseline = df["baseline_prediction_seconds"].to_numpy()

    metrics = {
        "LightGBM": calculate_metrics(actual, model),
        "過去の中央値": calculate_metrics(actual, baseline),
    }

    labels = ["平均絶対誤差（MAE）", "二乗平均平方根誤差（RMSE）"]
    model_values = [
        metrics["LightGBM"]["MAE"],
        metrics["LightGBM"]["RMSE"],
    ]
    baseline_values = [
        metrics["過去の中央値"]["MAE"],
        metrics["過去の中央値"]["RMSE"],
    ]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(
        x - width / 2,
        model_values,
        width,
        label="LightGBM",
    )
    bars2 = ax.bar(
        x + width / 2,
        baseline_values,
        width,
        label="過去の中央値",
    )

    ax.set_title("予測モデルの性能比較", fontsize=16)
    ax.set_ylabel("予測誤差（秒）")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax.bar_label(bars1, fmt="%.1f", padding=3)
    ax.bar_label(bars2, fmt="%.1f", padding=3)

    fig.tight_layout()
    fig.savefig(
        output_dir / "01_model_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    metrics_rows = []
    for model_name, values in metrics.items():
        row = {"model": model_name}
        row.update(values)
        metrics_rows.append(row)

    pl.DataFrame(metrics_rows).write_csv(
        output_dir / "visualization_metrics.csv"
    )

    return metrics


def save_actual_vs_predicted(
    df: pl.DataFrame,
    output_dir: Path,
    sample_size: int,
    seed: int,
) -> None:
    if df.height > sample_size:
        sampled = df.sample(
            n=sample_size,
            seed=seed,
        )
    else:
        sampled = df

    actual = sampled["delay_seconds"].to_numpy()
    predicted = sampled["model_prediction_seconds"].to_numpy()

    lower = float(min(np.min(actual), np.min(predicted)))
    upper = float(max(np.max(actual), np.max(predicted)))

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(
        actual,
        predicted,
        alpha=0.25,
        s=10,
        label="予測結果",
    )
    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        linewidth=2,
        label="理想的な予測",
    )

    ax.set_title(
        "実測遅延時間と予測遅延時間の比較",
        fontsize=15,
    )
    ax.set_xlabel("実測遅延時間（秒）")
    ax.set_ylabel("予測遅延時間（秒）")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        output_dir / "02_actual_vs_predicted.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_error_distribution(
    df: pl.DataFrame,
    output_dir: Path,
) -> None:
    model_errors = df["__model_error"].to_numpy()
    baseline_errors = df["__baseline_error"].to_numpy()

    combined = np.concatenate([
        np.abs(model_errors),
        np.abs(baseline_errors),
    ])
    limit = float(np.percentile(combined, 99))

    model_clipped = model_errors[
        np.abs(model_errors) <= limit
    ]
    baseline_clipped = baseline_errors[
        np.abs(baseline_errors) <= limit
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        baseline_clipped,
        bins=60,
        alpha=0.5,
        label="過去の中央値",
        density=True,
    )
    ax.hist(
        model_clipped,
        bins=60,
        alpha=0.5,
        label="LightGBM",
        density=True,
    )

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title("予測誤差の分布", fontsize=16)
    ax.set_xlabel("予測誤差（秒）※ 予測値 − 実測値")
    ax.set_ylabel("確率密度")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        output_dir / "03_error_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_group_mae(
    df: pl.DataFrame,
    group_column: str,
    output_path: Path,
    title: str,
    xlabel: str,
    top_n: int,
    min_group_size: int,
) -> pl.DataFrame:
    grouped = (
        df.group_by(group_column)
        .agg([
            pl.len().alias("sample_count"),
            pl.col("__model_absolute_error")
            .mean()
            .alias("mae_seconds"),
            pl.col("__baseline_absolute_error")
            .mean()
            .alias("baseline_mae_seconds"),
        ])
        .filter(pl.col("sample_count") >= min_group_size)
        .sort("mae_seconds", descending=True)
        .head(top_n)
    )

    if grouped.is_empty():
        print(
            f"[SKIP] {title}: "
            "条件を満たすグループがありません。"
        )
        return grouped

    labels = [
        str(value)
        for value in grouped[group_column].to_list()
    ]
    values = grouped["mae_seconds"].to_numpy()
    counts = grouped["sample_count"].to_list()

    fig_height = max(5, len(labels) * 0.35)
    fig, ax = plt.subplots(figsize=(11, fig_height))

    y = np.arange(len(labels))
    bars = ax.barh(y, values)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=15)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.3)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f"  n={count:,}",
            va="center",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return grouped


def save_daily_mae(
    df: pl.DataFrame,
    output_dir: Path,
) -> None:
    grouped = (
        df.group_by("__date")
        .agg([
            pl.len().alias("sample_count"),
            pl.col("__model_absolute_error")
            .mean()
            .alias("mae_seconds"),
            pl.col("__baseline_absolute_error")
            .mean()
            .alias("baseline_mae_seconds"),
        ])
        .sort("__date")
    )

    dates = grouped["__date"].to_list()

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(
        dates,
        grouped["mae_seconds"].to_list(),
        marker="o",
        label="LightGBM",
    )
    ax.plot(
        dates,
        grouped["baseline_mae_seconds"].to_list(),
        marker="o",
        label="過去の中央値",
    )

    ax.set_title("日別の平均絶対誤差（MAE）", fontsize=16)
    ax.set_xlabel("評価日")
    ax.set_ylabel("平均絶対誤差（秒）")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        output_dir / "07_daily_mae.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    args = parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_japanese_font()

    print("=== データ読み込み ===")
    raw_df = load_data(args.input)
    raw_count = raw_df.height

    print("\n=== データ前処理 ===")
    df = prepare_data(raw_df)
    excluded_count = raw_count - df.height
    print(f"除外行数: {excluded_count:,}")

    print("\n=== モデル性能比較 ===")
    metrics = save_model_comparison(
        df,
        args.output_dir,
    )

    print("\n=== 全体評価 ===")
    for model_name, values in metrics.items():
        print(f"\n{model_name}")
        print(f"  MAE: {values['MAE']:.2f} 秒")
        print(f"  RMSE: {values['RMSE']:.2f} 秒")
        print(f"  平均誤差: {values['平均誤差']:.2f} 秒")
        print(
            f"  5分以内: {values['5分以内の割合']:.2%}"
        )
        print(
            f"  10分以内: {values['10分以内の割合']:.2%}"
        )

    print("\n=== グラフ作成 ===")

    save_actual_vs_predicted(
        df,
        args.output_dir,
        args.scatter_sample_size,
        args.seed,
    )
    print("[OK] 02_actual_vs_predicted.png")

    save_error_distribution(
        df,
        args.output_dir,
    )
    print("[OK] 03_error_distribution.png")

    event_result = save_group_mae(
        df,
        "event_type",
        args.output_dir / "04_mae_by_event_type.png",
        "イベント種別ごとの平均絶対誤差",
        "平均絶対誤差（秒）",
        args.top_n,
        args.min_group_size,
    )
    if not event_result.is_empty():
        print("[OK] 04_mae_by_event_type.png")

    hour_result = save_group_mae(
        df,
        "__hour",
        args.output_dir / "05_mae_by_hour.png",
        "時間帯別の平均絶対誤差",
        "平均絶対誤差（秒）",
        24,
        args.min_group_size,
    )
    if not hour_result.is_empty():
        print("[OK] 05_mae_by_hour.png")

    route_result = save_group_mae(
        df,
        "static_route_id",
        args.output_dir / "06_mae_by_static_route.png",
        "路線別の平均絶対誤差",
        "平均絶対誤差（秒）",
        args.top_n,
        args.min_group_size,
    )
    if not route_result.is_empty():
        print("[OK] 06_mae_by_static_route.png")

    save_daily_mae(
        df,
        args.output_dir,
    )
    print("[OK] 07_daily_mae.png")

    print("\n=== 出力完了 ===")
    print(f"出力先: {args.output_dir.resolve()}")
    print("作成したファイル:")
    for path in sorted(args.output_dir.glob("*.png")):
        print(f"  {path.name}")
    print("  visualization_metrics.csv")


if __name__ == "__main__":
    main()
