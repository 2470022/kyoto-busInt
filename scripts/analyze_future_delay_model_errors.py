from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT
    / "data/analytics/ml/future_delay_model_lightgbm/test_predictions.parquet"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "data/analytics/ml/future_delay_model_lightgbm/error_analysis"
)

ACTUAL_COLUMN = "delay_seconds"
PREDICTION_COLUMNS = {
    "lightgbm": "model_prediction_seconds",
    "baseline": "baseline_prediction_seconds",
}

GROUP_CANDIDATES = [
    "event_type",
    "static_route_id",
    "route_id",
    "stop_id",
    "stop_sequence_int",
    "hour",
    "weekday",
    "is_weekend",
    "month",
    "file_date",
]


def calculate_metrics(
    df: pl.DataFrame,
    error_column: str,
    abs_error_column: str,
) -> dict[str, Any]:
    if df.height == 0:
        return {
            "sample_count": 0,
            "mae_seconds": None,
            "rmse_seconds": None,
            "mean_error_seconds": None,
            "median_absolute_error_seconds": None,
            "p90_absolute_error_seconds": None,
            "within_1_minute_rate": None,
            "within_3_minutes_rate": None,
            "within_5_minutes_rate": None,
            "within_10_minutes_rate": None,
        }

    row = df.select(
        pl.len().alias("sample_count"),
        pl.col(abs_error_column).mean().alias("mae_seconds"),
        (
            pl.col(error_column).pow(2).mean().sqrt()
        ).alias("rmse_seconds"),
        pl.col(error_column).mean().alias("mean_error_seconds"),
        pl.col(abs_error_column)
        .median()
        .alias("median_absolute_error_seconds"),
        pl.col(abs_error_column)
        .quantile(0.9)
        .alias("p90_absolute_error_seconds"),
        (pl.col(abs_error_column) <= 60)
        .mean()
        .alias("within_1_minute_rate"),
        (pl.col(abs_error_column) <= 180)
        .mean()
        .alias("within_3_minutes_rate"),
        (pl.col(abs_error_column) <= 300)
        .mean()
        .alias("within_5_minutes_rate"),
        (pl.col(abs_error_column) <= 600)
        .mean()
        .alias("within_10_minutes_rate"),
    ).to_dicts()[0]

    return {
        key: (
            None
            if isinstance(value, float) and not math.isfinite(value)
            else value
        )
        for key, value in row.items()
    }


def make_group_report(
    df: pl.DataFrame,
    group_column: str,
    error_column: str,
    abs_error_column: str,
    min_samples: int,
) -> pl.DataFrame:
    return (
        df.group_by(group_column)
        .agg(
            pl.len().alias("sample_count"),
            pl.col(abs_error_column).mean().alias("mae_seconds"),
            (
                pl.col(error_column).pow(2).mean().sqrt()
            ).alias("rmse_seconds"),
            pl.col(error_column).mean().alias("mean_error_seconds"),
            pl.col(abs_error_column)
            .median()
            .alias("median_absolute_error_seconds"),
            pl.col(abs_error_column)
            .quantile(0.9)
            .alias("p90_absolute_error_seconds"),
            (pl.col(abs_error_column) <= 300)
            .mean()
            .alias("within_5_minutes_rate"),
            (pl.col(abs_error_column) <= 600)
            .mean()
            .alias("within_10_minutes_rate"),
        )
        .filter(pl.col("sample_count") >= min_samples)
        .sort(["mae_seconds", "sample_count"], descending=[True, True])
    )


def clean_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): clean_json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [clean_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def add_time_features(df: pl.DataFrame) -> pl.DataFrame:
    if "scheduled_event_datetime" not in df.columns:
        print(
            "[WARN] scheduled_event_datetime is missing. "
            "Time-based group reports will be skipped."
        )
        return df

    dtype = df.schema["scheduled_event_datetime"]

    if dtype == pl.String:
        df = df.with_columns(
            pl.col("scheduled_event_datetime")
            .str.to_datetime(strict=False)
            .alias("__scheduled_datetime")
        )
    else:
        df = df.with_columns(
            pl.col("scheduled_event_datetime")
            .cast(pl.Datetime, strict=False)
            .alias("__scheduled_datetime")
        )

    return df.with_columns(
        pl.col("__scheduled_datetime").dt.hour().alias("hour"),
        pl.col("__scheduled_datetime").dt.weekday().alias("weekday"),
        pl.col("__scheduled_datetime").dt.month().alias("month"),
        (
            pl.col("__scheduled_datetime").dt.weekday().is_in([6, 7])
        ).cast(pl.Int8).alias("is_weekend"),
    )


def analyze_model(
    df: pl.DataFrame,
    model_name: str,
    prediction_column: str,
    output_dir: Path,
    min_samples: int,
) -> dict[str, Any]:
    error_column = f"__{model_name}_error"
    abs_error_column = f"__{model_name}_abs_error"

    model_df = (
        df.with_columns(
            (
                pl.col(prediction_column).cast(pl.Float64)
                - pl.col(ACTUAL_COLUMN).cast(pl.Float64)
            ).alias(error_column)
        )
        .with_columns(
            pl.col(error_column).abs().alias(abs_error_column)
        )
        .filter(
            pl.col(error_column).is_not_null()
            & pl.col(error_column).is_finite()
        )
    )

    print(f"\n{'=' * 60}")
    print(f"=== {model_name.upper()} metrics ===")
    print(f"{'=' * 60}")

    overall = calculate_metrics(
        model_df,
        error_column,
        abs_error_column,
    )

    for key, value in overall.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    model_dir = output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    pl.DataFrame([overall]).write_csv(
        model_dir / "overall_metrics.csv"
    )

    group_reports: dict[str, Any] = {}

    available_groups = [
        column
        for column in GROUP_CANDIDATES
        if column in model_df.columns
    ]

    print("\n=== Group-level metrics ===")

    for group_column in available_groups:
        report = make_group_report(
            df=model_df,
            group_column=group_column,
            error_column=error_column,
            abs_error_column=abs_error_column,
            min_samples=min_samples,
        )

        if report.height == 0:
            print(
                f"[SKIP] {group_column}: "
                "no groups meet minimum sample count"
            )
            continue

        output_path = model_dir / f"by_{group_column}.csv"
        report.write_csv(output_path)

        group_reports[group_column] = {
            "group_count": report.height,
            "output_file": output_path.name,
            "worst_groups": report.head(10).to_dicts(),
        }

        print(f"\n--- {group_column} ---")
        print(f"Groups: {report.height:,}")
        print(report.head(10))

    print("\n=== Largest prediction errors ===")

    metadata_columns = [
        column
        for column in GROUP_CANDIDATES
        if column in model_df.columns
    ]

    detail_columns = list(
        dict.fromkeys(
            metadata_columns
            + [
                ACTUAL_COLUMN,
                prediction_column,
                error_column,
                abs_error_column,
            ]
        )
    )

    worst_errors = (
        model_df.select(detail_columns)
        .sort(abs_error_column, descending=True)
        .head(args_top_n)
    )

    worst_errors.write_csv(
        model_dir / "largest_prediction_errors.csv"
    )
    worst_errors.write_parquet(
        model_dir / "largest_prediction_errors.parquet"
    )

    print(worst_errors.head(20))

    print("\n=== Error distribution ===")

    distribution = model_df.select(
        pl.len().alias("sample_count"),
        (pl.col(error_column) < -600)
        .sum()
        .alias("underprediction_over_10m"),
        (pl.col(error_column) > 600)
        .sum()
        .alias("overprediction_over_10m"),
        (pl.col(abs_error_column) <= 60).sum().alias("within_1m"),
        (pl.col(abs_error_column) <= 180).sum().alias("within_3m"),
        (pl.col(abs_error_column) <= 300).sum().alias("within_5m"),
        (pl.col(abs_error_column) <= 600).sum().alias("within_10m"),
        pl.col(error_column).min().alias("minimum_error_seconds"),
        pl.col(error_column).max().alias("maximum_error_seconds"),
    )

    distribution.write_csv(
        model_dir / "error_distribution.csv"
    )
    print(distribution)

    return {
        "prediction_column": prediction_column,
        "valid_sample_count": model_df.height,
        "overall": overall,
        "group_reports": group_reports,
        "error_distribution": distribution.to_dicts()[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze LightGBM and baseline future delay "
            "test prediction errors."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to test_predictions.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for analysis outputs",
    )
    parser.add_argument(
        "--min-group-samples",
        type=int,
        default=30,
        help="Minimum samples required for group-level metrics",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=200,
        help="Number of largest-error rows to export",
    )
    args = parser.parse_args()

    global args_top_n
    args_top_n = args.top_n

    if not args.input.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {args.input}"
        )

    if args.min_group_samples < 1:
        raise ValueError("--min-group-samples must be at least 1.")
    if args.top_n < 1:
        raise ValueError("--top-n must be at least 1.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Loading test predictions ===")
    df = pl.read_parquet(args.input)

    print(f"Input: {args.input}")
    print(f"Rows: {df.height:,}")
    print(f"Columns: {df.columns}")

    required_columns = [
        ACTUAL_COLUMN,
        *PREDICTION_COLUMNS.values(),
    ]
    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns are missing: {missing}\n"
            f"Available columns: {df.columns}"
        )

    df = (
        df.with_columns(
            [
                pl.col(column).cast(pl.Float64, strict=False)
                for column in required_columns
            ]
        )
        .filter(
            pl.all_horizontal(
                [
                    pl.col(column).is_not_null()
                    & pl.col(column).is_finite()
                    for column in required_columns
                ]
            )
        )
    )

    if df.height == 0:
        raise ValueError(
            "No valid rows remain after filtering null/non-finite values."
        )

    print(f"Valid rows: {df.height:,}")
    print(f"Actual column: {ACTUAL_COLUMN}")
    print(f"LightGBM column: {PREDICTION_COLUMNS['lightgbm']}")
    print(f"Baseline column: {PREDICTION_COLUMNS['baseline']}")

    df = add_time_features(df)

    results: dict[str, Any] = {}

    for model_name, prediction_column in PREDICTION_COLUMNS.items():
        results[model_name] = analyze_model(
            df=df,
            model_name=model_name,
            prediction_column=prediction_column,
            output_dir=args.output_dir,
            min_samples=args.min_group_samples,
        )

    comparison = pl.DataFrame(
        [
            {
                "model": model_name,
                **result["overall"],
            }
            for model_name, result in results.items()
        ]
    )

    comparison.write_csv(
        args.output_dir / "model_comparison.csv"
    )

    print("\n=== Model comparison ===")
    print(comparison)

    summary = {
        "created_at": datetime.now().astimezone().isoformat(),
        "input_file": str(args.input),
        "valid_sample_count": df.height,
        "actual_column": ACTUAL_COLUMN,
        "minimum_group_samples": args.min_group_samples,
        "models": results,
    }

    summary_path = args.output_dir / "analysis_summary.json"
    summary_path.write_text(
        json.dumps(
            clean_json_value(summary),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Completed ===")
    print(f"Output directory: {args.output_dir}")
    print(f"Summary: {summary_path}")
    print(f"Comparison: {args.output_dir / 'model_comparison.csv'}")

    for path in sorted(args.output_dir.rglob("*")):
        if path.is_file():
            print(
                f"  {path.relative_to(args.output_dir)} "
                f"({path.stat().st_size:,} bytes)"
            )


if __name__ == "__main__":
    main()
