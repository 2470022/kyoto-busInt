from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/analytics/ml/vehicle_stop_delay_dataset/stop_delay_dataset.parquet"
DEFAULT_OUTPUT = ROOT / "data/analytics/ml/future_delay_model"

CATEGORICAL_FEATURES = [
    "route_id",
    "static_route_id",
    "stop_id",
    "event_type",
]

NUMERIC_FEATURES = [
    "stop_sequence_int",
    "weekday",
    "hour",
    "minute",
    "month",
    "is_weekend",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
BASELINE_GROUPS = [
    ["route_id", "stop_id", "event_type", "weekday", "hour"],
    ["route_id", "event_type", "weekday", "hour"],
    ["event_type", "weekday", "hour"],
    ["event_type"],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the future bus delay prediction model.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    return parser.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")

    df = pd.read_parquet(path)
    required = [
        "file_date",
        "route_id",
        "static_route_id",
        "stop_id",
        "stop_sequence_int",
        "event_type",
        "scheduled_event_datetime",
        "delay_seconds",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Required columns are missing: {missing}")

    df["file_date"] = pd.to_datetime(df["file_date"], errors="coerce")
    df["scheduled_event_datetime"] = pd.to_datetime(
        df["scheduled_event_datetime"], errors="coerce"
    )

    df["delay_seconds"] = pd.to_numeric(df["delay_seconds"], errors="coerce")
    df = df.dropna(
        subset=[
            "file_date",
            "scheduled_event_datetime",
            "delay_seconds",
            "route_id",
            "stop_id",
            "event_type",
        ]
    ).copy()

    # 未来の計画時点で分かる情報だけを特徴量にする。
    # file_dateは分割用であり、モデルの特徴量には含めない。
    scheduled = df["scheduled_event_datetime"]
    df["weekday"] = scheduled.dt.dayofweek
    df["hour"] = scheduled.dt.hour
    df["minute"] = scheduled.dt.minute
    df["month"] = scheduled.dt.month
    df["is_weekend"] = (scheduled.dt.dayofweek >= 5).astype(int)

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].fillna("unknown").astype(str)

    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["stop_sequence_int"] = df["stop_sequence_int"].fillna(-1)
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].fillna(-1)

    return df.sort_values("file_date").reset_index(drop=True)


def split_by_date(df: pd.DataFrame, test_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = sorted(df["file_date"].dt.date.unique())
    if len(dates) < 5:
        raise ValueError(f"Not enough distinct dates for time-based validation: {len(dates)}")

    test_days = max(1, int(np.ceil(len(dates) * test_ratio)))
    test_days = min(test_days, len(dates) - 1)
    split_date = pd.Timestamp(dates[-test_days])

    train = df[df["file_date"] < split_date].copy()
    test = df[df["file_date"] >= split_date].copy()

    if train.empty or test.empty:
        raise ValueError("Time-based split produced an empty train or test dataset.")

    return train, test


def build_model(random_state: int, n_estimators: int) -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )

    regressor = RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=5,
        max_features=0.8,
        n_jobs=-1,
        random_state=random_state,
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regressor", regressor),
        ]
    )


def predict_hierarchical_median(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> np.ndarray:
    """学習期間だけから計算した階層的な中央値ベースライン。"""
    predictions = np.full(len(test), np.nan, dtype=float)
    remaining = np.ones(len(test), dtype=bool)

    for keys in BASELINE_GROUPS:
        medians = train.groupby(keys, dropna=False)["delay_seconds"].median()
        test_keys = pd.MultiIndex.from_frame(test[keys])
        mapped = medians.reindex(test_keys).to_numpy(dtype=float)
        matched = remaining & ~np.isnan(mapped)
        predictions[matched] = mapped[matched]
        remaining[matched] = False

    fallback = float(train["delay_seconds"].median())
    predictions[np.isnan(predictions)] = fallback
    return predictions


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    errors = y_pred - y_true
    absolute_errors = np.abs(errors)
    return {
        "mae_seconds": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse_seconds": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "within_5_minutes": round(float(np.mean(absolute_errors <= 300)), 4),
        "within_10_minutes": round(float(np.mean(absolute_errors <= 600)), 4),
        "mean_error_seconds": round(float(np.mean(errors)), 2),
    }


def main() -> None:
    args = parse_args()
    if not 0 < args.test_ratio < 1:
        raise ValueError("--test-ratio must be between 0 and 1.")

    print("=== Loading dataset ===")
    df = load_dataset(args.input)
    print(f"Rows: {len(df):,}")
    print(f"Date range: {df['file_date'].min().date()} to {df['file_date'].max().date()}")
    print(f"Distinct dates: {df['file_date'].dt.date.nunique():,}")

    train, test = split_by_date(df, args.test_ratio)
    print("\n=== Time-based split ===")
    print(f"Train rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Train period: {train['file_date'].min().date()} to {train['file_date'].max().date()}")
    print(f"Test period: {test['file_date'].min().date()} to {test['file_date'].max().date()}")

    X_train = train[FEATURE_COLUMNS]
    y_train = train["delay_seconds"].to_numpy(dtype=float)
    X_test = test[FEATURE_COLUMNS]
    y_test = test["delay_seconds"].to_numpy(dtype=float)

    print("\n=== Training RandomForest ===")
    model = build_model(args.random_state, args.n_estimators)
    model.fit(X_train, y_train)
    model_predictions = model.predict(X_test)

    baseline_predictions = predict_hierarchical_median(train, test)

    metrics = {
        "random_forest": calculate_metrics(y_test, model_predictions),
        "historical_median_baseline": calculate_metrics(y_test, baseline_predictions),
    }

    print("\n=== Evaluation ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    test_results = test[
        [
            "file_date",
            "route_id",
            "static_route_id",
            "stop_id",
            "stop_sequence_int",
            "event_type",
            "scheduled_event_datetime",
            "delay_seconds",
        ]
    ].copy()
    test_results["baseline_prediction_seconds"] = baseline_predictions
    test_results["model_prediction_seconds"] = model_predictions
    test_results["model_error_seconds"] = model_predictions - y_test
    test_results["baseline_error_seconds"] = baseline_predictions - y_test

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "future_delay_model.joblib"
    metrics_path = args.output_dir / "evaluation_metrics.json"
    predictions_path = args.output_dir / "test_predictions.parquet"
    metadata_path = args.output_dir / "model_metadata.json"

    joblib.dump(model, model_path)
    test_results.to_parquet(predictions_path, index=False)

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    metadata = {
        "model_type": "RandomForestRegressor",
        "target": "delay_seconds",
        "input_dataset": str(args.input),
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_start_date": str(train["file_date"].min().date()),
        "train_end_date": str(train["file_date"].max().date()),
        "test_start_date": str(test["file_date"].min().date()),
        "test_end_date": str(test["file_date"].max().date()),
        "n_estimators": args.n_estimators,
        "random_state": args.random_state,
        "metrics": metrics,
        "limitations": [
            "Historical data covers a limited date range.",
            "No actual future weather or real-time vehicle positions are used.",
            "Predictions for unseen routes or stops rely on learned fallback patterns in the model.",
        ],
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print("\n=== Output ===")
    print(f"Model: {model_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Test predictions: {predictions_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
