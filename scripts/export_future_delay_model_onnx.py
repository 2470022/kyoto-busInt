from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import polars as pl
from lightgbm import LGBMRegressor
from onnxmltools import __version__ as onnxmltools_version
from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
from packaging.version import Version
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import Int64TensorType, StringTensorType
from skl2onnx.common.shape_calculator import calculate_linear_regressor_output_shapes


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data/analytics/ml/future_delay_model_lightgbm"
MODEL_PATH = MODEL_DIR / "future_delay_model.joblib"
DATASET_PATH = ROOT / "data/analytics/ml/vehicle_stop_delay_dataset/stop_delay_dataset.parquet"
OUTPUT_PATH = MODEL_DIR / "future_delay_model.onnx"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

FEATURE_COLUMNS = [
    "route_id", "static_route_id", "stop_id", "event_type",
    "stop_sequence_int", "weekday", "hour", "minute", "month", "is_weekend",
]
CATEGORICAL_FEATURES = ["route_id", "static_route_id", "stop_id", "event_type"]
NUMERIC_FEATURES = [
    "stop_sequence_int", "weekday", "hour", "minute", "month", "is_weekend",
]


def register_lightgbm_converter() -> None:
    def convert_lgbm(scope: Any, operator: Any, container: Any) -> None:
        options = scope.get_options(operator.raw_operator)
        if "split" in options and Version(onnxmltools_version) >= Version("1.9.2"):
            operator.split = options["split"]
        else:
            operator.split = None
        convert_lightgbm(scope, operator, container)

    update_registered_converter(
        LGBMRegressor,
        "LightGbmLGBMRegressor",
        calculate_linear_regressor_output_shapes,
        convert_lgbm,
        options={"split": [None, 100]},
    )


def prepare_sample() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")
    frame = pl.read_parquet(DATASET_PATH).head(2000).to_pandas()
    scheduled = pd.to_datetime(frame["scheduled_event_datetime"], errors="coerce")
    frame["weekday"] = scheduled.dt.day_of_week
    frame["hour"] = scheduled.dt.hour
    frame["minute"] = scheduled.dt.minute
    frame["month"] = scheduled.dt.month
    frame["is_weekend"] = (scheduled.dt.day_of_week >= 5).astype("int64")
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].fillna("__UNKNOWN__").astype(str)
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(-1).astype("int64")
    return frame[FEATURE_COLUMNS].copy()


def build_initial_types() -> list[tuple[str, Any]]:
    initial_types: list[tuple[str, Any]] = []
    for column in FEATURE_COLUMNS:
        tensor_type = StringTensorType([None, 1]) if column in CATEGORICAL_FEATURES else Int64TensorType([None, 1])
        initial_types.append((column, tensor_type))
    return initial_types


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the trained LightGBM pipeline to ONNX and verify predictions.")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--validation-rows", type=int, default=2000)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    print("=== Loading fitted LightGBM pipeline ===")
    import joblib
    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "steps") or not isinstance(model.steps[-1][1], LGBMRegressor):
        raise TypeError("Expected a fitted sklearn Pipeline whose final estimator is LGBMRegressor.")

    register_lightgbm_converter()

    print("=== Converting pipeline to ONNX ===")
    started = time.perf_counter()
    onnx_model = convert_sklearn(
        model,
        name="kyoto_bus_future_delay_pipeline",
        initial_types=build_initial_types(),
        target_opset={"": args.opset, "ai.onnx.ml": 2},
        options={id(model.steps[-1][1]): {"split": 100}},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.checker.check_model(onnx_model)
    args.output.write_bytes(onnx_model.SerializeToString())
    conversion_seconds = time.perf_counter() - started

    print("=== Creating ONNX Runtime session ===")
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    input_names = [item.name for item in session.get_inputs()]
    output_names = [item.name for item in session.get_outputs()]
    print("ONNX inputs:", input_names)
    print("ONNX outputs:", output_names)

    sample = prepare_sample().head(args.validation_rows)
    reference = np.asarray(model.predict(sample), dtype=np.float64).reshape(-1)
    feed: dict[str, np.ndarray] = {}
    for column in FEATURE_COLUMNS:
        if column in CATEGORICAL_FEATURES:
            feed[column] = sample[column].astype(str).to_numpy(dtype=object).reshape(-1, 1)
        else:
            feed[column] = sample[column].astype(np.int64).to_numpy().reshape(-1, 1)

    started = time.perf_counter()
    converted = np.asarray(session.run(None, feed)[0], dtype=np.float64).reshape(-1)
    inference_seconds = time.perf_counter() - started

    differences = np.abs(reference - converted)
    max_abs_error = float(differences.max()) if len(differences) else 0.0
    mean_abs_error = float(differences.mean()) if len(differences) else 0.0
    model_size = args.output.stat().st_size

    print("=== Conversion validation ===")
    print(f"Validation rows: {len(sample):,}")
    print(f"Maximum absolute prediction difference: {max_abs_error:.8f} seconds")
    print(f"Mean absolute prediction difference: {mean_abs_error:.8f} seconds")
    print(f"ONNX inference time: {inference_seconds:.4f} seconds")
    print(f"ONNX model size: {model_size:,} bytes ({model_size / 1024 / 1024:.3f} MB)")

    if not np.allclose(reference, converted, rtol=1e-4, atol=0.05):
        raise RuntimeError(
            "ONNX predictions do not sufficiently match the joblib model. "
            "Do not switch the API to ONNX until this discrepancy is investigated."
        )

    report = {
        "onnx_file": str(args.output),
        "onnx_size_bytes": model_size,
        "onnx_size_mb": round(model_size / 1024 / 1024, 4),
        "conversion_seconds": round(conversion_seconds, 4),
        "validation_rows": len(sample),
        "max_abs_prediction_difference_seconds": max_abs_error,
        "mean_abs_prediction_difference_seconds": mean_abs_error,
        "onnx_inference_seconds": round(inference_seconds, 4),
        "opset": args.opset,
        "onnx_inputs": input_names,
        "onnx_outputs": output_names,
        "validation_passed": True,
        "versions": {
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "onnxmltools": onnxmltools_version,
        },
    }
    report_path = args.output.with_name("onnx_export_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Validation report: {report_path}")
    print("SUCCESS: ONNX export and prediction-equivalence validation passed.")


if __name__ == "__main__":
    main()
