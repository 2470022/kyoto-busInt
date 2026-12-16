from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import onnxruntime as ort
import polars as pl
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "data/analytics/ml/future_delay_model_lightgbm"
MODEL_PATH = MODEL_DIR / "future_delay_model.onnx"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
GTFS_DIR = ROOT / "data/processed/static_gtfs/current"
DATASET_PATH = ROOT / "data/analytics/ml/vehicle_stop_delay_dataset/stop_delay_dataset.parquet"
JST = ZoneInfo("Asia/Tokyo")

FEATURE_COLUMNS = [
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

CATEGORICAL_FEATURES = {
    "route_id",
    "static_route_id",
    "stop_id",
    "event_type",
}


class FuturePredictionRequest(BaseModel):
    route_id: str = Field(..., description="学習データ側のリアルタイム路線ID")
    static_route_id: str = Field(..., description="Static GTFSのroute_id")
    stop_id: str = Field(..., description="Static GTFSのstop_id")
    scheduled_datetime: datetime = Field(..., description="予定イベント日時。ISO 8601形式でタイムゾーン必須")
    event_type: str = Field(..., description="arrival または departure")
    stop_sequence_int: int | None = Field(default=None, ge=0, description="同一路線・停留所が複数回現れる場合の停留所順序")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"GTFS file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_gtfs() -> dict[str, Any]:
    routes_rows = read_csv_rows(GTFS_DIR / "routes.txt")
    trips_rows = read_csv_rows(GTFS_DIR / "trips.txt")
    stop_times_rows = read_csv_rows(GTFS_DIR / "stop_times.txt")
    stops_rows = read_csv_rows(GTFS_DIR / "stops.txt")

    routes = {}
    for row in routes_rows:
        route_id = row.get("route_id", "")
        if route_id:
            routes[route_id] = {
                "route_id": route_id,
                "route_short_name": row.get("route_short_name", ""),
                "route_long_name": row.get("route_long_name", ""),
                "route_desc": row.get("route_desc", ""),
            }

    stops = {}
    for row in stops_rows:
        stop_id = row.get("stop_id", "")
        if stop_id:
            stops[stop_id] = {
                "stop_id": stop_id,
                "stop_name": row.get("stop_name", ""),
                "stop_lat": row.get("stop_lat", ""),
                "stop_lon": row.get("stop_lon", ""),
            }

    trip_to_route = {}
    for row in trips_rows:
        trip_id = row.get("trip_id", "")
        route_id = row.get("route_id", "")
        if trip_id and route_id:
            trip_to_route[trip_id] = route_id

    sequence_counts: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
    for row in stop_times_rows:
        route_id = trip_to_route.get(row.get("trip_id", ""))
        stop_id = row.get("stop_id", "")
        sequence = row.get("stop_sequence", "")
        if not route_id or not stop_id or not sequence:
            continue
        try:
            sequence_counts[(route_id, stop_id)][int(sequence)] += 1
        except ValueError:
            continue

    route_stops: dict[str, set[str]] = defaultdict(set)
    for route_id, stop_id in sequence_counts:
        route_stops[route_id].add(stop_id)

    return {
        "routes": routes,
        "stops": stops,
        "sequence_counts": dict(sequence_counts),
        "route_stops": dict(route_stops),
    }


def load_route_mappings() -> dict[str, list[str]]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATASET_PATH}")

    pairs = (
        pl.scan_parquet(DATASET_PATH)
        .select(["route_id", "static_route_id"])
        .drop_nulls()
        .unique()
        .collect()
    )

    mappings: dict[str, set[str]] = defaultdict(set)
    for row in pairs.iter_rows(named=True):
        mappings[str(row["static_route_id"])].add(str(row["route_id"]))

    return {
        static_route_id: sorted(route_ids)
        for static_route_id, route_ids in mappings.items()
    }


def build_onnx_input(features: dict[str, Any]) -> dict[str, np.ndarray]:
    feed = {}
    for column in FEATURE_COLUMNS:
        value = features[column]
        if column in CATEGORICAL_FEATURES:
            feed[column] = np.asarray([[str(value)]], dtype=object)
        else:
            feed[column] = np.asarray([[int(value)]], dtype=np.int64)
    return feed


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Model metadata not found: {METADATA_PATH}")

    print("[startup] Loading ONNX Runtime model...")
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    app.state.session = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    app.state.onnx_input_names = {item.name for item in app.state.session.get_inputs()}
    app.state.onnx_output_names = [item.name for item in app.state.session.get_outputs()]

    missing_inputs = set(FEATURE_COLUMNS) - app.state.onnx_input_names
    if missing_inputs:
        raise RuntimeError(f"ONNX model is missing input features: {sorted(missing_inputs)}")

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        app.state.metadata = json.load(file)

    print("[startup] Loading Static GTFS...")
    app.state.gtfs = load_gtfs()

    print("[startup] Loading route ID mappings...")
    app.state.route_mappings = load_route_mappings()

    print("[startup] API initialization completed.")
    yield
    print("[shutdown] API stopped.")


app = FastAPI(
    title="Kyoto Bus Delay Prediction API",
    description="京都市バスの未来日時における停留所遅延予測API（ONNX Runtime）",
    version="1.2.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "name": "Kyoto Bus Delay Prediction API",
        "version": "1.2.0",
        "model": "LightGBM ONNX",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    model_loaded = hasattr(app.state, "session")
    gtfs_loaded = hasattr(app.state, "gtfs")
    mappings_loaded = hasattr(app.state, "route_mappings")
    return {
        "status": "ok" if model_loaded and gtfs_loaded and mappings_loaded else "initializing",
        "model_loaded": model_loaded,
        "model_format": "onnx",
        "runtime": "onnxruntime",
        "gtfs_loaded": gtfs_loaded,
        "route_mappings_loaded": mappings_loaded,
    }


@app.get("/metadata")
def metadata():
    if not hasattr(app.state, "metadata"):
        raise HTTPException(status_code=503, detail="Model metadata is not loaded.")

    return {
        "model_type": app.state.metadata.get("model_type"),
        "model_format": "onnx",
        "runtime": "onnxruntime",
        "target": app.state.metadata.get("target"),
        "train_rows": app.state.metadata.get("train_rows"),
        "test_rows": app.state.metadata.get("test_rows"),
        "train_start_date": app.state.metadata.get("train_start_date"),
        "train_end_date": app.state.metadata.get("train_end_date"),
        "test_start_date": app.state.metadata.get("test_start_date"),
        "test_end_date": app.state.metadata.get("test_end_date"),
        "metrics": app.state.metadata.get("metrics", {}),
        "limitations": app.state.metadata.get("limitations", []),
    }


@app.get("/routes")
def get_routes():
    if not hasattr(app.state, "gtfs"):
        raise HTTPException(status_code=503, detail="GTFS is not loaded.")

    gtfs = app.state.gtfs
    mappings = app.state.route_mappings
    result = []

    for static_route_id, route in gtfs["routes"].items():
        result.append({
            **route,
            "model_route_ids": mappings.get(static_route_id, []),
            "has_training_mapping": static_route_id in mappings,
        })

    return {"count": len(result), "routes": result}


@app.get("/stops")
def get_stops(static_route_id: str = Query(..., description="Static GTFS route_id")):
    if not hasattr(app.state, "gtfs"):
        raise HTTPException(status_code=503, detail="GTFS is not loaded.")

    gtfs = app.state.gtfs
    if static_route_id not in gtfs["routes"]:
        raise HTTPException(status_code=404, detail=f"Unknown static_route_id: {static_route_id}")

    stop_ids = gtfs["route_stops"].get(static_route_id, set())
    result = []

    for stop_id in sorted(stop_ids):
        stop = gtfs["stops"].get(stop_id, {"stop_id": stop_id, "stop_name": ""})
        counts = gtfs["sequence_counts"].get((static_route_id, stop_id), Counter())
        sequences = [
            {"stop_sequence_int": sequence, "trip_count": count}
            for sequence, count in sorted(counts.items())
        ]
        result.append({
            **stop,
            "sequences": sequences,
            "default_stop_sequence_int": counts.most_common(1)[0][0] if counts else None,
        })

    return {
        "static_route_id": static_route_id,
        "count": len(result),
        "stops": result,
    }


@app.post("/predict/future")
def predict_future(request: FuturePredictionRequest):
    if not hasattr(app.state, "session"):
        raise HTTPException(status_code=503, detail="ONNX prediction model is not loaded.")

    if request.event_type not in {"arrival", "departure"}:
        raise HTTPException(
            status_code=422,
            detail="event_type must be either 'arrival' or 'departure'.",
        )

    scheduled_datetime = request.scheduled_datetime
    if scheduled_datetime.tzinfo is None or scheduled_datetime.utcoffset() is None:
        raise HTTPException(
            status_code=422,
            detail="scheduled_datetime must include a timezone offset, for example +09:00.",
        )

    scheduled_datetime = scheduled_datetime.astimezone(JST)

    gtfs = app.state.gtfs
    static_route_id = request.static_route_id
    stop_id = request.stop_id

    if static_route_id not in gtfs["routes"]:
        raise HTTPException(status_code=404, detail=f"Unknown static_route_id: {static_route_id}")

    if stop_id not in gtfs["stops"]:
        raise HTTPException(status_code=404, detail=f"Unknown stop_id: {stop_id}")

    sequence_counts = gtfs["sequence_counts"].get((static_route_id, stop_id))
    if not sequence_counts:
        raise HTTPException(
            status_code=404,
            detail=f"Stop {stop_id} is not served by static route {static_route_id}.",
        )

    available_sequences = sorted(sequence_counts.keys())
    if request.stop_sequence_int is not None:
        stop_sequence = request.stop_sequence_int
        if stop_sequence not in sequence_counts:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "stop_sequence_int is not valid for this route and stop.",
                    "available_sequences": available_sequences,
                },
            )
        sequence_source = "request"
    else:
        stop_sequence = sequence_counts.most_common(1)[0][0]
        sequence_source = "most_frequent_gtfs_sequence"

    known_route_ids = app.state.route_mappings.get(static_route_id, [])
    route_pair_seen = request.route_id in known_route_ids

    features = {
        "route_id": str(request.route_id),
        "static_route_id": str(static_route_id),
        "stop_id": str(stop_id),
        "event_type": request.event_type,
        "stop_sequence_int": int(stop_sequence),
        "weekday": int(scheduled_datetime.weekday()),
        "hour": int(scheduled_datetime.hour),
        "minute": int(scheduled_datetime.minute),
        "month": int(scheduled_datetime.month),
        "is_weekend": int(scheduled_datetime.weekday() >= 5),
    }

    try:
        input_feed = build_onnx_input(features)
        predicted_values = app.state.session.run(None, input_feed)
        predicted_delay = float(np.asarray(predicted_values[0]).reshape(-1)[0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ONNX prediction failed: {exc}") from exc

    if not np.isfinite(predicted_delay):
        raise HTTPException(status_code=500, detail="ONNX model returned a non-finite prediction.")

    predicted_delay_rounded = round(predicted_delay)
    predicted_event_datetime = scheduled_datetime + timedelta(seconds=predicted_delay_rounded)

    route_info = gtfs["routes"].get(static_route_id, {})
    stop_info = gtfs["stops"].get(stop_id, {})
    metrics = app.state.metadata.get("metrics", {}).get("lightgbm", {})

    return {
        "prediction_type": "future",
        "route": {
            "route_id": request.route_id,
            "static_route_id": static_route_id,
            "route_short_name": route_info.get("route_short_name"),
            "route_long_name": route_info.get("route_long_name"),
            "route_pair_seen_in_training": route_pair_seen,
            "known_route_ids_for_static_route": known_route_ids,
        },
        "stop": {
            "stop_id": stop_id,
            "stop_name": stop_info.get("stop_name"),
            "stop_sequence_int": stop_sequence,
            "sequence_source": sequence_source,
            "available_sequences": available_sequences,
        },
        "event": {
            "event_type": request.event_type,
            "scheduled_datetime": scheduled_datetime.isoformat(),
            "predicted_delay_seconds": predicted_delay_rounded,
            "predicted_delay_minutes": round(predicted_delay / 60, 2),
            "predicted_event_datetime": predicted_event_datetime.isoformat(),
        },
        "model": {
            "model_type": "LightGBMRegressor",
            "model_format": "onnx",
            "runtime": "onnxruntime",
            "train_period": {
                "start": app.state.metadata.get("train_start_date"),
                "end": app.state.metadata.get("train_end_date"),
            },
            "evaluation": metrics,
            "limitations": app.state.metadata.get("limitations", []),
        },
        "input_features": features,
    }


def main() -> None:
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
