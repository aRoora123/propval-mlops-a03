
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException
from app.schemas import HouseFeatures, BatchPredictionRequest

BASE_DIR = Path(__file__).resolve().parents[1]
INFERENCE_MODE = os.getenv("INFERENCE_MODE", "local")
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "artifacts/champion/model.joblib"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", BASE_DIR / "artifacts/champion/metrics.json"))
PREDICTION_LOG_PATH = Path(os.getenv("PREDICTION_LOG_PATH", BASE_DIR / "artifacts/prediction_log.jsonl"))
BATCH_STATS_PATH = Path(os.getenv("BATCH_STATS_PATH", BASE_DIR / "artifacts/batch_stats.json"))

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

state = {"model": None, "metrics": None}
audit_lock = Lock()


def load_champion():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Champion model or metrics file is missing.")

    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if not metrics.get("model_version"):
        raise ValueError("Champion model version is missing.")

    return model, metrics


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"], state["metrics"] = load_champion()
    yield
    state["model"] = None


app = FastAPI(
    title="PropVal Analytics API",
    version="1.0.0",
    lifespan=lifespan
)


def append_audit(record):
    PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with audit_lock:
        with PREDICTION_LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + chr(10))


def get_prediction_stats():
    total = 0
    latencies = []

    if PREDICTION_LOG_PATH.exists():
        with PREDICTION_LOG_PATH.open(encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                    total += record.get("prediction_count", 0)
                    if "latency_ms" in record:
                        latencies.append(record["latency_ms"])
                except (json.JSONDecodeError, TypeError):
                    continue

    return {
        "total_predictions": total,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0.0
    }


def predict_records(records):
    frame = pd.DataFrame([record.model_dump() for record in records], columns=FEATURES)
    return state["model"].predict(frame).tolist()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "model_version": state["metrics"]["model_version"]
    }


@app.post("/predict")
def predict(record: HouseFeatures, background_tasks: BackgroundTasks):
    start = time.perf_counter()
    try:
        prediction = float(predict_records([record])[0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc

    latency = (time.perf_counter() - start) * 1000
    version = state["metrics"]["model_version"]

    background_tasks.add_task(append_audit, {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": version,
        "latency_ms": round(latency, 3),
        "prediction_count": 1,
        "predicted_value": prediction
    })

    return {
        "predicted_median_value": prediction,
        "model_version": version,
        "latency_ms": round(latency, 3),
        "inference_source": "local"
    }


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest, background_tasks: BackgroundTasks):
    start = time.perf_counter()
    try:
        predictions = [float(value) for value in predict_records(request.records)]
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Batch prediction failed.") from exc

    latency = (time.perf_counter() - start) * 1000
    version = state["metrics"]["model_version"]

    background_tasks.add_task(append_audit, {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": version,
        "latency_ms": round(latency, 3),
        "prediction_count": len(predictions),
        "batch_size": len(predictions)
    })

    return {
        "predictions": predictions,
        "count": len(predictions),
        "mean_prediction": sum(predictions) / len(predictions),
        "min_prediction": min(predictions),
        "max_prediction": max(predictions),
        "model_version": version,
        "latency_ms": round(latency, 3)
    }


@app.get("/model/info")
def model_info():
    metrics = state["metrics"]
    return {
        "model_version": metrics.get("model_version"),
        "model_family": metrics.get("model_family"),
        "features": FEATURES,
        "rmse": metrics.get("rmse"),
        "mae": metrics.get("mae"),
        "r2": metrics.get("r2"),
        "promotion_timestamp": metrics.get("promotion_timestamp")
    }


@app.get("/stats")
def serving_stats():
    result = get_prediction_stats()
    batch_stats = {}

    if BATCH_STATS_PATH.exists():
        batch_stats = json.loads(BATCH_STATS_PATH.read_text(encoding="utf-8"))

    return {
        **result,
        "model_version": state["metrics"]["model_version"],
        "latest_batch_stats": batch_stats
    }


@app.post("/model/reload")
def reload_model():
    previous_version = state["metrics"]["model_version"]

    try:
        new_model, new_metrics = load_champion()
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Champion reload failed.") from exc

    state["model"] = new_model
    state["metrics"] = new_metrics

    return {
        "status": "reloaded",
        "previous_version": previous_version,
        "new_version": new_metrics["model_version"]
    }
