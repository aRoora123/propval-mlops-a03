
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from airflow.sdk import dag, task

from include.ml.preprocess import validate_dataframe


PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

CHAMPION_DIR = ARTIFACTS_DIR / "champion"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
STAGING_DIR = ARTIFACTS_DIR / "staging"

INCOMING_FILE = DATA_DIR / "incoming_scoring.csv"
MODEL_FILE = CHAMPION_DIR / "model.joblib"
METRICS_FILE = CHAMPION_DIR / "metrics.json"


@dag(
    dag_id="batch_scoring_pipeline",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2},
    tags=["propval", "batch-scoring", "monitoring"],
)
def batch_scoring_pipeline():

    @task
    def preflight_check() -> dict:
        if not MODEL_FILE.exists():
            raise FileNotFoundError(f"Champion model missing: {MODEL_FILE}")

        if not METRICS_FILE.exists():
            raise FileNotFoundError(f"Champion metrics missing: {METRICS_FILE}")

        if not INCOMING_FILE.exists():
            raise FileNotFoundError(f"Incoming scoring file missing: {INCOMING_FILE}")

        metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))

        if not metrics.get("model_version"):
            raise ValueError("Champion model version is missing.")

        incoming = pd.read_csv(INCOMING_FILE)
        validate_dataframe(incoming, require_target=False)

        print(f"Champion version: {metrics['model_version']}")
        print(f"Incoming records: {len(incoming)}")
        print("Preflight validation passed.")

        return {
            "model_version": metrics["model_version"],
            "record_count": len(incoming),
        }

    @task
    def score_batch(preflight: dict) -> str:
        incoming = pd.read_csv(INCOMING_FILE)
        validate_dataframe(incoming, require_target=False)

        model = joblib.load(MODEL_FILE)
        predictions = model.predict(incoming)

        scored = incoming.copy()
        scored["predicted_median_value"] = predictions

        STAGING_DIR.mkdir(parents=True, exist_ok=True)
        staging_file = STAGING_DIR / "scored_batch.csv"
        scored.to_csv(staging_file, index=False)

        print(f"Scored records: {len(scored)}")
        print(f"Model version: {preflight['model_version']}")
        print(f"Saved intermediate predictions: {staging_file}")

        return str(staging_file)

    @task
    def save_batch_predictions(scored_file: str) -> str:
        scored = pd.read_csv(scored_file)

        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        output_file = PREDICTIONS_DIR / f"batch_{timestamp}.csv"

        scored.to_csv(output_file, index=False)

        print(f"Saved {len(scored)} predictions to {output_file}")

        return str(output_file)

    @task
    def compute_monitoring_stats(scored_file: str) -> str:
        scored = pd.read_csv(scored_file)

        if scored.empty:
            raise ValueError("No predictions available for monitoring.")

        metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        values = scored["predicted_median_value"]

        stats = {
            "record_count": int(len(values)),
            "mean_prediction": round(float(values.mean()), 4),
            "min_prediction": round(float(values.min()), 4),
            "max_prediction": round(float(values.max()), 4),
            "extreme_prediction_count": int(
                ((values < 0.5) | (values > 5.0)).sum()
            ),
            "model_version": metrics["model_version"],
            "generated_at": datetime.now().astimezone().isoformat(),
        }

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        stats_file = ARTIFACTS_DIR / "batch_stats.json"

        stats_file.write_text(
            json.dumps(stats, indent=2),
            encoding="utf-8",
        )

        print("Batch monitoring statistics:")
        print(json.dumps(stats, indent=2))

        return str(stats_file)

    checked = preflight_check()
    scored = score_batch(checked)

    # Parallel fan-out after inference
    save_batch_predictions(scored)
    compute_monitoring_stats(scored)


batch_scoring_pipeline()
