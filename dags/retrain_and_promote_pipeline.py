
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from airflow.sdk import dag, task, TriggerRule

from include.ml.preprocess import validate_dataframe
from include.ml.train import train_model
from include.ml.evaluate import evaluate_model


PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

CHAMPION_DIR = ARTIFACTS_DIR / "champion"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"
CANDIDATE_DIR = ARTIFACTS_DIR / "candidates"

EVAL_FILE = DATA_DIR / "eval_holdout.csv"


@dag(
    dag_id="retrain_and_promote_pipeline",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={
        "retries": 2,
    },
    tags=["propval", "retraining", "model-promotion"],
)
def retrain_and_promote_pipeline():

    @task
    def validate_and_merge() -> str:
        import pandas as pd

        baseline_path = DATA_DIR / "baseline_train.csv"
        new_batch_path = DATA_DIR / "new_batch.csv"

        if not baseline_path.exists() or not new_batch_path.exists():
            raise FileNotFoundError("Training CSV files are missing.")

        baseline = pd.read_csv(baseline_path)
        new_batch = pd.read_csv(new_batch_path)

        validate_dataframe(baseline)
        validate_dataframe(new_batch)

        combined = pd.concat(
            [baseline, new_batch],
            ignore_index=True,
        )

        validate_dataframe(combined)

        output_path = DATA_DIR / "combined_training.csv"
        combined.to_csv(output_path, index=False)

        print(f"Baseline rows: {len(baseline)}")
        print(f"New batch rows: {len(new_batch)}")
        print(f"Combined rows: {len(combined)}")
        print(f"Saved validated data: {output_path}")

        return str(output_path)

    @task
    def train_candidate(data_path: str, model_name: str) -> dict:
        output_path = (
            CANDIDATE_DIR / model_name / "model.joblib"
        )

        train_model(
            data_path=data_path,
            output_path=output_path,
            model_name=model_name,
            random_state=42,
        )

        return {
            "model_name": model_name,
            "model_path": str(output_path),
        }

    @task
    def evaluate_candidate(candidate: dict) -> dict:
        metrics = evaluate_model(
            model_path=candidate["model_path"],
            eval_path=EVAL_FILE,
            model_version="candidate",
            model_family=candidate["model_name"],
            random_state=42,
        )

        result = {
            **candidate,
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
        }

        print(f"Candidate evaluation: {result}")
        return result

    @task.branch
    def choose_promotion(candidates: list[dict]) -> str:
        metrics_path = CHAMPION_DIR / "metrics.json"

        if not metrics_path.exists():
            raise FileNotFoundError("Champion metrics are missing.")

        champion = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )

        champion_r2 = float(champion["r2"])
        best = max(candidates, key=lambda item: item["r2"])

        improvement = best["r2"] - champion_r2

        print(f"Current champion R2: {champion_r2}")
        print(f"Best candidate: {best['model_name']}")
        print(f"Candidate R2: {best['r2']}")
        print(f"Improvement: {improvement:.4f}")

        if best["r2"] >= 0.78 and improvement >= 0.005:
            print("Promotion criteria satisfied.")
            return "promote_candidate"

        print("Promotion rejected. Current champion will be retained.")
        return "retain_champion"

    @task
    def promote_candidate(candidates: list[dict]) -> str:
        champion_metrics_path = CHAMPION_DIR / "metrics.json"
        champion_model_path = CHAMPION_DIR / "model.joblib"

        champion = json.loads(
            champion_metrics_path.read_text(encoding="utf-8")
        )

        best = max(candidates, key=lambda item: item["r2"])

        old_version = champion["model_version"]
        major, minor, patch = map(int, old_version.split("."))
        new_version = f"{major}.{minor + 1}.0"

        archive_path = ARCHIVE_DIR / f"v{old_version}"
        archive_path.mkdir(parents=True, exist_ok=True)

        shutil.copy2(
            champion_model_path,
            archive_path / "model.joblib",
        )
        shutil.copy2(
            champion_metrics_path,
            archive_path / "metrics.json",
        )

        shutil.copy2(
            best["model_path"],
            champion_model_path,
        )

        new_metrics = {
            **best,
            "model_version": new_version,
            "model_family": best["model_name"],
            "promotion_timestamp": datetime.now().astimezone().isoformat(),
        }

        new_metrics.pop("model_name", None)
        new_metrics.pop("model_path", None)

        champion_metrics_path.write_text(
            json.dumps(new_metrics, indent=2),
            encoding="utf-8",
        )

        print(f"Archived previous champion: {old_version}")
        print(f"Promoted {best['model_name']} as {new_version}")

        return new_version

    @task
    def retain_champion() -> str:
        print("No candidate qualified. Existing champion remains unchanged.")
        return "Existing champion retained."

    @task(
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS
    )
    def log_pipeline_summary():
        print("Retraining pipeline completed.")
        print("Check candidate evaluation and promotion task logs.")

    combined_data = validate_and_merge()

    random_forest = train_candidate(
        combined_data,
        "random_forest",
    )

    hist_gradient_boosting = train_candidate(
        combined_data,
        "hist_gb",
    )

    evaluated_forest = evaluate_candidate(random_forest)
    evaluated_hist = evaluate_candidate(hist_gradient_boosting)

    candidates = [
        evaluated_forest,
        evaluated_hist,
    ]

    decision = choose_promotion(candidates)

    promoted = promote_candidate(candidates)
    retained = retain_champion()

    decision >> [promoted, retained]

    summary = log_pipeline_summary()

    [promoted, retained] >> summary


retrain_and_promote_pipeline()
