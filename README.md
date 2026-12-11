# PropVal Analytics: End-to-End MLOps Pipeline (Assignment 03)

Automated retraining, local serving and AWS deployment of a California house-value regressor.

- **Layer 1:** Apache Airflow (Astro) runs two DAGs: daily retraining with champion-challenger promotion, and six-hourly batch scoring.
- **Layer 2:** FastAPI serves the champion model; a Streamlit card and an automated client test it; the API ships as a Docker image.
- **Layer 3:** AWS. SageMaker training script (`aws/sagemaker_train.py`), the API container on EC2, and a Lambda proxy (`aws/lambda_function.py`) in front of EC2.

Dataset: `sklearn.datasets.fetch_california_housing` (20,640 rows, 8 features). `random_state=42` is used everywhere.

## Repository layout

```
dags/        retrain_and_promote_pipeline.py, batch_scoring_pipeline.py
include/ml/  load_data.py, preprocess.py, train.py, evaluate.py
app/         main.py, schemas.py              (FastAPI service)
frontend/    app.py                           (Streamlit card)
client/      test_client.py                   (automated endpoint checks)
aws/         sagemaker_train.py, lambda_function.py
Dockerfile        Astro runtime image (Airflow)
Dockerfile.api    FastAPI image (python:3.12-slim, non-root)
.env.example      configuration template
```

Data CSVs, model binaries, `.env` and key files are not committed; the commands below recreate them.

## 1. Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## 2. Starter kit and Champion v1.0

```bash
python include/ml/load_data.py --output-dir data --seed 42
python include/ml/train.py --data-path data/baseline_train.csv --model-name ridge --output-path artifacts/champion/model.joblib
python include/ml/evaluate.py --model-path artifacts/champion/model.joblib --eval-path data/eval_holdout.csv \
  --metrics-path artifacts/champion/metrics.json --model-version 1.0.0 --model-family Ridge
```

This writes `baseline_train.csv` (60%), `new_batch.csv` (20%), `eval_holdout.csv` (10%) and `incoming_scoring.csv` (10%) to `data/`, and Champion v1.0 to `artifacts/champion/`.

## 3. Airflow with Astro (Milestone 1)

```bash
astro dev start          # Airflow UI at http://localhost:8080
```

- `retrain_and_promote_pipeline` (`@daily`, retries 2): validate and merge data, train RandomForest and HistGradientBoosting in parallel, evaluate on the hold-out set, branch to promote (R² ≥ 0.78 and ΔR² ≥ 0.005) or keep the champion, then a join task.
- `batch_scoring_pipeline` (`0 */6 * * *`, retries 2): pre-flight checks, batch inference, then parallel save of predictions and `artifacts/batch_stats.json`.

Trigger either DAG from the UI. Stop with `astro dev stop`.

## 4. FastAPI and frontend (Milestone 2)

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000      # Swagger UI at http://127.0.0.1:8000/docs
streamlit run frontend/app.py --server.port 8501     # second terminal
python client/test_client.py --base-url http://127.0.0.1:8000
```

Endpoints: `GET /health`, `POST /predict`, `POST /predict/batch`, `GET /model/info`, `GET /stats`, `POST /model/reload`.

## 5. Docker

```bash
docker build -f Dockerfile.api -t propval-api:1.0 .
docker run -d --name propval-api -p 8000:8000 -e INFERENCE_MODE=local propval-api:1.0
curl -s localhost:8000/health
```

## 6. AWS deployment (Milestone 3, region ap-southeast-2)

**SageMaker:** create an execution role with S3 access, upload `data/baseline_train.csv` to `s3://<bucket>/training/` and `aws/sagemaker_train.py` packaged as `s3://<bucket>/source/sourcedir.tar.gz`, then run a training job and deploy a serverless endpoint (1024–2048 MB, max concurrency 2). This was blocked in this submission by an account quota of 0 for `ml.m5.xlarge` training.

**EC2:** launch a t3.micro Ubuntu 24.04 instance; security group allows TCP 22 from your IP and TCP 8000. Copy the repository with the champion artifacts, then:

```bash
sudo apt update && sudo apt install -y docker.io
docker build -f Dockerfile.api -t propval-api:1.0 .
docker run -d --name propval-api -p 8000:8000 -e INFERENCE_MODE=local propval-api:1.0
python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000     # from your laptop
```

**Lambda:** Python 3.13, standard library only.

```bash
(cd aws && zip ../lambda.zip lambda_function.py)
aws lambda create-function --function-name propval-mlops-proxy --runtime python3.13 \
  --role arn:aws:iam::<account>:role/PropValLambdaExecutionRole --handler lambda_function.lambda_handler \
  --zip-file fileb://lambda.zip --timeout 30 --memory-size 128 --region ap-southeast-2
aws lambda update-function-configuration --function-name propval-mlops-proxy \
  --environment "Variables={EC2_API_URL=http://<EC2_PUBLIC_IP>:8000}" --region ap-southeast-2
aws lambda create-function-url-config --function-name propval-mlops-proxy --auth-type NONE --region ap-southeast-2
```

**Teardown** (after testing):

```bash
aws lambda delete-function-url-config --function-name propval-mlops-proxy --region ap-southeast-2
aws ec2 terminate-instances --instance-ids <instance-id> --region ap-southeast-2
aws sagemaker list-endpoints --region ap-southeast-2
```

## Results

| Model (hold-out) | RMSE | MAE | R² |
| --- | --- | --- | --- |
| Ridge, Champion v1.0 | 0.7222 | 0.5281 | 0.6165 |
| RandomForest | 0.5010 | 0.3324 | 0.8154 |
| HistGradientBoosting, promoted v1.1.0 | 0.4608 | 0.3090 | 0.8439 |
