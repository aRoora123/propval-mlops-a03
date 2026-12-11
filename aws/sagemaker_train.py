
import os
import json
import joblib
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"


def build_model():
    return Pipeline([
        ("preprocessor", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])),
        ("model", HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_depth=8,
            random_state=42,
        )),
    ])


def train():
    channel = os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")
    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")

    csv_files = [
        os.path.join(channel, f)
        for f in os.listdir(channel)
        if f.endswith(".csv")
    ]

    if not csv_files:
        raise FileNotFoundError(f"No training CSV found in {channel}")

    df = pd.concat([pd.read_csv(path) for path in csv_files], ignore_index=True)

    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    model = build_model()
    model.fit(X, y)

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, "model.joblib"))

    print(f"Training rows: {len(df)}")
    print("Model saved successfully.")


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body, content_type):
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")

    payload = json.loads(request_body)

    if isinstance(payload, dict):
        payload = payload.get("instances", payload.get("data", payload))

    if isinstance(payload, dict):
        payload = [payload]

    if not isinstance(payload, list):
        raise ValueError("Expected a JSON object or list of records.")

    if payload and isinstance(payload[0], dict):
        frame = pd.DataFrame(payload)
    else:
        frame = pd.DataFrame(payload, columns=FEATURE_COLUMNS)

    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    return frame[FEATURE_COLUMNS]


def predict_fn(input_data, model):
    predictions = model.predict(input_data)
    return {"predictions": predictions.tolist()}


def output_fn(prediction, accept):
    if accept != "application/json":
        raise ValueError(f"Unsupported accept type: {accept}")

    return json.dumps(prediction), "application/json"


if __name__ == "__main__":
    train()
