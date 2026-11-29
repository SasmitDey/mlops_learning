import json
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from prometheus_fastapi_instrumentator import Instrumentator

from src.api.schemas import BikeFeatures, Prediction

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "bike_rentals_model")
ALIAS = os.getenv("MODEL_ALIAS", "production")
LOG_FILE = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))

state = {"model": None, "version": None}


def load_model() -> None:
    """Loads the model that currently has the 'production' alias."""
    mlflow.set_tracking_uri(TRACKING_URI)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS).version
    state["model"] = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    state["version"] = str(version)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_model()
        print(f"Loaded {MODEL_NAME} version {state['version']}")
    except (MlflowException, OSError) as e:
        print(f"Could not load model at startup: {e}")
    yield


app = FastAPI(
    title="Bike Rentals Prediction API",
    description="Predicts hourly bike rentals using the production model in MLflow",
    lifespan=lifespan,
)

# Adds the /metrics endpoint with request counts and timings.
Instrumentator().instrument(app).expose(app)


@app.get("/health")
def health():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model loading unsuccesfull")
    return {"status": "healthy", "model_version": state["version"]}


@app.post("/predict", response_model=Prediction)
def predict(features: BikeFeatures):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    row = features.model_dump()
    try:
        df = pd.DataFrame([row]).astype("float64")
        value = float(state["model"].predict(df)[0])
    except (MlflowException, ValueError, TypeError) as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}") from None

    # Keep every request, for the drift check later.
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps({**row, "timestamp": datetime.now(UTC).isoformat()}) + "\n")

    return Prediction(predicted_rentals=round(value, 1), model_version=state["version"])
