import json

import pytest
from fastapi.testclient import TestClient

from src.api import main

VALID_INPUT = {
    "hour": 8,
    "weekday": 1,
    "is_weekend": 0,
    "holiday": 0,
    "temperature": 15.0,
    "humidity": 50.0,
    "wind_speed": 1.5,
    "visibility": 1500,
    "dew_point": 5.0,
    "solar_radiation": 0.3,
    "rainfall": 0.0,
    "snowfall": 0.0,
}


class FakeModel:
    """Stands in for the MLflow model, so the tests need no MLflow server."""

    def predict(self, df):
        return [42.0]


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Not using `with TestClient(...)`, so the startup code that loads from MLflow does not run.
    monkeypatch.setitem(main.state, "model", FakeModel())
    monkeypatch.setitem(main.state, "version", "7")
    monkeypatch.setattr(main, "LOG_FILE", tmp_path / "predictions.jsonl")
    return TestClient(main.app)


def test_health_when_model_is_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_version": "7"}


def test_predict_with_valid_input(client):
    response = client.post("/predict", json=VALID_INPUT)

    assert response.status_code == 200
    assert response.json() == {"predicted_rentals": 42.0, "model_version": "7"}


def test_predict_rejects_hour_out_of_range(client):
    response = client.post("/predict", json={**VALID_INPUT, "hour": 99})

    assert response.status_code == 422


def test_predict_rejects_missing_fields(client):
    response = client.post("/predict", json={"hour": 8})

    assert response.status_code == 422


def test_predict_rejects_negative_rainfall(client):
    response = client.post("/predict", json={**VALID_INPUT, "rainfall": -1})

    assert response.status_code == 422


def test_valid_request_is_logged_for_drift_checks(client, tmp_path):
    client.post("/predict", json=VALID_INPUT)

    lines = (tmp_path / "predictions.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["hour"] == 8


def test_503_when_no_model_is_loaded(client, monkeypatch):
    monkeypatch.setitem(main.state, "model", None)

    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=VALID_INPUT).status_code == 503


def test_metrics_endpoint_exists(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "http_requests_total" in response.text
