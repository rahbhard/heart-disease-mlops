"""Integration tests for the FastAPI service.

We use FastAPI's ``TestClient`` to drive the app in-process - no server needed.
The pipeline is injected via ``app.state`` so we don't rely on the trained pickle.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from api.app import app


@pytest.fixture(scope="module")
def client(trained_pipeline: Pipeline) -> TestClient:
    app.state.pipeline = trained_pipeline
    app.state.model_loaded = True
    return TestClient(app)


def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_metrics_endpoint(client: TestClient):
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    assert "http_requests_total" in text or "http_request_duration_seconds" in text


def test_predict_happy_path(client: TestClient, sample_record: dict):
    response = client.post("/predict", json=sample_record)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {0, 1}
    assert body["label"] in {"disease", "no_disease"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert "request_id" in body
    assert "model_version" in body


def test_predict_request_id_is_propagated(client: TestClient, sample_record: dict):
    response = client.post(
        "/predict", json=sample_record, headers={"x-request-id": "test-abc-123"}
    )
    assert response.status_code == 200
    assert response.json()["request_id"] == "test-abc-123"
    assert response.headers["x-request-id"] == "test-abc-123"


def test_predict_rejects_missing_field(client: TestClient, sample_record: dict):
    bad = deepcopy(sample_record)
    del bad["age"]
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_rejects_out_of_range(client: TestClient, sample_record: dict):
    bad = deepcopy(sample_record)
    bad["age"] = -5
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_rejects_extra_field(client: TestClient, sample_record: dict):
    bad = deepcopy(sample_record)
    bad["unknown_field"] = "boom"
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_batch(client: TestClient, sample_record: dict):
    payload = [sample_record, deepcopy(sample_record), deepcopy(sample_record)]
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 3
    for item in body:
        assert item["prediction"] in {0, 1}


def test_predict_batch_too_large(client: TestClient, sample_record: dict):
    payload = [sample_record] * 101
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 413
