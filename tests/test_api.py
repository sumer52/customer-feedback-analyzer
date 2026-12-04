from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_loaded_models(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "priority_context" in body["models"]
    assert 0.0 < body["review_threshold"] < 1.0


def test_predict_returns_a_prediction(client):
    response = client.post("/predict", json={"text": "My order arrived damaged."})
    assert response.status_code == 200
    prediction = response.json()["prediction"]
    assert prediction["priority"] in {"Low", "Medium", "High"}
    assert 0.0 <= prediction["priority_confidence"] <= 1.0


def test_validation_errors_do_not_echo_the_input(client):
    secret = "customer@example.com wrote something private"
    response = client.post("/predict", json={"text": secret, "order_value": -5})
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
    assert secret not in response.text


def test_blank_text_is_rejected(client):
    assert client.post("/predict", json={"text": "   "}).status_code == 422


def test_oversized_batch_is_rejected(client):
    records = [{"text": f"feedback {i}"} for i in range(201)]
    assert client.post("/predict/batch", json={"records": records}).status_code == 422


def test_batch_predicts_every_record(client):
    response = client.post(
        "/predict/batch",
        json={"records": [{"text": "Late delivery"}, {"text": "Great product"}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_model_card_exposes_reported_metrics(client):
    body = client.get("/model-card").json()
    assert body["version"] == "2.0.0"
    assert body["metrics"] is not None


def test_api_key_is_enforced_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    assert client.post("/predict", json={"text": "hello"}).status_code == 401
    authorised = client.post(
        "/predict", json={"text": "hello"}, headers={"X-API-Key": "test-secret"}
    )
    assert authorised.status_code == 200
    assert client.get("/health").status_code == 200
