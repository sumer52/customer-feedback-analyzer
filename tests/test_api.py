from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _create_ticket(client, text: str = "My order arrived damaged.") -> dict:
    response = client.post("/api/v1/tickets", json={"text": text})
    assert response.status_code == 201, response.text
    return response.json()


def test_health_and_ready(client):
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert "priority_context" in body["models"]
    assert 0.0 < body["review_threshold"] < 1.0
    assert client.get("/ready").status_code == 200


def test_models_lists_artifacts_and_policy(client):
    body = client.get("/api/v1/models").json()
    assert body["default"] == "priority_context"
    assert any(item["id"] == "sentiment" for item in body["models"])
    assert body["review_policy"]["probability_threshold"] > 0


def test_predict_returns_probabilities_and_review(client):
    response = client.post("/api/v1/predict", json={"text": "My order arrived damaged."})
    assert response.status_code == 200
    prediction = response.json()["prediction"]
    assert prediction["priority"] in {"Low", "Medium", "High"}
    assert set(prediction["priority_probabilities"]) == {"Low", "Medium", "High"}
    assert abs(sum(prediction["priority_probabilities"].values()) - 1.0) < 1e-3
    assert isinstance(prediction["needs_review"], bool)
    assert isinstance(prediction["review_reasons"], str)
    assert prediction["suggested_team"]


def test_legacy_predict_alias_still_works(client):
    response = client.post("/predict", json={"text": "Late delivery again"})
    assert response.status_code == 200
    assert "prediction" in response.json()


def test_validation_errors_do_not_echo_the_input(client):
    secret = "customer@example.com wrote something private"
    response = client.post("/api/v1/predict", json={"text": secret, "order_value": -5})
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
    assert secret not in response.text


def test_blank_text_is_rejected(client):
    assert client.post("/api/v1/predict", json={"text": "   "}).status_code == 422


def test_oversized_batch_is_rejected(client):
    records = [{"text": f"feedback {i}"} for i in range(201)]
    assert client.post("/api/v1/predict/batch", json={"records": records}).status_code == 422


def test_batch_predicts_every_record(client):
    response = client.post(
        "/api/v1/predict/batch",
        json={"records": [{"text": "Late delivery"}, {"text": "Great product"}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_ticket_lifecycle_and_invalid_transition(client):
    ticket = _create_ticket(client, "The parcel never arrived.")
    assert ticket["status"] == "new"

    illegal = client.patch(f"/api/v1/tickets/{ticket['id']}", json={"status": "resolved"})
    assert illegal.status_code == 409
    assert illegal.json()["error"] == "invalid_transition"

    moved = client.patch(f"/api/v1/tickets/{ticket['id']}", json={"status": "open"})
    assert moved.status_code == 200
    assert moved.json()["status"] == "open"

    progressed = client.patch(f"/api/v1/tickets/{ticket['id']}", json={"status": "in_progress"})
    assert progressed.status_code == 200


def test_ticket_list_paginates_and_filters(client):
    for index in range(3):
        _create_ticket(client, f"pagination sample {index}")

    page = client.get("/api/v1/tickets", params={"limit": 2, "offset": 0}).json()
    assert page["limit"] == 2
    assert len(page["items"]) <= 2

    second = client.get("/api/v1/tickets", params={"limit": 2, "offset": 2}).json()
    assert second["offset"] == 2
    assert page["total"] >= 3

    filtered = client.get("/api/v1/tickets", params={"status": "new"}).json()
    assert all(item["status"] == "new" for item in filtered["items"])


def test_review_is_stored_separately(client):
    ticket = _create_ticket(client, "Billing charged me twice.")
    original_priority = ticket["priority"]

    response = client.post(
        f"/api/v1/tickets/{ticket['id']}/review",
        json={
            "accepted": False,
            "reviewer": "qa",
            "corrected_priority": "High",
            "note": "confirmed double charge",
        },
    )
    assert response.status_code == 200
    assert response.json()["accepted"] is False

    detail = client.get(f"/api/v1/tickets/{ticket['id']}").json()
    assert detail["ticket"]["priority"] == original_priority
    assert detail["ticket"]["corrected_priority"] == "High"
    assert len(detail["reviews"]) == 1
    assert detail["reviews"][0]["note"] == "confirmed double charge"
    assert any(event["action"] == "reviewed" for event in detail["events"])


def test_missing_ticket_returns_404(client):
    assert client.get("/api/v1/tickets/999999").status_code == 404
    assert client.post("/api/v1/tickets/999999/review", json={"accepted": True}).status_code == 404


def test_api_key_is_enforced_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    assert client.post("/api/v1/predict", json={"text": "hello"}).status_code == 401
    assert client.get("/api/v1/tickets").status_code == 401
    authorised = client.post(
        "/api/v1/predict", json={"text": "hello"}, headers={"X-API-Key": "test-secret"}
    )
    assert authorised.status_code == 200
    assert client.get("/health").status_code == 200
