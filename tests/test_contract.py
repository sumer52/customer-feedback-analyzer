"""Inference contract: PREDICTED / REVIEW_REQUIRED / MODEL_UNAVAILABLE / INVALID_INPUT."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import inference
from src.inference import core


def test_status_matches_the_review_decision():
    result = inference.analyze_text("The package arrived damaged and the delivery was late.")
    assert result["status"] in {inference.PREDICTED, inference.REVIEW_REQUIRED}
    expected = inference.REVIEW_REQUIRED if result["needs_review"] else inference.PREDICTED
    assert result["status"] == expected


def test_blank_and_punctuation_only_text_is_invalid_input():
    for text in ("", "   ", "?!...", "\n\n"):
        with pytest.raises(ValueError):
            inference.analyze_text(text)


def test_emoji_and_multilingual_text_are_still_analyzed():
    for text in (
        "This is terrible, the box was crushed \U0001F621",
        "Das Produkt ist kaputt und die Lieferung war sp\u00e4t.",
    ):
        result = inference.analyze_text(text)
        assert result["sentiment"] in {"Positive", "Neutral", "Negative"}
        assert result["status"] in {inference.PREDICTED, inference.REVIEW_REQUIRED}


def test_very_long_text_is_accepted_and_truncated():
    result = inference.analyze_text("late delivery " * 1000)
    assert result["sentiment"] in {"Positive", "Neutral", "Negative"}
    assert result["status"] in {inference.PREDICTED, inference.REVIEW_REQUIRED}


def test_batch_rows_carry_the_same_status_contract():
    result = inference.analyze_frame(inference.frame_from_lines("Broken item\nLate delivery"))
    assert list(result["status"]) == [
        inference.REVIEW_REQUIRED if flag else inference.PREDICTED
        for flag in result["needs_review"]
    ]


def test_missing_artifacts_raise_model_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "MODELS", tmp_path)
    monkeypatch.setattr(core, "_CACHE", None)
    with pytest.raises(inference.ModelUnavailable) as error:
        inference.analyze_text("My order never arrived.")
    assert error.value.status == inference.MODEL_UNAVAILABLE


def test_api_reports_model_unavailable_as_503(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "MODELS", tmp_path)
    monkeypatch.setattr(core, "_CACHE", None)
    # No context manager: startup itself loads the artifacts, so the request is the unit under test.
    response = TestClient(app).post("/api/v1/predict", json={"text": "My order never arrived."})
    assert response.status_code == 503
    assert response.json()["error"] == "model_unavailable"


def test_api_rejects_punctuation_only_text():
    with TestClient(app) as client:
        response = client.post("/api/v1/predict", json={"text": "???"})
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
