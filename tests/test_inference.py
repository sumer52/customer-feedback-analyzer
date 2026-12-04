from __future__ import annotations

import pandas as pd
import pytest

from src.inference import (
    analyze_frame,
    analyze_text,
    frame_from_csv,
    frame_from_lines,
    priority_explanation,
    suggest_routing,
)

EXPECTED_KEYS = {
    "feedback_text",
    "sentiment",
    "sentiment_confidence",
    "complaint_type",
    "complaint_type_confidence",
    "priority",
    "priority_confidence",
    "priority_text_only",
    "priority_ann",
    "needs_review",
    "suggested_team",
    "suggested_sla_hours",
}


def test_analyze_text_returns_contract_keys_and_probabilities():
    result = analyze_text("The package arrived damaged and the delivery was late.")
    assert EXPECTED_KEYS.issubset(result)
    assert 0.0 <= result["priority_confidence"] <= 1.0
    assert 0.0 <= result["sentiment_confidence"] <= 1.0
    assert isinstance(result["needs_review"], bool)


def test_inference_is_deterministic():
    first = analyze_text("Refund was processed quickly, thank you.")
    second = analyze_text("Refund was processed quickly, thank you.")
    assert first["priority"] == second["priority"]
    assert first["sentiment"] == second["sentiment"]
    assert first["sentiment_confidence"] == pytest.approx(second["sentiment_confidence"])


def test_analyze_frame_preserves_row_order_and_count():
    frame = frame_from_lines("Broken item\nLate delivery\nGreat service")
    result = analyze_frame(frame)
    assert len(result) == 3
    assert result["feedback_text"].tolist() == ["Broken item", "Late delivery", "Great service"]


def test_frame_from_csv_rejects_missing_text_column():
    with pytest.raises(ValueError, match="feedback text column"):
        frame_from_csv(pd.DataFrame({"review": ["a", "b"]}))


def test_frame_from_csv_maps_aliases_and_drops_blank_rows():
    raw = pd.DataFrame({"Feedback": ["  good  ", "", "bad"], "Channel": ["Email", "Phone", "Web"]})
    prepared = frame_from_csv(raw)
    assert prepared["feedback_text"].tolist() == ["good", "bad"]
    assert prepared["channel"].tolist() == ["Email", "Web"]


def test_routing_and_sla_are_deterministic():
    routing = suggest_routing("Billing", "High")
    assert routing["team"] == "Billing Operations"
    assert routing["sla_hours"] == 4
    assert routing["basis"] == "rule"


def test_ann_can_be_disabled_for_small_instances(monkeypatch):
    """FEEDBACK_ENABLE_ANN=0 must drop the Keras model without breaking predictions."""
    import src.inference.core as core

    monkeypatch.setattr(core, "ANN_ENABLED", False)
    monkeypatch.setattr(core, "_CACHE", None)

    artifacts = core.load_artifacts()
    assert "priority_ann" not in artifacts.models
    assert all(row["id"] != "priority_ann" for row in core.model_registry())

    prediction = core.analyze_text("The box arrived crushed and nobody replied.")
    assert prediction["sentiment"] in {"Negative", "Neutral", "Positive"}
    assert prediction["priority"] in {"Low", "Medium", "High"}
    assert "priority_ann" not in prediction


def test_priority_explanation_reports_predicted_label():
    explanation = priority_explanation("I was charged twice and support never replied.")
    assert explanation["predicted_label"] in {"Low", "Medium", "High"}
    assert isinstance(explanation["contributions"], list)
