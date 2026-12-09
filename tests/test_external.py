"""External dataset helpers: label rules, PII handling, missing files, report shape."""
from __future__ import annotations

import pandas as pd

from src.data import external_report, external_sources


def test_priority_map_sends_critical_to_high():
    assert external_sources.PRIORITY_MAP["Critical"] == "High"
    assert set(external_sources.PRIORITY_MAP.values()) == {"Low", "Medium", "High"}


def test_only_defensible_complaint_types_are_mapped():
    assert set(external_sources.COMPLAINT_MAP.values()) <= {
        "Billing",
        "Technical Issue",
        "Returns & Refunds",
    }
    assert "Product inquiry" not in external_sources.COMPLAINT_MAP
    assert "Cancellation request" not in external_sources.COMPLAINT_MAP


def test_rating_heuristic_boundaries():
    cases = {1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"}
    for rating, expected in cases.items():
        assert external_sources.rating_to_sentiment(rating) == expected
    assert pd.isna(external_sources.rating_to_sentiment(float("nan")))


def test_missing_or_unlabelled_dataset_returns_none():
    assert external_sources.load("twitter") is None
    assert external_sources.load("does-not-exist") is None


def test_ticket_loader_drops_direct_identifiers():
    assert "Customer Email" in external_sources.PII_COLUMNS["tickets"]
    assert "Customer Name" in external_sources.PII_COLUMNS["tickets"]


def test_conflicting_labels_are_counted_not_resolved():
    frame = pd.DataFrame(
        {
            "text": ["same words", "same words", "other words"],
            "priority": ["High", "Low", "Medium"],
        }
    )
    conflicts = external_report._label_conflicts(frame, "priority")
    assert conflicts["texts_with_more_than_one_label"] == 1
    assert conflicts["unique_labelled_texts"] == 2


def test_markdown_renders_a_dataset_that_was_not_downloaded():
    report = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "datasets": [
            {
                "key": "twitter",
                "title": "Customer Support on Twitter",
                "url": "https://example.invalid",
                "license": "CC BY-NC-SA 4.0",
                "tasks": [],
                "status": "not_downloaded",
                "rows": None,
                "label_source": "none",
                "note": "too large",
            }
        ],
    }
    markdown = external_report.render_markdown(report)
    assert "not_downloaded" in markdown
    assert "| — |" in markdown
