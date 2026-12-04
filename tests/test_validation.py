from __future__ import annotations

import pandas as pd

from src.data.validation import (
    build_quality_report,
    duplicate_profile,
    label_conflicts,
    normalise_text,
    text_fingerprint,
    validate_dataset,
)


def _frame(rows=None) -> pd.DataFrame:
    rows = rows or [
        {
            "feedback_id": 1,
            "feedback_text": "Broken on arrival",
            "sentiment": "Negative",
            "complaint_type": "Product Quality",
            "priority": "High",
            "channel": "Email",
            "customer_type": "New",
            "order_value": 20.0,
            "days_as_customer": 10,
        },
        {
            "feedback_id": 2,
            "feedback_text": "Great product love it",
            "sentiment": "Positive",
            "complaint_type": "Product Quality",
            "priority": "Low",
            "channel": "Website",
            "customer_type": "Loyal",
            "order_value": 55.5,
            "days_as_customer": 400,
        },
        {
            "feedback_id": 3,
            "feedback_text": "Great product love it!",
            "sentiment": "Positive",
            "complaint_type": "Product Quality",
            "priority": "Medium",
            "channel": "Website",
            "customer_type": "Loyal",
            "order_value": 60.0,
            "days_as_customer": 380,
        },
    ]
    return pd.DataFrame(rows)


def test_clean_frame_passes_all_checks():
    findings = validate_dataset(_frame())
    errors = [item for item in findings if item["severity"] == "error"]
    assert errors == []


def test_missing_column_is_an_error():
    findings = validate_dataset(_frame().drop(columns=["priority"]))
    assert any(item["check"] == "missing_columns" and item["severity"] == "error" for item in findings)


def test_duplicate_ids_and_nulls_are_detected():
    frame = _frame()
    frame.loc[1, "feedback_id"] = 1
    frame.loc[2, "sentiment"] = None
    findings = {item["check"]: item["count"] for item in validate_dataset(frame)}
    assert findings["duplicate_ids"] == 1
    assert findings["null_cells"] == 1


def test_invalid_labels_categories_and_ranges():
    frame = _frame()
    frame.loc[0, "priority"] = "Urgent"
    frame.loc[0, "channel"] = "Carrier pigeon"
    frame.loc[0, "order_value"] = -5
    findings = {item["check"]: item["severity"] for item in validate_dataset(frame)}
    assert findings["invalid_labels_priority"] == "error"
    assert findings["invalid_category_channel"] == "error"
    assert findings["numeric_order_value"] == "error"


def test_normalisation_and_fingerprints_are_stable_and_non_reversible():
    assert normalise_text("  Great   PRODUCT, love it!  ") == "great product love it"
    fingerprint = text_fingerprint("Great product love it")
    assert fingerprint == text_fingerprint("great product love it!")
    assert "great" not in fingerprint
    assert len(fingerprint) == 12


def test_duplicate_profile_separates_exact_and_normalised():
    profile = duplicate_profile(_frame())
    assert profile["rows"] == 3
    assert profile["unique_texts"] == 3
    assert profile["unique_normalised_texts"] == 2


def test_label_conflicts_are_counted_without_raw_text():
    conflicts = label_conflicts(_frame())
    assert conflicts["sentiment"]["conflicting_texts"] == 0
    assert conflicts["priority"]["conflicting_texts"] == 1
    fingerprints = conflicts["priority"]["example_text_fingerprints"]
    assert all(" " not in value for value in fingerprints)


def test_quality_report_contains_no_raw_text(tmp_path):
    data = tmp_path / "data.csv"
    frame = _frame()
    frame.to_csv(data, index=False)
    report = build_quality_report(frame, data)
    serialised = str(report)
    assert "Broken on arrival" not in serialised
    assert report["summary"]["passed"] is True
