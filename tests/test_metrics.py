from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    classification_metrics,
    coverage_table,
    expected_calibration_error,
    threshold_for_coverage,
)


def test_accuracy_and_macro_f1_are_hand_checked():
    metrics = classification_metrics(
        ["A", "A", "B", "B"], ["A", "B", "B", "B"], labels=["A", "B"]
    )
    assert metrics["accuracy"] == pytest.approx(0.75)
    # A: p=1, r=0.5, f=2/3 ; B: p=2/3, r=1, f=0.8
    assert metrics["f1_macro"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert metrics["per_class"]["A"]["recall"] == pytest.approx(0.5)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]


def test_ece_is_zero_for_perfectly_calibrated_predictions():
    proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(["A", "B"], proba, ["A", "B"]) == pytest.approx(0.0)


def test_ece_measures_the_gap_between_confidence_and_accuracy():
    # 90% confident and 100% correct over- or under-confidence is 0.1 either way
    proba = np.array([[0.9, 0.1], [0.1, 0.9]])
    assert expected_calibration_error(["A", "B"], proba, ["A", "B"]) == pytest.approx(0.1)


def test_ece_matches_single_bin_hand_calculation():
    proba = np.array([[0.9, 0.1], [0.9, 0.1]])
    # one confident prediction is wrong: |0.5 accuracy - 0.9 confidence| = 0.4
    assert expected_calibration_error(["A", "B"], proba, ["A", "B"]) == pytest.approx(0.4)


def test_threshold_for_coverage_flags_requested_share():
    confidences = np.linspace(0.05, 0.95, 100)
    threshold = threshold_for_coverage(confidences, 0.20)
    assert (confidences < threshold).mean() == pytest.approx(0.20, abs=0.02)


def test_coverage_table_reports_counts_and_accuracy():
    rows = coverage_table([0.9, 0.9, 0.3], [True, True, False], thresholds=(0.5,))
    assert rows[0]["flagged_count"] == 1
    assert rows[0]["flagged_share"] == pytest.approx(1 / 3)
    assert rows[0]["accuracy_kept"] == pytest.approx(1.0)
    assert rows[0]["accuracy_flagged"] == pytest.approx(0.0)
