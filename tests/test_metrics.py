from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    classification_metrics,
    coverage_table,
    expected_calibration_error,
    per_class_bootstrap_ci,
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


def _ci_fixture():
    y_true = ["High"] * 30 + ["Low"] * 30 + ["Medium"] * 30
    y_pred = ["High"] * 24 + ["Low"] * 6 + ["Low"] * 26 + ["High"] * 4 + ["Medium"] * 22 + ["Low"] * 8
    groups = [index // 10 for index in range(len(y_true))]
    return y_true, y_pred, ["High", "Low", "Medium"], groups


def test_bootstrap_ci_is_deterministic_and_ordered():
    y_true, y_pred, labels, groups = _ci_fixture()
    first = per_class_bootstrap_ci(y_true, y_pred, labels, groups=groups, n_boot=200, seed=7)
    second = per_class_bootstrap_ci(y_true, y_pred, labels, groups=groups, n_boot=200, seed=7)
    assert first == second
    assert first["groups"] == 9
    assert first["rows"] == 90
    for label in labels:
        low, high = first["per_class"][label]["f1"]
        assert 0.0 <= low <= high <= 1.0
    low, high = first["macro_f1"]
    assert 0.0 <= low <= high <= 1.0


def test_bootstrap_ci_is_wide_when_groups_are_few():
    y_true, y_pred, labels, groups = _ci_fixture()
    by_group = per_class_bootstrap_ci(y_true, y_pred, labels, groups=groups, n_boot=300, seed=7)
    by_row = per_class_bootstrap_ci(
        y_true, y_pred, labels, groups=list(range(len(y_true))), n_boot=300, seed=7
    )
    group_width = by_group["macro_f1"][1] - by_group["macro_f1"][0]
    row_width = by_row["macro_f1"][1] - by_row["macro_f1"][0]
    assert group_width > row_width


def test_bootstrap_ci_rejects_mismatched_groups():
    with pytest.raises(ValueError):
        per_class_bootstrap_ci(["A", "B"], ["A", "B"], ["A", "B"], groups=[0])


def test_coverage_table_reports_counts_and_accuracy():
    rows = coverage_table([0.9, 0.9, 0.3], [True, True, False], thresholds=(0.5,))
    assert rows[0]["flagged_count"] == 1
    assert rows[0]["flagged_share"] == pytest.approx(1 / 3)
    assert rows[0]["accuracy_kept"] == pytest.approx(1.0)
    assert rows[0]["accuracy_flagged"] == pytest.approx(0.0)
