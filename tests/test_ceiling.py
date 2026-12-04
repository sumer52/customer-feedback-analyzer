from __future__ import annotations

import pytest

from src.evaluation.ceiling import (
    dummy_baselines,
    majority_label_per_text,
    oracle_ceiling,
    within_text_entropy,
)


def test_majority_label_breaks_ties_alphabetically():
    majority = majority_label_per_text(["a", "b"], ["Low", "High"])
    assert majority == {"a": "Low", "b": "High"}


def test_oracle_ceiling_is_hand_checked():
    texts = ["t1", "t1", "t1", "t2", "t2"]
    labels = ["Low", "Low", "High", "Medium", "Medium"]
    ceiling = oracle_ceiling(texts, labels)
    # oracle: t1 -> Low (2/3 right), t2 -> Medium (2/2 right) => 4/5 correct
    assert ceiling["accuracy"] == pytest.approx(0.8)
    # High: 0 ; Low: p=1, r=2/3 -> 0.8 ; Medium: 1 -> macro (0 + 0.8 + 1)/3
    assert ceiling["f1_macro"] == pytest.approx(0.6)


def test_oracle_respects_row_mask():
    texts = ["t1", "t1", "t2"]
    labels = ["Low", "Low", "High"]
    ceiling = oracle_ceiling(texts, labels, mask=[False, False, True])
    assert ceiling["support"] == 1
    assert ceiling["accuracy"] == pytest.approx(1.0)


def test_dummy_baselines_use_training_distribution_only():
    dummies = dummy_baselines(["A", "A", "B"], ["A", "B"])
    assert dummies["most_frequent"]["accuracy"] == pytest.approx(0.5)
    assert dummies["train_distribution"] == {"A": 2, "B": 1}


def test_within_text_entropy_detects_multi_label_texts():
    stats = within_text_entropy(["t1", "t1", "t2"], ["Low", "High", "Medium"])
    assert stats["unique_texts"] == 2
    assert stats["multi_label_texts"] == 1
    # t1 has two labels (ln 2) and t2 is unambiguous (0), so the mean is ln(2)/2.
    assert stats["mean_entropy_nats"] == pytest.approx(0.3466, abs=1e-4)
