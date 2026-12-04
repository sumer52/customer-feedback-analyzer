"""Classification metrics, calibration and review-threshold helpers.

Everything here is pure NumPy/scikit-learn so it can be unit tested quickly.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def classification_metrics(y_true, y_pred, labels=None) -> dict:
    """Accuracy, macro/micro precision-recall-F1, per-class table, confusion matrix."""
    y_true = [str(v) for v in y_true]
    y_pred = [str(v) for v in y_pred]
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    else:
        labels = [str(label) for label in labels]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="micro", zero_division=0
    )
    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(macro_p),
        "recall_macro": float(macro_r),
        "f1_macro": float(macro_f1),
        "precision_micro": float(micro_p),
        "recall_micro": float(micro_r),
        "f1_micro": float(micro_f1),
        "labels": list(labels),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "support": int(len(y_true)),
    }


def _as_probabilities(proba) -> np.ndarray:
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2:
        raise ValueError("proba must be a 2-D array of class probabilities")
    return proba


def expected_calibration_error(y_true, proba, labels, n_bins: int = 10) -> float:
    """Standard top-label ECE over equal-width confidence bins."""
    proba = _as_probabilities(proba)
    labels = [str(label) for label in labels]
    conf = proba.max(axis=1)
    predicted = [labels[i] for i in proba.argmax(axis=1)]
    correct = np.array([p == str(t) for p, t in zip(predicted, y_true)], dtype=float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bucket = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    total = len(conf)
    ece = 0.0
    for b in range(n_bins):
        mask = bucket == b
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / total) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def brier_score(y_true, proba, labels) -> float:
    """Multiclass Brier score: mean squared error against one-hot targets."""
    proba = _as_probabilities(proba)
    labels = [str(label) for label in labels]
    index = {label: i for i, label in enumerate(labels)}
    onehot = np.zeros_like(proba)
    for row, label in enumerate(y_true):
        onehot[row, index[str(label)]] = 1.0
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def coverage_table(confidences, correct, thresholds=(0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80)) -> list[dict]:
    """For each threshold: share flagged for review and accuracy inside/outside the flag."""
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    rows = []
    for threshold in thresholds:
        flagged = confidences < threshold
        kept = ~flagged
        rows.append(
            {
                "threshold": float(threshold),
                "flagged_count": int(flagged.sum()),
                "flagged_share": float(flagged.mean()) if len(flagged) else 0.0,
                "accuracy_flagged": float(correct[flagged].mean()) if flagged.any() else None,
                "accuracy_kept": float(correct[kept].mean()) if kept.any() else None,
            }
        )
    return rows


def threshold_for_coverage(confidences, target_flagged_share: float = 0.20) -> float:
    """Confidence cut that flags approximately `target_flagged_share` of records."""
    if not 0.0 < target_flagged_share < 1.0:
        raise ValueError("target_flagged_share must be between 0 and 1")
    confidences = np.asarray(confidences, dtype=float)
    if confidences.size == 0:
        raise ValueError("confidences is empty")
    return float(np.quantile(confidences, target_flagged_share))


def per_class_support(labels) -> dict:
    counts = defaultdict(int)
    for label in labels:
        counts[str(label)] += 1
    return dict(sorted(counts.items()))
