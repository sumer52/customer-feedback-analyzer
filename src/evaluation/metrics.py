"""Classification metrics, calibration and review-threshold helpers.

Everything here is pure NumPy/scikit-learn so it can be unit tested quickly.
"""
from __future__ import annotations

import warnings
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


def per_class_bootstrap_ci(
    y_true,
    y_pred,
    labels,
    groups=None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Percentile bootstrap intervals for per-class precision, recall, F1 and macro F1.

    `groups` names the resampling unit. Rows that share a group move together, which is
    what a text-cluster bootstrap needs: rows are repeats of 2,154 template texts, so
    resampling rows independently would report intervals that are far too narrow.
    """
    y_true = np.asarray([str(value) for value in y_true], dtype=object)
    y_pred = np.asarray([str(value) for value in y_pred], dtype=object)
    labels = [str(label) for label in labels]
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if groups is None:
        groups = np.arange(len(y_true))
    groups = np.asarray(groups, dtype=object)
    if len(groups) != len(y_true):
        raise ValueError("groups must have one entry per row")

    index_of = {label: i for i, label in enumerate(labels)}
    true_idx = np.array([index_of.get(value, -1) for value in y_true], dtype=int)
    pred_idx = np.array([index_of.get(value, -1) for value in y_pred], dtype=int)
    keep = (true_idx >= 0) & (pred_idx >= 0)
    true_idx, pred_idx = true_idx[keep], pred_idx[keep]
    groups = groups[keep]

    _, group_codes = np.unique(groups, return_inverse=True)
    rows_by_group = [np.flatnonzero(group_codes == code) for code in range(group_codes.max() + 1)]
    rng = np.random.default_rng(seed)
    n_classes = len(labels)
    samples = np.empty((n_boot, n_classes * 3 + 1), dtype=float)

    for iteration in range(n_boot):
        picked = rng.integers(0, len(rows_by_group), len(rows_by_group))
        rows = np.concatenate([rows_by_group[group] for group in picked])
        matrix = np.bincount(
            true_idx[rows] * n_classes + pred_idx[rows], minlength=n_classes * n_classes
        ).reshape(n_classes, n_classes)
        diagonal = np.diag(matrix).astype(float)
        predicted_total = matrix.sum(axis=0).astype(float)
        actual_total = matrix.sum(axis=1).astype(float)
        # zero_division=0, the same rule scikit-learn uses for the point estimates: a class
        # that is never predicted scores 0, so macro F1 stays comparable across resamples.
        precision = np.divide(diagonal, predicted_total, out=np.zeros(n_classes), where=predicted_total > 0)
        recall = np.divide(diagonal, actual_total, out=np.zeros(n_classes), where=actual_total > 0)
        denominator = precision + recall
        f1 = np.divide(
            2 * precision * recall, denominator, out=np.zeros(n_classes), where=denominator > 0
        )
        samples[iteration, :n_classes] = precision
        samples[iteration, n_classes:2 * n_classes] = recall
        samples[iteration, 2 * n_classes:3 * n_classes] = f1
        samples[iteration, -1] = f1.mean()

    lower, upper = 100 * (alpha / 2), 100 * (1 - alpha / 2)

    def interval(values) -> list[float | None]:
        with warnings.catch_warnings():
            # A class with no prediction in any resample yields an all-NaN slice.
            warnings.simplefilter("ignore", RuntimeWarning)
            bounds = np.nanpercentile(values, [lower, upper])
        return [None if not np.isfinite(bound) else round(float(bound), 4) for bound in bounds]

    per_class = {
        label: {
            "precision": interval(samples[:, position]),
            "recall": interval(samples[:, n_classes + position]),
            "f1": interval(samples[:, 2 * n_classes + position]),
        }
        for position, label in enumerate(labels)
    }
    return {
        "method": f"percentile bootstrap, {n_boot} resamples, {100 * (1 - alpha):.0f}% interval",
        "seed": int(seed),
        "groups": int(len(rows_by_group)),
        "rows": int(len(true_idx)),
        "per_class": per_class,
        "macro_f1": interval(samples[:, -1]),
    }


def per_class_support(labels) -> dict:
    counts = defaultdict(int)
    for label in labels:
        counts[str(label)] += 1
    return dict(sorted(counts.items()))
