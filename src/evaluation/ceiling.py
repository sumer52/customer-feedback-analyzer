"""Irreducible-noise ceiling and dummy baselines.

Priority is multi-label per text: 97.2% of the 2,154 unique feedback texts carry
more than one priority label. No model that only sees the text can do better than
predicting each text's majority label, so that oracle is the honest ceiling.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .metrics import classification_metrics


def majority_label_per_text(texts, labels) -> dict:
    """Map each unique text to its most frequent label (ties broken alphabetically)."""
    counts: dict[str, Counter] = {}
    for text, label in zip(texts, labels):
        counts.setdefault(str(text), Counter())[str(label)] += 1
    majority = {}
    for text, counter in counts.items():
        top = max(counter.items(), key=lambda item: (item[1], item[0]))
        majority[text] = top[0]
    return majority


def within_text_entropy(texts, labels) -> dict:
    """Mean Shannon entropy (nats) of the label distribution inside each text."""
    counts: dict[str, Counter] = {}
    for text, label in zip(texts, labels):
        counts.setdefault(str(text), Counter())[str(label)] += 1
    entropies = []
    multi_label_texts = 0
    for counter in counts.values():
        total = sum(counter.values())
        probs = np.array([value / total for value in counter.values()], dtype=float)
        entropies.append(float(-(probs * np.log(probs)).sum()))
        if len(counter) > 1:
            multi_label_texts += 1
    return {
        "unique_texts": len(counts),
        "multi_label_texts": multi_label_texts,
        "multi_label_share": multi_label_texts / len(counts) if counts else 0.0,
        "mean_entropy_nats": float(np.mean(entropies)) if entropies else 0.0,
        "max_entropy_nats": float(np.log(3)),
    }


def oracle_ceiling(texts, labels, mask=None) -> dict:
    """Score the majority-per-text oracle on the rows selected by `mask`."""
    texts = [str(text) for text in texts]
    labels = [str(label) for label in labels]
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        texts = [t for t, keep in zip(texts, mask) if keep]
        labels = [label for label, keep in zip(labels, mask) if keep]
    majority = majority_label_per_text(texts, labels)
    oracle_pred = [majority[text] for text in texts]
    return classification_metrics(labels, oracle_pred, labels=sorted(set(labels)))


def dummy_baselines(train_labels, test_labels) -> dict:
    """Stratified and most-frequent baselines fitted on the training labels only."""
    train_labels = [str(label) for label in train_labels]
    test_labels = [str(label) for label in test_labels]
    counts = Counter(train_labels)
    total = sum(counts.values())
    classes = sorted(counts)

    most_frequent = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
    most_frequent_pred = [most_frequent] * len(test_labels)

    # Deterministic "stratified" dummy: repeat the training label distribution in
    # proportion, assigned in a fixed order, so the score is reproducible.
    quotas = {label: int(round(counts[label] / total * len(test_labels))) for label in classes}
    stratified_pred: list[str] = []
    for label in classes:
        stratified_pred.extend([label] * quotas[label])
    while len(stratified_pred) < len(test_labels):
        stratified_pred.append(most_frequent)
    stratified_pred = stratified_pred[: len(test_labels)]

    return {
        "most_frequent": classification_metrics(test_labels, most_frequent_pred, labels=classes),
        "stratified": classification_metrics(test_labels, stratified_pred, labels=classes),
        "train_distribution": {label: counts[label] for label in classes},
    }
