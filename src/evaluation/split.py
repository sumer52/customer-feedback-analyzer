"""Near-duplicate-aware, cluster-grouped train/test splitting.

The original pipeline grouped rows by *exact* feedback text. Because 92.8% of the
rows repeat one of only 2,154 texts, and many of those texts are near-identical
paraphrases of templates, exact grouping still leaks: measured best-neighbour
character-TFIDF cosine between held-out and training texts has a median of 0.930.

This module clusters unique texts by character n-gram cosine similarity and puts a
whole cluster on one side of the split, so no near-duplicate pair straddles it.
"""
from __future__ import annotations

import random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def similarity_matrix(texts, ngram_range=(3, 5), min_df: int = 1) -> np.ndarray:
    """Dense cosine-similarity matrix over character n-grams of `texts`."""
    texts = [str(text) for text in texts]
    if not texts:
        return np.zeros((0, 0), dtype=float)
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
        lowercase=True,
    )
    matrix = vectorizer.fit_transform(texts)
    # Rows are L2-normalised by TfidfVectorizer, so the dot product is cosine.
    return (matrix @ matrix.T).toarray()


class _UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def cluster_texts(texts, threshold: float = 0.90, ngram_range=(3, 5)) -> list[list[int]]:
    """Group unique texts whose character-TFIDF cosine is >= `threshold`.

    Returns clusters as lists of indices into `texts`, each cluster sorted, and the
    list sorted by its smallest index (deterministic for a fixed input).
    """
    texts = [str(text) for text in texts]
    if not texts:
        return []
    similarity = similarity_matrix(texts, ngram_range=ngram_range)
    union = _UnionFind(len(texts))
    rows, cols = np.triu_indices(len(texts), k=1)
    close = similarity[rows, cols] >= threshold
    for left, right in zip(rows[close], cols[close]):
        union.union(int(left), int(right))

    grouped: dict[int, list[int]] = {}
    for index in range(len(texts)):
        grouped.setdefault(union.find(index), []).append(index)
    clusters = [sorted(members) for members in grouped.values()]
    clusters.sort(key=lambda members: members[0])
    return clusters


def cluster_split_rows(
    texts,
    threshold: float = 0.90,
    test_size: float = 0.20,
    seed: int = 42,
) -> dict:
    """Split *rows* so that near-duplicate texts never straddle train/test.

    `texts` is the per-row feedback text (repeats allowed). The split is made at the
    unique-text cluster level and weighted by row counts, so the test share of rows
    is close to `test_size`.
    """
    texts = [str(text) for text in texts]
    unique = list(dict.fromkeys(texts))
    index_of = {text: i for i, text in enumerate(unique)}
    row_counts = np.zeros(len(unique), dtype=int)
    for text in texts:
        row_counts[index_of[text]] += 1

    clusters = cluster_texts(unique, threshold=threshold)
    order = list(range(len(clusters)))
    random.Random(seed).shuffle(order)

    target = int(round(test_size * len(texts)))
    test_clusters: list[int] = []
    current = 0
    for cluster_id in order:
        weight = int(sum(row_counts[i] for i in clusters[cluster_id]))
        if current < target:
            test_clusters.append(cluster_id)
            current += weight
    if len(test_clusters) == len(clusters):  # never move everything to test
        test_clusters.pop()

    test_texts = {unique[i] for cluster_id in test_clusters for i in clusters[cluster_id]}
    test_rows = np.array([text in test_texts for text in texts], dtype=bool)
    train_idx = np.flatnonzero(~test_rows)
    test_idx = np.flatnonzero(test_rows)

    sizes = [len(members) for members in clusters]
    return {
        "train_idx": train_idx,
        "test_idx": test_idx,
        "clusters": clusters,
        "unique_texts": unique,
        "test_unique_texts": sorted(test_texts),
        "stats": {
            "threshold": float(threshold),
            "seed": int(seed),
            "test_size_target": float(test_size),
            "unique_texts": len(unique),
            "clusters": len(clusters),
            "largest_cluster_texts": int(max(sizes)) if sizes else 0,
            "singleton_clusters": int(sum(1 for size in sizes if size == 1)),
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "train_share": float(len(train_idx) / len(texts)),
        },
    }


def max_cross_similarity(train_texts, test_texts, ngram_range=(3, 5)) -> dict:
    """Best character-TFIDF cosine of each test text against the training texts."""
    train_texts = [str(text) for text in train_texts]
    test_texts = [str(text) for text in test_texts]
    if not train_texts or not test_texts:
        return {"max": 0.0, "median": 0.0, "share_above_0_90": 0.0, "share_above_0_80": 0.0}
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=ngram_range, min_df=1, sublinear_tf=True
    )
    vectorizer.fit(train_texts)
    train_matrix = vectorizer.transform(train_texts)
    test_matrix = vectorizer.transform(test_texts)
    best = (test_matrix @ train_matrix.T).toarray().max(axis=1)
    return {
        "max": float(best.max()),
        "median": float(np.median(best)),
        "share_above_0_90": float((best >= 0.90).mean()),
        "share_above_0_80": float((best >= 0.80).mean()),
    }
