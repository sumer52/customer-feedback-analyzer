from __future__ import annotations

import pandas as pd

from src.evaluation.split import cluster_split_rows, cluster_texts, max_cross_similarity

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_near_duplicate_texts_land_in_one_cluster():
    texts = [
        "the delivery driver left my parcel in the rain and the box was soaked through",
        "the delivery driver left my parcel in the rain and the box was soaked",
        "my invoice was charged twice for a single monthly subscription payment",
    ]
    clusters = cluster_texts(texts, threshold=0.90)
    assert len(clusters) == 2
    assert [0, 1] in clusters


def test_split_has_no_cross_split_pair_at_the_threshold():
    frame = pd.read_csv(ROOT / "data" / "customer_feedback.csv")
    split = cluster_split_rows(frame["feedback_text"].tolist(), threshold=0.90, test_size=0.20, seed=42)
    train_texts = frame["feedback_text"].iloc[split["train_idx"]].tolist()
    test_texts = frame["feedback_text"].iloc[split["test_idx"]].tolist()

    assert set(train_texts).isdisjoint(set(test_texts))
    assert 0.75 <= split["stats"]["train_share"] <= 0.85

    leak = max_cross_similarity(list(dict.fromkeys(train_texts)), list(dict.fromkeys(test_texts)))
    assert leak["share_above_0_90"] == 0.0
    assert leak["max"] < 0.90


def test_split_is_deterministic():
    texts = ["broken item again"] * 5 + ["late delivery parcel"] * 5 + ["refund please now"] * 5
    first = cluster_split_rows(texts, seed=42)
    second = cluster_split_rows(texts, seed=42)
    assert first["train_idx"].tolist() == second["train_idx"].tolist()
    assert first["test_idx"].tolist() == second["test_idx"].tolist()
