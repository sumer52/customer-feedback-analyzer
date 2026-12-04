"""Benchmark candidate text models on the near-duplicate-aware split (Phase 2).

Candidates are trained from scratch on the v2 *train* rows only and scored on the
v2 test rows, so these are clean generalization numbers (unlike the replay of the
shipped artifacts in `reports/eval_v2.json`).

    python src/benchmark/run_benchmark.py

New artifacts go to `models/candidates/`. Nothing in `models/` is modified.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.split import cluster_split_rows  # noqa: E402

DATA = ROOT / "data" / "customer_feedback.csv"
PROBE = ROOT / "data" / "paraphrase_probe.csv"
MODELS = ROOT / "models"
CANDIDATES = MODELS / "candidates"
REPORTS = ROOT / "reports"
SEED = 42
TARGETS = ("sentiment", "complaint_type")


def word_logreg() -> Pipeline:
    """The shipped recipe, retrained: word TF-IDF (1–2 grams) + Logistic Regression."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=30000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0, max_iter=1200, class_weight="balanced", solver="lbfgs"
                ),
            ),
        ]
    )


def word_char_logreg() -> Pipeline:
    """Word + character n-grams: catches paraphrase and templates the word model misses."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=30000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=50000,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "classifier",
                LogisticRegression(
                    C=1.0, max_iter=1200, class_weight="balanced", solver="lbfgs"
                ),
            ),
        ]
    )


CANDIDATES_REGISTRY = {
    "word_logreg": word_logreg,
    "word_char_logreg": word_char_logreg,
}


def _scores(y_true, y_pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "rows": int(len(y_true)),
    }


def _latency_ms_per_record(model, texts, repeats: int = 3) -> float:
    sample = list(texts[:200])
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        model.predict(sample)
        timings.append((time.perf_counter() - started) / len(sample) * 1000)
    return float(np.median(timings))


def main() -> None:
    started = time.time()
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    df["feedback_text"] = df["feedback_text"].astype(str)
    split = cluster_split_rows(df["feedback_text"].tolist(), threshold=0.90, test_size=0.20, seed=SEED)
    train_idx, test_idx = split["train_idx"], split["test_idx"]
    train_texts = df["feedback_text"].iloc[train_idx].tolist()
    test_texts = df["feedback_text"].iloc[test_idx].tolist()

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split["stats"],
        "holdout": "v2 cluster-grouped test rows (clean: candidates never see these rows)",
        "models": {},
        "transformer_candidates": [
            {
                "candidate": "sentence-transformers/all-MiniLM-L6-v2 + logistic head",
                "status": "not_attempted",
                "reason": "torch is not installed and only ~3.1 GB of disk were free; installing the "
                "sentence-transformers dependency tree was judged too risky for this machine.",
            },
            {
                "candidate": "DistilBERT fine-tune",
                "status": "not_attempted",
                "reason": "No CUDA device and no torch; CPU fine-tuning of DistilBERT on 24k rows was "
                "outside the compute budget. Revisit on a machine with torch installed.",
            },
        ],
    }

    fitted = {}
    for target in TARGETS:
        y_train = df[target].astype(str).iloc[train_idx].tolist()
        y_test = df[target].astype(str).iloc[test_idx].tolist()
        report["models"][target] = {}
        for name, factory in CANDIDATES_REGISTRY.items():
            model = factory()
            fit_started = time.perf_counter()
            model.fit(train_texts, y_train)
            fit_seconds = time.perf_counter() - fit_started
            predicted = model.predict(test_texts)
            path = CANDIDATES / f"{target}_{name}.joblib"
            joblib.dump(model, path, compress=3)
            fitted[(target, name)] = model
            report["models"][target][name] = {
                **_scores(y_test, predicted),
                "fit_seconds": round(fit_seconds, 1),
                "latency_ms_per_record": round(_latency_ms_per_record(model, test_texts), 3),
                "artifact_kb": round(path.stat().st_size / 1024, 1),
                "artifact": str(path.relative_to(ROOT)).replace("\\", "/"),
            }

    # ---- Out-of-template paraphrase probe ---------------------------------
    probe = pd.read_csv(PROBE)
    probe["feedback_text"] = probe["feedback_text"].astype(str)
    probe_report = {"rows": int(len(probe)), "note": "16 author-written sentences, illustrative only", "models": {}}

    shipped_files = {
        "sentiment": MODELS / "sentiment_pipeline.joblib",
        "complaint_type": MODELS / "complaint_type_pipeline.joblib",
    }
    for target in TARGETS:
        shipped = joblib.load(shipped_files[target])
        probe_report["models"][f"shipped_{target}"] = {
            "accuracy": float(accuracy_score(probe[target], shipped.predict(probe["feedback_text"].tolist()))),
            "predictions": shipped.predict(probe["feedback_text"].tolist()).tolist(),
        }
    for target in TARGETS:
        for name in CANDIDATES_REGISTRY:
            model = fitted[(target, name)]
            probe_report["models"][f"{target}_{name}"] = {
                "accuracy": float(accuracy_score(probe[target], model.predict(probe["feedback_text"].tolist()))),
                "predictions": model.predict(probe["feedback_text"].tolist()).tolist(),
            }
    probe_report["expected"] = {target: probe[target].tolist() for target in TARGETS}
    report["paraphrase_probe"] = probe_report

    report["recommendation"] = _recommend(report)
    report["runtime_seconds"] = round(time.time() - started, 1)
    (REPORTS / "nlp_benchmark_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "models": report["models"],
            "probe": {
                key: value["accuracy"] for key, value in report["paraphrase_probe"]["models"].items()
            },
            "recommendation": report["recommendation"],
        },
        indent=2,
    ))


def _recommend(report: dict) -> dict:
    """Pick the best candidate per target by macro F1 on the clean holdout."""
    chosen = {}
    for target, models in report["models"].items():
        best = max(models.items(), key=lambda item: (item[1]["f1_macro"], item[1]["accuracy"]))
        chosen[target] = {
            "candidate": best[0],
            "macro_f1": best[1]["f1_macro"],
            "accuracy": best[1]["accuracy"],
            "reason": "highest macro F1 on the cluster-grouped holdout",
        }
    return chosen


if __name__ == "__main__":
    main()
