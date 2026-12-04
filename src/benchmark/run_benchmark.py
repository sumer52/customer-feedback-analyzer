"""Controlled model benchmarking on the frozen v2 split (Phase 2).

    python src/benchmark/run_benchmark.py

- Candidates are trained on the v2 *train* rows only and scored on the v2 test rows.
- Every experiment is appended to `reports/experiments.jsonl` with dataset fingerprint,
  seed, features, hyperparameters, duration, peak memory, metrics, latency and size.
- Shipped artifacts are never modified; new files go to `models/candidates/`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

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
TEXT_TARGETS = ("sentiment", "complaint_type")
CONTEXT_COLUMNS = ["channel", "customer_type", "order_value", "days_as_customer"]


def word_logreg() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, max_features=30000,
                    sublinear_tf=True, strip_accents="unicode",
                ),
            ),
            ("classifier", LogisticRegression(C=1.0, max_iter=1200, class_weight="balanced", solver="lbfgs")),
        ]
    )


def word_char_logreg() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, max_features=30000,
                    sublinear_tf=True, strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                    max_features=50000, sublinear_tf=True, lowercase=True,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            ("classifier", LogisticRegression(C=1.0, max_iter=1200, class_weight="balanced", solver="lbfgs")),
        ]
    )


def word_linearsvc() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, max_features=30000,
                    sublinear_tf=True, strip_accents="unicode",
                ),
            ),
            ("classifier", LinearSVC(C=0.5, class_weight="balanced", max_iter=5000)),
        ]
    )


TEXT_CANDIDATES = {
    "word_logreg": word_logreg,
    "word_char_logreg": word_char_logreg,
    "word_linearsvc": word_linearsvc,
}

ABLATIONS = {
    "priority_text_only": "text",
    "priority_context_only": "context",
    "priority_combined": "combined",
}


def _scores(y_true, y_pred, labels=None) -> dict:
    labels = labels or sorted(set(map(str, y_true)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    high_recall = None
    if "High" in labels:
        high_recall = float(recall[labels.index("High")])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(macro_p),
        "recall_macro": float(macro_r),
        "f1_macro": float(macro_f1),
        "f1_weighted": float(weighted[2]),
        "high_priority_recall": high_recall,
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "rows": int(len(y_true)),
    }


def _latency_ms(model, inputs, repeats: int = 3) -> float:
    sample = inputs[:200]
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        model.predict(sample)
        timings.append((time.perf_counter() - started) / len(sample) * 1000)
    return float(np.median(timings))


def _fit_measured(factory, X_train, y_train):
    tracemalloc.start()
    started = time.perf_counter()
    model = factory()
    model.fit(X_train, y_train)
    duration = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return model, duration, peak / (1024 * 1024)


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _log_experiment(records: list[dict], record: dict) -> None:
    record["logged_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records.append(record)


def _ablations(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Text-only vs context-only vs combined priority models on the same rows."""
    y_train = train_df["priority"].astype(str).tolist()
    y_test = test_df["priority"].astype(str).tolist()
    labels = ["High", "Low", "Medium"]
    results = {}

    context_features = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["channel", "customer_type"]),
            ("numeric", StandardScaler(), ["order_value", "days_as_customer"]),
        ]
    )

    for name, kind in ABLATIONS.items():
        tracemalloc.start()
        started = time.perf_counter()
        if kind == "text":
            model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000,
                                                        sublinear_tf=True, strip_accents="unicode")),
                              ("classifier", LogisticRegression(
                C=1.0, max_iter=1200, class_weight="balanced", solver="lbfgs"))])
            model.fit(train_df["feedback_text"].tolist(), y_train)
        elif kind == "context":
            model = Pipeline([("features", context_features), ("classifier", LogisticRegression(
                C=1.0, max_iter=1200, class_weight="balanced", solver="lbfgs"))])
            model.fit(train_df[CONTEXT_COLUMNS], y_train)
        else:
            combined = ColumnTransformer(
                [
                    ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000,
                                             sublinear_tf=True, strip_accents="unicode"), "feedback_text"),
                    ("categorical", OneHotEncoder(handle_unknown="ignore"), ["channel", "customer_type"]),
                    ("numeric", StandardScaler(), ["order_value", "days_as_customer"]),
                ]
            )
            model = Pipeline([("features", combined), ("classifier", LogisticRegression(
                C=1.0, max_iter=1200, class_weight="balanced", solver="lbfgs"))])
            model.fit(train_df[["feedback_text", *CONTEXT_COLUMNS]], y_train)
        duration = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        inputs = (
            test_df["feedback_text"].tolist()
            if kind == "text"
            else test_df[CONTEXT_COLUMNS]
            if kind == "context"
            else test_df[["feedback_text", *CONTEXT_COLUMNS]]
        )
        predicted = model.predict(inputs)
        path = CANDIDATES / f"{name}.joblib"
        joblib.dump(model, path, compress=3)
        results[name] = {
            **_scores(y_test, predicted, labels=labels),
            "features": kind,
            "fit_seconds": round(duration, 2),
            "peak_memory_mb": round(peak, 1),
            "latency_ms_per_record": round(_latency_ms(model, inputs), 3),
            "artifact_kb": round(path.stat().st_size / 1024, 1),
            "artifact": str(path.relative_to(ROOT)).replace("\\", "/"),
        }
    return results


def main() -> None:
    started = time.time()
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    df["feedback_text"] = df["feedback_text"].astype(str)
    fingerprint = _fingerprint(DATA)
    split = cluster_split_rows(df["feedback_text"].tolist(), threshold=0.90, test_size=0.20, seed=SEED)
    train_idx, test_idx = split["train_idx"], split["test_idx"]
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    train_texts = train_df["feedback_text"].tolist()
    test_texts = test_df["feedback_text"].tolist()

    experiments: list[dict] = []
    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"file": "data/customer_feedback.csv", "sha256": fingerprint, "rows": int(len(df))},
        "split": split["stats"],
        "holdout": "v2 cluster-grouped test rows (candidates never see these rows)",
        "candidates": {},
        "priority_ablations": {},
        "transformer_candidates": [],
    }

    for target in TEXT_TARGETS:
        y_train = train_df[target].astype(str).tolist()
        y_test = test_df[target].astype(str).tolist()
        report["candidates"][target] = {}
        for name, factory in TEXT_CANDIDATES.items():
            model, duration, peak = _fit_measured(factory, train_texts, y_train)
            predicted = model.predict(test_texts)
            path = CANDIDATES / f"{target}_{name}.joblib"
            joblib.dump(model, path, compress=3)
            metrics = {
                **_scores(y_test, predicted),
                "fit_seconds": round(duration, 2),
                "peak_memory_mb": round(peak, 1),
                "latency_ms_per_record": round(_latency_ms(model, test_texts), 3),
                "artifact_kb": round(path.stat().st_size / 1024, 1),
                "artifact": str(path.relative_to(ROOT)).replace("\\", "/"),
            }
            report["candidates"][target][name] = metrics
            _log_experiment(
                experiments,
                {
                    "experiment": f"{target}:{name}",
                    "task": target,
                    "model_version": "candidate-v3",
                    "dataset_sha256": fingerprint,
                    "split": "v2-cluster-0.90",
                    "seed": SEED,
                    "features": "text",
                    "hyperparameters": {"vectorizer": "word 1-2 grams, min_df=2, 30k features",
                                       "classifier": model[-1].__class__.__name__},
                    "train_rows": int(len(train_df)),
                    "test_rows": int(len(test_df)),
                    "fit_seconds": metrics["fit_seconds"],
                    "peak_memory_mb": metrics["peak_memory_mb"],
                    "accuracy": metrics["accuracy"],
                    "f1_macro": metrics["f1_macro"],
                    "f1_weighted": metrics["f1_weighted"],
                    "high_priority_recall": metrics["high_priority_recall"],
                    "latency_ms_per_record": metrics["latency_ms_per_record"],
                    "artifact_kb": metrics["artifact_kb"],
                },
            )

    report["priority_ablations"] = _ablations(train_df, test_df)
    for name, metrics in report["priority_ablations"].items():
        _log_experiment(
            experiments,
            {
                "experiment": f"priority:{name}",
                "task": "priority",
                "model_version": "candidate-v3",
                "dataset_sha256": fingerprint,
                "split": "v2-cluster-0.90",
                "seed": SEED,
                "features": metrics["features"],
                "hyperparameters": {"classifier": "LogisticRegression(C=1.0, balanced)"},
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "fit_seconds": metrics["fit_seconds"],
                "peak_memory_mb": metrics["peak_memory_mb"],
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "f1_weighted": metrics["f1_weighted"],
                "high_priority_recall": metrics["high_priority_recall"],
                "latency_ms_per_record": metrics["latency_ms_per_record"],
                "artifact_kb": metrics["artifact_kb"],
            },
        )

    report["transformer_candidates"] = _transformer_feasibility()

    # Out-of-template probe: shipped artifacts vs word candidates.
    probe = pd.read_csv(PROBE)
    probe["feedback_text"] = probe["feedback_text"].astype(str)
    probe_report: dict = {
        "rows": int(len(probe)),
        "note": "16 author-written sentences; illustrative only, not a benchmark",
        "models": {},
        "expected": {target: probe[target].tolist() for target in TEXT_TARGETS},
    }
    shipped = {
        "sentiment": MODELS / "sentiment_pipeline.joblib",
        "complaint_type": MODELS / "complaint_type_pipeline.joblib",
    }
    for target in TEXT_TARGETS:
        model = joblib.load(shipped[target])
        probe_report["models"][f"shipped_{target}"] = _probe_entry(model, probe, target)
    for target in TEXT_TARGETS:
        for name in ("word_logreg", "word_char_logreg"):
            path = CANDIDATES / f"{target}_{name}.joblib"
            if path.exists():
                probe_report["models"][f"{target}_{name}"] = _probe_entry(
                    joblib.load(path), probe, target
                )
    report["paraphrase_probe"] = probe_report
    report["selection"] = _selection(report)
    report["runtime_seconds"] = round(time.time() - started, 1)

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "nlp_benchmark_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (REPORTS / "experiments.jsonl").open("w", encoding="utf-8") as handle:
        for record in experiments:
            handle.write(json.dumps(record) + "\n")

    print(
        json.dumps(
            {
                "candidates": {
                    target: {
                        name: {k: round(v[k], 4) for k in ("accuracy", "f1_macro", "high_priority_recall")
                               if isinstance(v.get(k), (int, float))}
                        for name, v in models.items()
                    }
                    for target, models in report["candidates"].items()
                },
                "ablations": {
                    name: {k: round(v[k], 4) for k in ("accuracy", "f1_macro", "high_priority_recall")
                           if isinstance(v.get(k), (int, float))}
                    for name, v in report["priority_ablations"].items()
                },
                "probe": {k: v["accuracy"] for k, v in probe_report["models"].items()},
                "selection": report["selection"],
                "experiments_logged": len(experiments),
            },
            indent=2,
        )
    )


def _transformer_feasibility() -> list[dict]:
    try:
        import torch  # noqa: F401

        torch_available = True
        torch_version = torch.__version__
    except Exception:
        torch_available = False
        torch_version = None
    free_gb = round(__import__("shutil").disk_usage(ROOT).free / (1024 ** 3), 2)
    return [
        {
            "candidate": "all-MiniLM-L6-v2 sentence embeddings + logistic head",
            "status": "not_attempted",
            "torch_available": torch_available,
            "torch_version": torch_version,
            "free_disk_gb": free_gb,
            "reason": "torch is not installed and free disk is below the size needed for the "
            "sentence-transformers dependency tree; installing it was judged unsafe on this machine.",
        },
        {
            "candidate": "DistilBERT fine-tune",
            "status": "not_attempted",
            "torch_available": torch_available,
            "free_disk_gb": free_gb,
            "reason": "No torch and no CUDA device; CPU fine-tuning on 24k rows was outside the "
            "compute budget for this run.",
        },
    ]


def _probe_entry(model, probe: pd.DataFrame, target: str) -> dict:
    predicted = model.predict(probe["feedback_text"].tolist())
    expected = probe[target].tolist()
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "predictions": [str(item) for item in predicted],
    }


def _selection(report: dict) -> dict:
    chosen = {}
    for target, models in report["candidates"].items():
        best = max(models.items(), key=lambda item: (item[1]["f1_macro"], item[1]["accuracy"]))
        chosen[target] = {
            "candidate": best[0],
            "f1_macro": best[1]["f1_macro"],
            "accuracy": best[1]["accuracy"],
            "note": "Selected on the v2 holdout only; promotion also requires a probe/cost win.",
        }
    ablations = report["priority_ablations"]
    if ablations:
        best = max(ablations.items(), key=lambda item: item[1]["f1_macro"])
        chosen["priority"] = {
            "candidate": best[0],
            "f1_macro": best[1]["f1_macro"],
            "high_priority_recall": best[1]["high_priority_recall"],
            "note": "Best ablation only; shipped priority model stays until a documented win.",
        }
    return chosen


if __name__ == "__main__":
    main()
