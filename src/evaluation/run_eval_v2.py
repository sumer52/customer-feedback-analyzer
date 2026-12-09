"""Re-evaluate every shipped model on a near-duplicate-aware split (Phase 1).

Run from the repository root:

    python src/evaluation/run_eval_v2.py

Writes `reports/eval_v2.json` and `reports/evaluation_report_v2.md`. It never
overwrites `models/`, `reports/model_metrics.json` or `reports/data_summary.json`.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.ceiling import (  # noqa: E402
    dummy_baselines,
    oracle_ceiling,
    within_text_entropy,
)
from src.evaluation.metrics import (  # noqa: E402
    brier_score,
    classification_metrics,
    coverage_table,
    expected_calibration_error,
    per_class_bootstrap_ci,
    threshold_for_coverage,
)
from src.evaluation.split import cluster_split_rows, max_cross_similarity  # noqa: E402

DATA = ROOT / "data" / "customer_feedback.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42
THRESHOLD = 0.90
REVIEW_TARGET_SHARE = 0.20
CONTEXT_COLUMNS = ["feedback_text", "channel", "customer_type", "order_value", "days_as_customer"]


def _score(y_true, proba, labels, groups=None) -> dict:
    proba = np.asarray(proba, dtype=float)
    predicted = [labels[int(i)] for i in proba.argmax(axis=1)]
    metrics = classification_metrics(y_true, predicted, labels=labels)
    metrics["ece_10_bins"] = expected_calibration_error(y_true, proba, labels)
    metrics["brier"] = brier_score(y_true, proba, labels)
    metrics["mean_confidence"] = float(proba.max(axis=1).mean())
    if groups is not None:
        metrics["ci_95"] = per_class_bootstrap_ci(y_true, predicted, labels, groups=groups)
    return metrics


def _predict_text_model(model, texts):
    return model.predict(texts), model.predict_proba(texts), [str(c) for c in model.classes_]


def main() -> None:
    started = time.time()
    df = pd.read_csv(DATA)
    df["feedback_text"] = df["feedback_text"].astype(str)
    labels = {target: df[target].astype(str).tolist() for target in ("sentiment", "complaint_type", "priority")}

    split = cluster_split_rows(
        df["feedback_text"].tolist(), threshold=THRESHOLD, test_size=0.20, seed=SEED
    )
    train_idx, test_idx = split["train_idx"], split["test_idx"]
    stats = split["stats"]
    test_texts = df["feedback_text"].iloc[test_idx].tolist()
    train_texts = df["feedback_text"].iloc[train_idx].tolist()

    # One resampling unit per near-duplicate cluster, so interval width reflects the
    # 2,154 template families rather than the 30,000 repeated rows.
    cluster_of_text = {
        text: cluster_id
        for cluster_id, members in enumerate(split["clusters"])
        for text in (split["unique_texts"][index] for index in members)
    }
    row_groups = np.array(
        [cluster_of_text[text] for text in df["feedback_text"]], dtype=int
    )
    test_groups = row_groups[test_idx]

    leakage = max_cross_similarity(
        list(dict.fromkeys(train_texts)), list(dict.fromkeys(test_texts))
    )

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {
            "rows": int(len(df)),
            "unique_texts": int(df["feedback_text"].nunique()),
            "labels": {key: sorted(set(value)) for key, value in labels.items()},
        },
        "split": {
            "method": "cluster-grouped by char-TFIDF cosine (union-find), weighted 80/20",
            **stats,
        },
        "leakage_check": leakage,
        "confidence_interval": {
            "method": "cluster bootstrap over char-TFIDF text clusters",
            "resamples": 1000,
            "interval": "95% percentile",
            "seed": SEED,
            "test_groups": int(len(set(test_groups.tolist()))),
        },
        "ceiling": {},
        "dummies": {},
        "models": {},
    }

    # ---- Oracle ceiling and dummy baselines (priority) -----------------------
    priority_labels = labels["priority"]
    report["priority_label_structure"] = within_text_entropy(
        df["feedback_text"].tolist(), priority_labels
    )
    report["ceiling"]["priority"] = oracle_ceiling(
        df["feedback_text"].tolist(), priority_labels, mask=np.isin(np.arange(len(df)), test_idx)
    )
    report["dummies"]["priority"] = dummy_baselines(
        [priority_labels[i] for i in train_idx], [priority_labels[i] for i in test_idx]
    )
    for target in ("sentiment", "complaint_type"):
        report["dummies"][target] = dummy_baselines(
            [labels[target][i] for i in train_idx], [labels[target][i] for i in test_idx]
        )

    # ---- Shipped models -----------------------------------------------------
    y_test = {target: [labels[target][i] for i in test_idx] for target in labels}
    test_frame = df.iloc[test_idx][CONTEXT_COLUMNS].copy()

    for name, target, filename in (
        ("sentiment", "sentiment", "sentiment_pipeline.joblib"),
        ("complaint_type", "complaint_type", "complaint_type_pipeline.joblib"),
        ("priority_text", "priority", "priority_pipeline.joblib"),
    ):
        model = joblib.load(MODELS / filename)
        _, proba, classes = _predict_text_model(model, test_texts)
        report["models"][name] = _score(y_test[target], proba, classes, groups=test_groups)

    context_model = joblib.load(MODELS / "priority_context_pipeline.joblib")
    proba = context_model.predict_proba(test_frame)
    classes = [str(c) for c in context_model.classes_]
    report["models"]["priority_context"] = _score(
        y_test["priority"], proba, classes, groups=test_groups
    )

    import tensorflow as tf  # imported lazily: slow on CPU

    ann = tf.keras.models.load_model(MODELS / "priority_ann.keras", compile=False)
    ann_classes = json.loads((MODELS / "priority_ann_classes.json").read_text(encoding="utf-8"))
    ann_proba = ann.predict(np.asarray(test_texts, dtype=object), batch_size=256, verbose=0)
    report["models"]["priority_ann"] = _score(
        y_test["priority"], ann_proba, ann_classes, groups=test_groups
    )

    # ---- Review threshold derived from coverage, not accuracy ---------------
    context_conf = np.asarray(report["models"]["priority_context"]["mean_confidence"], dtype=float)
    context_proba = context_model.predict_proba(test_frame)
    context_conf = context_proba.max(axis=1)
    context_pred = [classes[int(i)] for i in context_proba.argmax(axis=1)]
    context_correct = np.array([p == t for p, t in zip(context_pred, y_test["priority"])], dtype=bool)

    threshold = threshold_for_coverage(context_conf, REVIEW_TARGET_SHARE)
    report["review_threshold"] = {
        "target_flagged_share": REVIEW_TARGET_SHARE,
        "threshold": threshold,
        "derived_on": "eval_v2 test split (coverage-based, not accuracy-tuned)",
        "coverage": coverage_table(context_conf, context_correct),
        "flagged_share_at_threshold": float((context_conf < threshold).mean()),
        "accuracy_flagged": float(context_correct[context_conf < threshold].mean())
        if (context_conf < threshold).any()
        else None,
        "accuracy_kept": float(context_correct[context_conf >= threshold].mean())
        if (context_conf >= threshold).any()
        else None,
    }
    report["review_threshold"]["coverage"].append(
        {
            "threshold": threshold,
            "flagged_count": int((context_conf < threshold).sum()),
            "flagged_share": float((context_conf < threshold).mean()),
            "accuracy_flagged": report["review_threshold"]["accuracy_flagged"],
            "accuracy_kept": report["review_threshold"]["accuracy_kept"],
        }
    )

    # ---- Comparison against the shipped (old-split) numbers -----------------
    old = json.loads((REPORTS / "model_metrics.json").read_text(encoding="utf-8"))
    report["old_split_reference"] = {
        "split": old["split"],
        "metrics": {
            name: {
                key: old[name][key]
                for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")
            }
            for name in (
                "sentiment",
                "complaint_type",
                "priority",
                "priority_context",
                "priority_ann",
            )
        },
    }

    report["contamination_note"] = (
        "The six shipped artifacts were trained on the v1 split, so a share of the v2 test rows "
        "were seen during training. Treat these as an artifact replay, not a clean generalization "
        "estimate; see reports/nlp_benchmark_v2.json for the same recipes retrained on the v2 split."
    )
    report["runtime_seconds"] = round(time.time() - started, 1)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "eval_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORTS / "evaluation_report_v2.md").write_text(_render_report(report), encoding="utf-8")

    summary = {
        "split": report["split"],
        "leakage_check": report["leakage_check"],
        "ceiling": {
            m: round(v, 4)
            for m, v in report["ceiling"]["priority"].items()
            if m in ("accuracy", "f1_macro")
        },
        "models": {
            name: {m: round(value[m], 4) for m in ("accuracy", "f1_macro", "ece_10_bins")}
            for name, value in report["models"].items()
        },
        "review_threshold": round(threshold, 4),
    }
    print(json.dumps(summary, indent=2))


def _interval(point: float, bounds: list | None) -> str:
    """`0.477 [0.463, 0.491]`, or the point alone when no interval exists."""
    if not bounds or any(bound is None for bound in bounds):
        return f"{point:.3f}"
    return f"{point:.3f} [{bounds[0]:.3f}, {bounds[1]:.3f}]"


def _render_report(report: dict) -> str:
    split = report["split"]
    leak = report["leakage_check"]
    lines = [
        "# Evaluation Report v2 — near-duplicate-aware split",
        "",
        f"Generated: {report['generated_at']} · runtime {report['runtime_seconds']}s",
        "",
        "## Why this report exists",
        "",
        "The shipped v1 numbers use a split that groups only *exact* feedback text. "
        "Because 92.8% of rows repeat one of 2,154 template texts, paraphrases of the "
        "same template still land on both sides of that split. This report re-measures "
        "the same frozen models on a split that groups near-duplicates too.",
        "",
        "## Split",
        "",
        f"- Cluster rule: character TF-IDF (3–5 grams), cosine ≥ {split['threshold']}",
        f"- Unique texts: {split['unique_texts']} → {split['clusters']} clusters "
        f"({split['singleton_clusters']} singletons, largest cluster {split['largest_cluster_texts']} texts)",
        f"- Rows: {split['train_rows']} train / {split['test_rows']} test "
        f"(train share {split['train_share']:.3f})",
        "",
        "### Leakage check on the new split",
        "",
        f"- Max character-TFIDF cosine between a test text and any train text: {leak['max']:.3f}",
        f"- Median best-neighbour cosine: {leak['median']:.3f}",
        f"- Test texts with a train neighbour ≥ 0.90: {leak['share_above_0_90']:.1%}",
        f"- Test texts with a train neighbour ≥ 0.80: {leak['share_above_0_80']:.1%}",
        "",
        "## Priority: what is achievable on this data",
        "",
        f"{report['priority_label_structure']['multi_label_share']:.1%} of unique texts carry more than one "
        f"priority label; mean within-text entropy is {report['priority_label_structure']['mean_entropy_nats']:.3f} nats "
        f"(max {report['priority_label_structure']['max_entropy_nats']:.3f}).",
        "",
        "| Reference point | Accuracy | Macro F1 |",
        "|---|---:|---:|",
    ]

    def row(label: str, metrics: dict) -> str:
        return f"| {label} | {metrics['accuracy']:.3f} | {metrics['f1_macro']:.3f} |"

    lines.append(row("Stratified dummy", report["dummies"]["priority"]["stratified"]))
    lines.append(row("Most-frequent dummy", report["dummies"]["priority"]["most_frequent"]))
    lines.append(row("**Oracle ceiling (majority per text)**", report["ceiling"]["priority"]))
    for name, label in (
        ("priority_text", "Shipped text-only Logistic Regression"),
        ("priority_context", "Shipped context pipeline"),
        ("priority_ann", "Shipped Keras ANN"),
    ):
        lines.append(row(label, report["models"][name]))

    lines += [
        "",
        "## Model scores on the new split",
        "",
        "| Model | Accuracy | Macro F1 | ECE (10 bins) | Brier |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, metrics in report["models"].items():
        lines.append(
            f"| {name} | {metrics['accuracy']:.3f} | {metrics['f1_macro']:.3f} | "
            f"{metrics['ece_10_bins']:.3f} | {metrics['brier']:.3f} |"
        )

    interval_meta = report.get("confidence_interval")
    if interval_meta:
        lines += [
            "",
            f"### Per-class 95% intervals ({interval_meta['method']})",
            "",
            f"{interval_meta['resamples']} percentile resamples, seed {interval_meta['seed']}. The "
            f"resampling unit is the near-duplicate text cluster ({interval_meta['test_groups']} "
            "clusters in the test split), not the row: rows repeat 2,154 template texts, so a row "
            "bootstrap would report intervals that are far too narrow. A zero-width interval "
            "(sentiment, complaint type) means no error occurred in these clusters, not that the "
            "model cannot fail on new wording: the out-of-template probe is that check.",
        ]
        for name, metrics in report["models"].items():
            ci = metrics.get("ci_95")
            if not ci:
                continue
            macro = _interval(metrics["f1_macro"], ci["macro_f1"])
            lines += [
                "",
                f"**{name}** — macro F1 {macro}",
                "",
                "| Class | Support | Precision | Recall | F1 |",
                "|---|---:|---|---|---|",
            ]
            for label, stats in metrics["per_class"].items():
                bounds = ci["per_class"].get(label, {})
                lines.append(
                    f"| {label} | {stats['support']} | "
                    f"{_interval(stats['precision'], bounds.get('precision'))} | "
                    f"{_interval(stats['recall'], bounds.get('recall'))} | "
                    f"{_interval(stats['f1'], bounds.get('f1'))} |"
                )

    lines += [
        "",
        "## v1 vs v2 (same frozen artifacts, different split)",
        "",
        "| Model | v1 accuracy | v2 accuracy | v1 macro F1 | v2 macro F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    name_map = {
        "sentiment": "sentiment",
        "complaint_type": "complaint_type",
        "priority_text": "priority",
        "priority_context": "priority_context",
        "priority_ann": "priority_ann",
    }
    for name, old_name in name_map.items():
        old = report["old_split_reference"]["metrics"][old_name]
        new = report["models"][name]
        lines.append(
            f"| {name} | {old['accuracy']:.3f} | {new['accuracy']:.3f} | "
            f"{old['f1_macro']:.3f} | {new['f1_macro']:.3f} |"
        )

    review = report["review_threshold"]
    lines += [
        "",
        "## Review threshold (coverage-derived)",
        "",
        f"Target: flag ~{review['target_flagged_share']:.0%} of records. "
        f"Derived cut-off: **priority confidence < {review['threshold']:.3f}** "
        f"(flags {review['flagged_share_at_threshold']:.1%} of the test rows).",
        "",
        "| Threshold | Flagged share | Accuracy when flagged | Accuracy when kept |",
        "|---|---:|---:|---:|",
    ]
    for item in review["coverage"]:
        flagged = f"{item['accuracy_flagged']:.3f}" if item["accuracy_flagged"] is not None else "—"
        kept = f"{item['accuracy_kept']:.3f}" if item["accuracy_kept"] is not None else "—"
        lines.append(
            f"| {item['threshold']:.3f} | {item['flagged_share']:.1%} | {flagged} | {kept} |"
        )

    lines += [
        "",
        "## Honest interpretation",
        "",
        "- These numbers are lower than v1 and that is expected: v1 benefited from near-duplicate leakage.",
        "- Priority cannot exceed its oracle ceiling on this dataset; the gap to the ceiling, not the raw score, "
        "is the meaningful headroom.",
        "- The threshold is derived from coverage on the evaluation split, so re-derive it on fresh production "
        "data before relying on the abstain path.",
        "- Nothing was retrained: all six artifacts are the shipped ones from commit `a35bf75`.",
        "- **Contamination caveat:** those artifacts were fitted on the v1 split, so some v2 test rows "
        "were seen in training. These rows are a replay check, not a clean generalization estimate. "
        "`reports/nlp_benchmark_v2.json` holds the same recipes retrained on the v2 train split.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
