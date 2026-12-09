"""Structured error analysis (Phase 8): privacy-safe failure report for each task.

Run from the repository root:

    python src/evaluation/error_analysis.py

Writes `reports/error_analysis.json` and `reports/error_analysis.md`. Rows are
identified by a hashed fingerprint only; raw customer text is not written.

The holdout has no sentiment or complaint errors (the templates are separable), so
those two tasks are analysed on the out-of-template probe instead. Priority errors
come from the cluster-grouped holdout.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.validation import normalise_text, text_fingerprint  # noqa: E402
from src.evaluation.split import cluster_split_rows  # noqa: E402

DATA = ROOT / "data" / "customer_feedback.csv"
PROBE = ROOT / "data" / "paraphrase_probe.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42
THRESHOLD = 0.90
REVIEW_THRESHOLD = 0.4097
MARGIN_THRESHOLD = 0.08
CONTEXT_COLUMNS = ["feedback_text", "channel", "customer_type", "order_value", "days_as_customer"]
MAX_EXAMPLES = 20


def _category(confidence: float, margin: float, text: str, repetition: int) -> str:
    if confidence < REVIEW_THRESHOLD:
        return "low_confidence"
    if margin < MARGIN_THRESHOLD:
        return "ambiguous_margin"
    if repetition > 5:
        return "high_repetition_template"
    if len(text) < 40:
        return "short_text"
    return "class_overlap"


def _examples(records: list[dict]) -> list[dict]:
    records.sort(key=lambda item: (item["category"], -item["confidence"]))
    chosen = records[:MAX_EXAMPLES]
    return [
        {"example_id": f"err-{index:02d}", **record}
        for index, record in enumerate(chosen, start=1)
    ]


def _summarise(name: str, records: list[dict], support: int, labels: list[str]) -> dict:
    confusions = Counter(
        f"true={item['true_label']} -> predicted={item['predicted_label']}" for item in records
    )
    return {
        "task": name,
        "evaluated_rows": support,
        "errors": len(records),
        "error_rate": round(len(records) / support, 4) if support else 0.0,
        "error_categories": dict(Counter(item["category"] for item in records).most_common()),
        "label_confusions": dict(confusions.most_common(10)),
        "per_true_class_errors": dict(Counter(item["true_label"] for item in records)),
        "labels": labels,
        "examples": _examples(records),
    }


def main() -> None:
    df = pd.read_csv(DATA)
    df["feedback_text"] = df["feedback_text"].astype(str)
    repetition = df["feedback_text"].map(normalise_text).value_counts()

    split = cluster_split_rows(
        df["feedback_text"].tolist(), threshold=THRESHOLD, test_size=0.20, seed=SEED
    )
    test_idx = split["test_idx"]
    test = df.iloc[test_idx].reset_index(drop=True)

    priority = joblib.load(MODELS / "priority_context_pipeline.joblib")
    sentiment = joblib.load(MODELS / "sentiment_pipeline.joblib")
    complaint = joblib.load(MODELS / "complaint_type_pipeline.joblib")

    # ---- Priority: cluster-grouped holdout ----------------------------------
    proba = priority.predict_proba(test[CONTEXT_COLUMNS])
    predicted = priority.predict(test[CONTEXT_COLUMNS])
    priority_labels = [str(label) for label in priority.classes_]
    priority_errors: list[dict] = []
    high_as_low = 0
    for row, pred, distribution in zip(test.itertuples(index=False), predicted, proba):
        true_label = str(row.priority)
        if true_label == pred:
            continue
        if true_label == "High" and pred != "High":
            high_as_low += 1
        ordered = np.sort(np.asarray(distribution, dtype=float))[::-1]
        priority_errors.append(
            {
                "fingerprint": text_fingerprint(row.feedback_text),
                "true_label": true_label,
                "predicted_label": str(pred),
                "confidence": round(float(ordered[0]), 4),
                "margin": round(float(ordered[0] - ordered[1]), 4),
                "category": _category(
                    float(ordered[0]),
                    float(ordered[0] - ordered[1]),
                    str(row.feedback_text),
                    int(repetition.get(normalise_text(row.feedback_text), 0)),
                ),
                "note": "priority label conflicts within the same text family",
            }
        )

    # ---- Sentiment and complaint: out-of-template probe ---------------------
    probe = pd.read_csv(PROBE)
    probe_errors: dict[str, list[dict]] = {"sentiment": [], "complaint_type": []}
    for model_name, target, model in (
        ("sentiment", "sentiment", sentiment),
        ("complaint_type", "complaint_type", complaint),
    ):
        distribution = model.predict_proba(probe["feedback_text"])
        labels = [str(label) for label in model.classes_]
        predicted = [labels[int(index)] for index in np.asarray(distribution).argmax(axis=1)]
        for text, true_label, pred, probabilities in zip(
            probe["feedback_text"], probe[target], predicted, distribution
        ):
            if str(true_label) == pred:
                continue
            ordered = np.sort(np.asarray(probabilities, dtype=float))[::-1]
            probe_errors[model_name].append(
                {
                    "fingerprint": text_fingerprint(str(text)),
                    "true_label": str(true_label),
                    "predicted_label": pred,
                    "confidence": round(float(ordered[0]), 4),
                    "margin": round(float(ordered[0] - ordered[1]), 4),
                    "category": "out_of_template_wording",
                    "note": "wording absent from the training templates",
                }
            )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": (
            "priority errors from the cluster-grouped v2 holdout; sentiment and complaint "
            "errors from the out-of-template probe, because the holdout contains none"
        ),
        "review_threshold": REVIEW_THRESHOLD,
        "tasks": {
            "priority": {
                **_summarise("priority", priority_errors, len(test), priority_labels),
                "true_high_predicted_lower": high_as_low,
                "high_priority_risk_note": (
                    "Counts true High rows predicted Medium or Low. A missed High is the most "
                    "expensive error in a triage queue, so it is reported separately."
                ),
            },
            "sentiment": _summarise(
                "sentiment", probe_errors["sentiment"], len(probe), [str(c) for c in sentiment.classes_]
            ),
            "complaint_type": _summarise(
                "complaint_type",
                probe_errors["complaint_type"],
                len(probe),
                [str(c) for c in complaint.classes_],
            ),
        },
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "error_analysis.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (REPORTS / "error_analysis.md").write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({name: task["errors"] for name, task in report["tasks"].items()}))


def _markdown(report: dict) -> str:
    lines = [
        "# Error analysis",
        "",
        f"Generated: {report['generated_at']}",
        "",
        report["method"],
        "",
        "Every example is identified by a hashed fingerprint. No customer text appears here.",
        "",
    ]
    for name, task in report["tasks"].items():
        lines += [
            f"## {name}",
            "",
            f"- Evaluated rows: {task['evaluated_rows']}",
            f"- Errors: {task['errors']} ({task['error_rate']:.1%})",
            f"- Categories: {task['error_categories'] or 'none'}",
            f"- Confusions: {task['label_confusions'] or 'none'}",
        ]
        if "true_high_predicted_lower" in task:
            lines.append(
                f"- True High predicted lower: {task['true_high_predicted_lower']} "
                "(the most expensive triage error)"
            )
        lines += [
            "",
            "| ID | True | Predicted | Confidence | Margin | Category |",
            "|---|---|---|---:|---:|---|",
        ]
        for example in task["examples"]:
            lines.append(
                f"| {example['example_id']} | {example['true_label']} | "
                f"{example['predicted_label']} | {example['confidence']:.3f} | "
                f"{example['margin']:.3f} | {example['category']} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
