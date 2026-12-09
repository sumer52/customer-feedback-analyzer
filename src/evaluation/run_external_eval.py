"""Test the shipped models on external Kaggle data (domain shift, not training).

    python src/evaluation/run_external_eval.py

Writes `reports/external_eval.json` and `reports/external_eval.md`. Nothing is
retrained and `models/` is not touched. Each text is scored once, so repeated
reviews cannot inflate the numbers. Texts that carry more than one label are
dropped and counted, not resolved by majority vote.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import external_sources  # noqa: E402
from src.evaluation.metrics import classification_metrics, per_class_bootstrap_ci  # noqa: E402

MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MAX_ROWS = 20000

TASKS = [
    {
        "name": "sentiment_flipkart",
        "source": "flipkart",
        "target": "sentiment",
        "model": "sentiment_pipeline.joblib",
        "note": "Dataset author's Sentiment column. Not verified human ground truth.",
    },
    {
        "name": "sentiment_clothing",
        "source": "clothing",
        "target": "sentiment",
        "model": "sentiment_pipeline.joblib",
        "note": "Rating-derived label (>=4 Positive, 3 Neutral, <=2 Negative). Heuristic, not annotation.",
    },
    {
        "name": "complaint_tickets",
        "source": "tickets",
        "target": "complaint_type",
        "model": "complaint_type_pipeline.joblib",
        "note": (
            "Synthetic, template-generated ticket text (see docs/KAGGLE_DATASETS.md); only the "
            "three ticket types that map onto this project's taxonomy are scored."
        ),
    },
    {
        "name": "priority_tickets",
        "source": "tickets",
        "target": "priority",
        "model": "priority_context_pipeline.joblib",
        "note": (
            "Critical is mapped to High. The text is synthetic (see docs/KAGGLE_DATASETS.md), so "
            "this measures template shift, not real-world tickets. Labels come from the dataset, "
            "not from a queue policy."
        ),
    },
]


def _prepare(source: str, target: str) -> tuple[pd.DataFrame, dict]:
    frame = external_sources.load(source)
    if frame is None:
        raise SystemExit(f"{source} is not downloaded; run src/data/external_report.py --download")
    stats = {"rows_loaded": int(len(frame)), "unique_texts": int(frame["text"].nunique())}
    labelled = frame.dropna(subset=[target])
    stats["rows_labelled"] = int(len(labelled))
    grouped = labelled.groupby("text")[target].nunique()
    conflicted = set(grouped[grouped > 1].index)
    stats["texts_with_conflicting_labels"] = int(len(conflicted))
    deduped = (
        labelled[~labelled["text"].isin(conflicted)]
        .drop_duplicates(subset=["text"])
        .reset_index(drop=True)
    )
    if len(deduped) > MAX_ROWS:
        deduped = deduped.sample(n=MAX_ROWS, random_state=42).reset_index(drop=True)
        stats["sampled_to"] = MAX_ROWS
    stats["texts_scored"] = int(len(deduped))
    return deduped, stats


def main() -> None:
    results = []
    for task in TASKS:
        frame, stats = _prepare(task["source"], task["target"])
        model = joblib.load(MODELS / task["model"])
        columns = ["feedback_text", "channel", "customer_type", "order_value", "days_as_customer"]
        defaults = json.loads(
            (MODELS / "priority_context_defaults.json").read_text(encoding="utf-8")
        )
        frame["channel"] = (
            frame["channel"].fillna("Not provided") if "channel" in frame.columns else "Not provided"
        )
        frame["customer_type"] = "Not provided"
        frame["order_value"] = float(defaults["order_value_median"])
        frame["days_as_customer"] = float(defaults["days_as_customer_median"])
        frame["feedback_text"] = frame["text"]
        if task["target"] == "priority":
            probabilities = model.predict_proba(frame[columns])
            predicted = model.predict(frame[columns])
        else:
            probabilities = model.predict_proba(frame["feedback_text"])
            predicted = model.predict(frame["feedback_text"])
        labels = [str(label) for label in model.classes_]
        metrics = classification_metrics(frame[task["target"]].tolist(), list(predicted), labels=labels)
        metrics["ci_95"] = per_class_bootstrap_ci(
            frame[task["target"]].tolist(), list(predicted), labels, n_boot=500, seed=42
        )
        metrics["mean_confidence"] = round(float(probabilities.max(axis=1).mean()), 4)
        results.append(
            {
                "name": task["name"],
                "source": task["source"],
                **stats,
                "note": task["note"],
                "metrics": metrics,
            }
        )
        print(f"{task['name']}: macro F1 {metrics['f1_macro']:.3f} on {len(frame)} texts")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": (
            "Shipped v1 artifacts replayed on external text. One row per unique text; texts with "
            "more than one label are dropped and counted. Intervals are 95% percentile bootstraps "
            "over texts (500 resamples), valid here because these rows are independent. The ticket "
            "set is synthetic: it is a template test, not a real-world test."
        ),
        "tasks": results,
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "external_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORTS / "external_eval.md").write_text(_render(report), encoding="utf-8")


def _render(report: dict) -> str:
    lines = [
        "# External evaluation",
        "",
        f"Generated: {report['generated_at']}",
        "",
        report["method"],
        "",
        "| Task | Texts scored | Accuracy | Macro F1 [95% CI] | Mean confidence |",
        "|---|---:|---:|---|---:|",
    ]
    for task in report["tasks"]:
        metrics = task["metrics"]
        low, high = metrics["ci_95"]["macro_f1"]
        lines.append(
            f"| {task['name']} | {task['texts_scored']:,} | {metrics['accuracy']:.3f} | "
            f"{metrics['f1_macro']:.3f} [{low:.3f}, {high:.3f}] | {metrics['mean_confidence']:.3f} |"
        )
    for task in report["tasks"]:
        metrics = task["metrics"]
        lines += [
            "",
            f"## {task['name']}",
            "",
            f"- {task['note']}",
            f"- Rows loaded {task['rows_loaded']:,}, labelled {task['rows_labelled']:,}, "
            f"unique texts {task['unique_texts']:,}, dropped for conflicting labels "
            f"{task['texts_with_conflicting_labels']:,}, scored {task['texts_scored']:,}.",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---|---|---:|---:|",
        ]
        for label, stats in metrics["per_class"].items():
            bounds = metrics["ci_95"]["per_class"].get(label, {})
            f1_low, f1_high = bounds.get("f1", [None, None])
            interval = (
                f"{stats['f1']:.3f} [{f1_low:.3f}, {f1_high:.3f}]"
                if f1_low is not None
                else f"{stats['f1']:.3f}"
            )
            lines.append(
                f"| {label} | {stats['precision']:.3f} | {stats['recall']:.3f} | {interval} | "
                f"{stats['support']} |"
            )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
