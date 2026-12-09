"""Model performance: metrics loaded from the evaluation reports, never typed in by hand."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.theme import callout, heatmap, page_header, section  # noqa: E402

REPORTS = ROOT / "reports"


@st.cache_data
def report(name: str) -> dict | None:
    path = REPORTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


page_header(
    "Model performance",
    "Measured results on the near-duplicate-aware split, plus the comparison that justifies the "
    "current model choice.",
    eyebrow="Insights",
)

v2 = report("eval_v2.json")
benchmark = report("nlp_benchmark_v2.json")
baseline = report("baseline_v1.json")

if not v2:
    st.warning("No evaluation report found. Run `python src/evaluation/run_eval_v2.py`.")
    st.stop()

section("Evaluation split")
split = v2["split"]
leak = v2["leakage_check"]
columns = st.columns(4)
columns[0].metric("Unique texts", f"{split['unique_texts']:,}")
columns[1].metric("Clusters", split["clusters"])
columns[2].metric("Test rows", f"{split['test_rows']:,}")
columns[3].metric("Pairs ≥ 0.90", f"{leak['share_above_0_90']:.0%}")
callout(
    f"Residual similarity remains high: <strong>{leak['share_above_0_80']:.1%}</strong> of held-out "
    f"texts still have a training neighbour ≥ 0.80 (median {leak['median']:.3f}). The holdout measures "
    "template recovery, not paraphrase understanding — see the probe below.",
    tone="warn",
)

def _interval(point: float, bounds: list | None) -> str:
    """`0.477 [0.463, 0.491]`, or the point alone when no interval exists."""
    if not bounds or any(bound is None for bound in bounds):
        return f"{point:.3f}"
    return f"{point:.3f} [{bounds[0]:.3f}, {bounds[1]:.3f}]"


def _ci_text(bounds: list | None) -> str:
    """`[0.463, 0.491]`, or an em dash when the interval is missing."""
    if not bounds or any(bound is None for bound in bounds):
        return "—"
    return f"[{bounds[0]:.3f}, {bounds[1]:.3f}]"


section("Scores on the v2 holdout")
rows = [
    {
        "Model": name,
        "Accuracy": round(metrics["accuracy"], 3),
        "Macro F1 [95% CI]": _interval(
            metrics["f1_macro"], (metrics.get("ci_95") or {}).get("macro_f1")
        ),
        "ECE": round(metrics["ece_10_bins"], 3),
        "Brier": round(metrics["brier"], 3),
        "Rows": metrics["support"],
    }
    for name, metrics in v2["models"].items()
]
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
interval_meta = v2.get("confidence_interval")
if interval_meta:
    st.caption(
        f"Intervals: {interval_meta['method']}, {interval_meta['resamples']} resamples, seed "
        f"{interval_meta['seed']}. The resampling unit is the near-duplicate text cluster "
        f"({interval_meta['test_groups']} clusters), not the row, because rows repeat 2,154 template "
        "texts. A row bootstrap would give narrower, misleading intervals. A zero-width interval "
        "means no error occurred in these clusters, not that the model cannot fail on new wording — "
        "the probe below is that check."
    )
else:
    st.caption("No confidence intervals in this report. Re-run `python src/evaluation/run_eval_v2.py`.")

if baseline:
    section("v1 vs v2 (same frozen artifacts, different split)")
    mapping = {
        "sentiment": "sentiment",
        "complaint_type": "complaint_type",
        "priority_text": "priority",
        "priority_context": "priority_context",
        "priority_ann": "priority_ann",
    }
    comparison = pd.DataFrame(
        [
            {
                "Model": name,
                "v1 accuracy": round(baseline["metrics"][old]["accuracy"], 3),
                "v2 accuracy": round(v2["models"][name]["accuracy"], 3),
                "v1 macro F1": round(baseline["metrics"][old]["f1_macro"], 3),
                "v2 macro F1": round(v2["models"][name]["f1_macro"], 3),
            }
            for name, old in mapping.items()
        ]
    )
    st.dataframe(comparison, width="stretch", hide_index=True)

section("Per class and confusion matrices")
tabs = st.tabs(list(v2["models"].keys()))
for tab, (name, metrics) in zip(tabs, v2["models"].items()):
    with tab:
        ci = (metrics.get("ci_95") or {}).get("per_class", {})
        per_class = pd.DataFrame(
            [
                {
                    "Class": label,
                    "Support": stats["support"],
                    "Precision": round(stats["precision"], 3),
                    "Precision 95% CI": _ci_text(ci.get(label, {}).get("precision")),
                    "Recall": round(stats["recall"], 3),
                    "Recall 95% CI": _ci_text(ci.get(label, {}).get("recall")),
                    "F1": round(stats["f1"], 3),
                    "F1 95% CI": _ci_text(ci.get(label, {}).get("f1")),
                }
                for label, stats in metrics["per_class"].items()
            ]
        )
        left, right = st.columns([1, 1.2])
        left.dataframe(per_class, width="stretch", hide_index=True)
        matrix = pd.DataFrame(
            metrics["confusion_matrix"], index=metrics["labels"], columns=metrics["labels"]
        )
        with right:
            st.caption("Confusion matrix (rows = actual)")
            heatmap(matrix, index_name="actual")

section("Priority ceiling and review trade-off")
ceiling = v2["ceiling"]["priority"]
st.markdown(
    f"Oracle majority-per-text ceiling: **accuracy {ceiling['accuracy']:.3f} · macro F1 "
    f"{ceiling['f1_macro']:.3f}**. The best shipped priority model reaches "
    f"**{max(v2['models'][name]['f1_macro'] for name in ('priority_text', 'priority_context', 'priority_ann')):.3f}**."
)
coverage = pd.DataFrame(v2["review_threshold"]["coverage"])
coverage["accuracy_flagged"] = coverage["accuracy_flagged"].round(3)
coverage["accuracy_kept"] = coverage["accuracy_kept"].round(3)
st.dataframe(coverage, width="stretch", hide_index=True)
st.caption(
    f"Threshold {v2['review_threshold']['threshold']:.3f} flags "
    f"{v2['review_threshold']['flagged_share_at_threshold']:.0%} of the holdout. "
    "Tuning for higher coverage moves more errors into the human queue."
)

if benchmark:
    section("Candidate benchmark (clean: trained on v2 train rows only)")
    for target, models in benchmark["candidates"].items():
        st.markdown(f"**{target}**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Candidate": name,
                        "Macro F1": round(metrics["f1_macro"], 3),
                        "Accuracy": round(metrics["accuracy"], 3),
                        "Latency ms/row": metrics["latency_ms_per_record"],
                        "Artifact KB": metrics["artifact_kb"],
                    }
                    for name, metrics in models.items()
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    st.markdown("**Priority ablations**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Model": name,
                    "Features": metrics["features"],
                    "Macro F1": round(metrics["f1_macro"], 3),
                    "High recall": None if metrics["high_priority_recall"] is None
                    else round(metrics["high_priority_recall"], 3),
                    "Latency ms/row": metrics["latency_ms_per_row"]
                    if "latency_ms_per_row" in metrics
                    else metrics["latency_ms_per_record"],
                }
                for name, metrics in benchmark["priority_ablations"].items()
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    section("Paraphrase probe (out-of-template)")
    probe = benchmark["paraphrase_probe"]["models"]
    st.dataframe(
        pd.DataFrame(
            [{"Model": name, "Accuracy": round(value["accuracy"], 3)} for name, value in probe.items()]
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(benchmark["paraphrase_probe"]["note"])

    skipped = benchmark.get("transformer_candidates", [])
    if skipped:
        with st.expander("Transformer candidates: not evaluated"):
            st.dataframe(pd.DataFrame(skipped), width="stretch", hide_index=True)

external = report("external_eval.json")
if external:
    section("External domain check (Kaggle datasets)")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Task": task["name"],
                    "Texts scored": task["texts_scored"],
                    "Accuracy": round(task["metrics"]["accuracy"], 3),
                    "Macro F1 [95% CI]": _interval(
                        task["metrics"]["f1_macro"],
                        (task["metrics"].get("ci_95") or {}).get("macro_f1"),
                    ),
                    "Mean confidence": round(task["metrics"]["mean_confidence"], 3),
                }
                for task in external["tasks"]
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Shipped models replayed on other domains. Each text is scored once and texts with "
        "conflicting labels are dropped. Sentiment for the clothing reviews comes from a rating "
        "heuristic, not a human label. Low scores here measure domain shift; nothing was retrained "
        "on this data. Source and licence: Dataset information below."
    )
    with st.expander("Per-class external results"):
        for task in external["tasks"]:
            st.markdown(f"**{task['name']}** — {task['note']}")
            metrics = task["metrics"]
            ci = (metrics.get("ci_95") or {}).get("per_class", {})
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Class": label,
                            "Precision": round(stats["precision"], 3),
                            "Recall": round(stats["recall"], 3),
                            "F1 [95% CI]": _interval(stats["f1"], ci.get(label, {}).get("f1")),
                            "Support": stats["support"],
                        }
                        for label, stats in metrics["per_class"].items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

external_sources = report("external_datasets.json")
if external_sources:
    section("Dataset information (external)")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Dataset": entry["title"],
                    "Licence": entry["license"],
                    "Provenance": entry.get("provenance") or "not stated",
                    "Status": entry["status"],
                    "Rows": entry.get("rows"),
                    "Unique texts": entry.get("unique_texts"),
                    "Label source": entry.get("label_source"),
                }
                for entry in external_sources["datasets"]
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Downloads stay in data/external/ and are not committed. The ticket set is synthetic: every "
        "text keeps its generator placeholder, so it tests templates, not real tickets. The Twitter "
        "set has no labels and is not downloaded; see docs/KAGGLE_DATASETS.md."
    )

section("Known limitations")
st.markdown(
    "- Priority is label-noise dominated (97.2% of texts multi-labelled); the ceiling is ~0.53 macro F1.\n"
    "- Sentiment and complaint scores reflect template memorisation; the probe shows ~50% sentiment accuracy.\n"
    "- No SHAP: explanations are linear coefficients only, and only for the linear models.\n"
    "- The v2 holdout still shares paraphrase families with training text.\n"
    "- Calibration was measured on a template-saturated holdout, not on production wording."
)
