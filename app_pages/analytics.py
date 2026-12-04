"""Dataset and model-quality analytics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORTS = ROOT / "reports"


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "customer_feedback.csv")


@st.cache_data
def load_report(name: str) -> dict | None:
    path = REPORTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


st.title("Analytics")
st.caption("Label structure in the supplied dataset and measured model quality on the v2 holdout.")

frame = load_data()
v2 = load_report("eval_v2.json")
benchmark = load_report("nlp_benchmark_v2.json")

overview = st.columns(4)
overview[0].metric("Records", f"{len(frame):,}")
overview[1].metric("Unique texts", f"{frame['feedback_text'].nunique():,}")
overview[2].metric("Text repetition", f"{1 - frame['feedback_text'].nunique() / len(frame):.1%}")
overview[3].metric(
    "Texts with >1 priority label",
    f"{v2['priority_label_structure']['multi_label_share']:.1%}" if v2 else "n/a",
)

left, right = st.columns(2)
with left:
    st.subheader("Priority distribution")
    st.bar_chart(frame["priority"].value_counts().reindex(["Low", "Medium", "High"]))
    st.subheader("Sentiment distribution")
    st.bar_chart(frame["sentiment"].value_counts())
with right:
    st.subheader("Complaint categories")
    st.bar_chart(frame["complaint_type"].value_counts())
    st.subheader("Sentiment by complaint category")
    st.bar_chart(pd.crosstab(frame["complaint_type"], frame["sentiment"]))

if v2:
    st.divider()
    st.subheader("Measured quality — v1 split vs v2 cluster-grouped split")
    rows = []
    mapping = {
        "sentiment": "sentiment",
        "complaint_type": "complaint_type",
        "priority_text": "priority",
        "priority_context": "priority_context",
        "priority_ann": "priority_ann",
    }
    for name, old_name in mapping.items():
        old = v2["old_split_reference"]["metrics"][old_name]
        new = v2["models"][name]
        rows.append(
            {
                "Model": name,
                "v1 accuracy": round(old["accuracy"], 3),
                "v2 accuracy": round(new["accuracy"], 3),
                "v1 macro F1": round(old["f1_macro"], 3),
                "v2 macro F1": round(new["f1_macro"], 3),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Priority has a hard ceiling on this dataset")
    ceiling = v2["ceiling"]["priority"]
    st.write(
        f"Oracle majority-per-text ceiling: **accuracy {ceiling['accuracy']:.3f}, macro F1 "
        f"{ceiling['f1_macro']:.3f}**. Best shipped priority model: **{max(v2['models'][name]['f1_macro'] for name in ('priority_text', 'priority_context', 'priority_ann')):.3f}** "
        "macro F1. The remaining gap is irreducible label noise, not model capacity."
    )

    st.subheader("Near-duplicate leakage check on the v2 split")
    leak = v2["leakage_check"]
    st.write(
        f"Test texts with a train neighbour ≥ 0.90 cosine: **{leak['share_above_0_90']:.1%}** (by construction). "
        f"Still ≥ 0.80: **{leak['share_above_0_80']:.1%}**, median best neighbour {leak['median']:.3f}. "
        "The holdout therefore remains template-saturated; the paraphrase probe is the honest generalization signal."
    )

if benchmark:
    st.divider()
    st.subheader("Paraphrase probe (16 author-written, out-of-template sentences)")
    probe = benchmark["paraphrase_probe"]["models"]
    st.dataframe(
        pd.DataFrame(
            [
                {"Model": name, "Accuracy": round(value["accuracy"], 3)}
                for name, value in probe.items()
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "These sentences were written independently of the dataset templates. Low accuracy here means the "
        "held-out score reflects template memorisation, not language understanding."
    )
