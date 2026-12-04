"""Overview: real dataset composition and live operational state."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import ticket_summary  # noqa: E402
from ui.theme import badge, callout, page_header, section  # noqa: E402


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "customer_feedback.csv")


@st.cache_data
def load_report(name: str) -> dict | None:
    path = ROOT / "reports" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


page_header(
    "Overview",
    "Composition of the supplied feedback dataset and the current state of the human review queue.",
    eyebrow="Customer Intelligence Platform",
)

frame = load_data()
tickets = ticket_summary()
quality = load_report("data_quality.json")
evaluation = load_report("eval_v2.json")

columns = st.columns(4)
columns[0].metric("Feedback records", f"{len(frame):,}")
columns[1].metric("Unique texts", f"{frame['feedback_text'].nunique():,}")
columns[2].metric("Open tickets", tickets["open"])
columns[3].metric("Flagged for review", tickets["open_needs_review"])

if quality:
    dup = quality["duplicates"]
    callout(
        f"<strong>{dup['row_repetition_ratio']:.1%} of rows repeat an existing text</strong> and "
        f"{quality['label_conflicts']['priority']['conflicting_share']:.1%} of texts carry more than one "
        "priority label. Priority is a noisy target on this dataset, which is why low-confidence "
        "records are queued for a person instead of being auto-actioned."
    )

section("Dataset composition")
left, right = st.columns(2)
with left:
    st.caption("Sentiment")
    st.bar_chart(frame["sentiment"].value_counts())
    st.caption("Priority")
    st.bar_chart(frame["priority"].value_counts().reindex(["Low", "Medium", "High"]))
    if quality:
        st.caption("Priority label conflicts per text")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Target": target,
                        "Texts with >1 label": info["conflicting_texts"],
                        "Share": f"{info['conflicting_share']:.1%}",
                    }
                    for target, info in quality["label_conflicts"].items()
                ]
            ),
            width="stretch",
            hide_index=True,
        )
with right:
    st.caption("Complaint category")
    st.bar_chart(frame["complaint_type"].value_counts())
    st.caption("Channel")
    st.bar_chart(frame["channel"].value_counts())

section("Operational state")
left, right = st.columns([1.1, 1])
with left:
    summary = pd.DataFrame(
        [
            {"Status": status.replace("_", " "), "Tickets": count}
            for status, count in tickets["by_status"].items()
        ]
    )
    st.dataframe(summary, width="stretch", hide_index=True)
    if tickets["by_priority"]:
        st.caption("Open queue by predicted priority")
        st.bar_chart(pd.Series(tickets["by_priority"], name="tickets"))
    else:
        st.info("No tickets yet. Analyze feedback and save it to build the review queue.")
with right:
    st.markdown("**Model status**")
    if evaluation:
        models = evaluation["models"]
        ceiling = evaluation["ceiling"]["priority"]
        best_priority = max(
            models[name]["f1_macro"] for name in ("priority_text", "priority_context", "priority_ann")
        )
        st.markdown(
            f"- Priority macro F1: **{best_priority:.3f}** against a **{ceiling['f1_macro']:.3f}** "
            "oracle ceiling\n"
            f"- Review threshold: **{evaluation['review_threshold']['threshold']:.3f}** "
            f"({evaluation['review_threshold']['flagged_share_at_threshold']:.0%} flagged)\n"
            f"- Resemblance to training text: **{evaluation['leakage_check']['share_above_0_80']:.0%}** "
            "of held-out texts still have a ≥ 0.80 neighbour"
        )
        st.markdown(
            badge("priority is noise-limited", "warn") + badge("sentiment is template-bound", "danger"),
            unsafe_allow_html=True,
        )
    else:
        st.info("Run `python src/evaluation/run_eval_v2.py` to generate evaluation metrics.")

section("What this dashboard is not")
st.markdown(
    "- The dataset has **no timestamps**, so no time trends or SLA history are shown. Nothing here is "
    "synthetic activity data.\n"
    "- Routing and SLA suggestions are **business rules**, not model predictions.\n"
    "- Confidence values are model probabilities; they are not calibrated guarantees on new wording."
)
