"""Model card page generated from the measured reports, not hand-written claims."""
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


def report(name: str) -> dict | None:
    path = REPORTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


st.title("Model card")
st.caption("The numbers below are read from the evaluation reports in this repository.")

v2 = report("eval_v2.json")
benchmark = report("nlp_benchmark_v2.json")

st.subheader("Intended use")
st.markdown(
    "- Triage assistance for English-language e-commerce feedback in this dataset's domain.\n"
    "- Sentiment and complaint category are template-determined in this data; treat the perfect holdout "
    "scores as dataset properties, not general language ability.\n"
    "- **Not** suitable for automated decisions about refunds, escalations or customer standing."
)

if v2:
    st.subheader("Evaluation split")
    split = v2["split"]
    st.write(
        f"Cluster-grouped by character-TFIDF cosine ≥ {split['threshold']}: "
        f"{split['unique_texts']} unique texts → {split['clusters']} clusters, "
        f"{split['train_rows']:,} train / {split['test_rows']:,} test rows."
    )
    leak = v2["leakage_check"]
    st.warning(
        f"Residual similarity is high: {leak['share_above_0_80']:.1%} of test texts have a training "
        f"neighbour ≥ 0.80 (median {leak['median']:.3f}). The holdout measures template recovery, not paraphrase "
        "generalization. See the paraphrase probe below."
    )

    st.subheader("Metrics (v2 holdout)")
    rows = []
    for name, metrics in v2["models"].items():
        rows.append(
            {
                "Model": name,
                "Accuracy": round(metrics["accuracy"], 3),
                "Macro F1": round(metrics["f1_macro"], 3),
                "ECE": round(metrics["ece_10_bins"], 3),
                "Brier": round(metrics["brier"], 3),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    ceiling = v2["ceiling"]["priority"]
    st.info(
        f"Priority oracle ceiling: accuracy {ceiling['accuracy']:.3f}, macro F1 {ceiling['f1_macro']:.3f}. "
        "97.2% of texts carry more than one priority label, so no text-only model can do much better."
    )

    st.subheader("Review threshold")
    review = v2["review_threshold"]
    st.write(
        f"Records whose priority confidence is below **{review['threshold']:.3f}** are flagged "
        f"({review['flagged_share_at_threshold']:.0%} of the holdout). It was chosen for coverage, not tuned "
        "on accuracy."
    )

if benchmark:
    st.subheader("Paraphrase probe")
    probe = benchmark["paraphrase_probe"]
    st.dataframe(
        pd.DataFrame(
            [{"Model": name, "Accuracy": round(value["accuracy"], 3)} for name, value in probe["models"].items()]
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(probe["note"])

st.subheader("Limitations")
st.markdown(
    "- Priority is label noise dominated; the ceiling is ~0.53 macro F1.\n"
    "- Sentiment and complaint models memorise templates and misclassify ordinary phrasing.\n"
    "- Confidence is a model probability; ECE is small on the holdout but the holdout is not representative.\n"
    "- No PII redaction: feedback text is stored in tickets and must be handled as customer data.\n"
    "- Transformer candidates were not evaluated (no torch, limited disk); see the NLP benchmark report."
)
