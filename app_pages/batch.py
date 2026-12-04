"""Bulk CSV: column mapping, row-level validation, bounded inference and export."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402
    MAX_BATCH_ROWS,
    MAX_TEXT_CHARS,
    add_ticket,
    analyze_frame,
    map_columns,
)
from ui.theme import callout, page_header, section  # noqa: E402

CONTEXT_FIELDS = ["channel", "customer_type", "order_value", "days_as_customer"]
CHUNK = 250

page_header(
    "Bulk CSV",
    "Map columns explicitly, see rejected rows before running, and export the scored batch.",
    eyebrow="Workspace",
)

uploaded = st.file_uploader("CSV file", type=["csv"])
if uploaded is None:
    callout(
        f"Required: a text column (feedback_text / feedback / text / message / comment). "
        f"Optional: {', '.join(CONTEXT_FIELDS)}. Limit {MAX_BATCH_ROWS} rows per run, "
        f"{MAX_TEXT_CHARS} characters per message."
    )
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as exc:
    st.error(f"Could not read the CSV: {exc}")
    st.stop()

if raw.empty:
    st.warning("The uploaded file has no rows.")
    st.stop()

section("Column mapping")
columns = list(map(str, raw.columns))
options = ["—"] + columns
mapping = {}
left, right = st.columns(2)
mapping["feedback_text"] = left.selectbox("Feedback text column (required)", options)
for index, field in enumerate(CONTEXT_FIELDS):
    target = right if index % 2 == 0 else left
    mapping[field] = target.selectbox(field.replace("_", " ").title(), options, index=0)

if mapping["feedback_text"] == "—":
    st.warning("Select the column that contains the feedback text.")
    st.stop()

try:
    frame = map_columns(raw, {key: value for key, value in mapping.items() if value != "—"})
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if frame.empty:
    st.warning("No non-empty feedback rows found after mapping.")
    st.stop()

if len(frame) > MAX_BATCH_ROWS:
    st.warning(f"Only the first {MAX_BATCH_ROWS} rows will be scored.")
    frame = frame.head(MAX_BATCH_ROWS).copy()

section("Row validation")
reasons: list[dict] = []
for position, row in frame.iterrows():
    text = str(row["feedback_text"])
    if not text.strip():
        reasons.append({"row": int(position) + 2, "issue": "empty feedback text"})
    elif len(text) > MAX_TEXT_CHARS:
        reasons.append({"row": int(position) + 2, "issue": f"text longer than {MAX_TEXT_CHARS} characters"})
    if "order_value" in frame.columns:
        value = pd.to_numeric(row.get("order_value"), errors="coerce")
        if pd.isna(value) and row.get("order_value") not in (None, ""):
            reasons.append({"row": int(position) + 2, "issue": "order_value is not numeric (using median)"})
        elif pd.notna(value) and value < 0:
            reasons.append({"row": int(position) + 2, "issue": "order_value is negative (using median)"})

if reasons:
    st.warning(f"{len(reasons)} row-level issue(s) detected. Flagged rows are scored with safe defaults.")
    st.dataframe(pd.DataFrame(reasons), width="stretch", hide_index=True)
else:
    st.success(f"{len(frame)} rows passed validation.")

section("Preview")
st.dataframe(frame.head(20), width="stretch", hide_index=True)

if not st.button(f"Score {len(frame)} rows", type="primary", width="stretch"):
    st.stop()

progress = st.progress(0.0, text="Scoring...")
chunks = []
for start in range(0, len(frame), CHUNK):
    chunk = frame.iloc[start:start + CHUNK]
    chunks.append(analyze_frame(chunk))
    progress.progress(min(1.0, (start + len(chunk)) / len(frame)), text=f"Scored {start + len(chunk)} of {len(frame)}")
progress.empty()
results = pd.concat(chunks, ignore_index=True)
st.session_state["batch_results"] = results

section("Results")
total = len(results)
flagged = int(results["needs_review"].sum())
columns = st.columns(4)
columns[0].metric("Rows scored", total)
columns[1].metric("Needs review", flagged, f"{flagged / total:.0%}" if total else None)
columns[2].metric("Top priority", results["priority"].value_counts().idxmax())
columns[3].metric("Top complaint", results["complaint_type"].value_counts().idxmax())

filters = st.columns(3)
priority_filter = filters[0].multiselect("Priority", sorted(results["priority"].unique()))
complaint_filter = filters[1].multiselect("Complaint type", sorted(results["complaint_type"].unique()))
only_review = filters[2].checkbox("Only flagged for review", value=False)

filtered = results
if priority_filter:
    filtered = filtered[filtered["priority"].isin(priority_filter)]
if complaint_filter:
    filtered = filtered[filtered["complaint_type"].isin(complaint_filter)]
if only_review:
    filtered = filtered[filtered["needs_review"]]

st.caption(f"Showing {len(filtered)} of {total} rows.")
display = filtered.drop(columns=["sentiment_probabilities", "complaint_type_probabilities", "priority_probabilities"], errors="ignore")
st.dataframe(display, width="stretch", hide_index=True)

delimiter = st.session_state.get("export_delimiter", ",")
st.download_button(
    f"Download {len(filtered)} scored rows (CSV)",
    filtered.to_csv(index=False, sep=delimiter).encode("utf-8"),
    file_name="feedback_analysis.csv",
    mime="text/csv",
    width="stretch",
)

if flagged:
    if st.button(f"Create tickets for {flagged} flagged row(s)", width="stretch"):
        created = 0
        for record in results[results["needs_review"]].to_dict("records"):
            add_ticket({**record, "feedback_text": str(record["feedback_text"])}, actor="streamlit-batch")
            created += 1
        st.success(f"Created {created} ticket(s) in the review queue.")
