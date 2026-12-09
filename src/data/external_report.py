"""Inspect the external Kaggle datasets and write a provenance + quality report.

    python src/data/external_report.py            # report on downloaded files
    python src/data/external_report.py --download # fetch first, then report

Writes `reports/external_datasets.json` and `reports/external_datasets.md`. No raw
text is written: the report holds counts, distributions and a file hash only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import external_sources  # noqa: E402

REPORTS = ROOT / "reports"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _label_conflicts(frame: pd.DataFrame, column: str) -> dict:
    """Texts that appear with more than one label."""
    subset = frame.dropna(subset=[column])
    grouped = subset.groupby("text")[column].nunique()
    conflicting = grouped[grouped > 1]
    return {
        "texts_with_more_than_one_label": int(len(conflicting)),
        "unique_labelled_texts": int(len(grouped)),
        "share": round(len(conflicting) / len(grouped), 4) if len(grouped) else 0.0,
    }


def _placeholder_share(frame: pd.DataFrame) -> float:
    """Share of texts that still hold an unfilled generator token such as {product_purchased}."""
    if not len(frame):
        return 0.0
    return round(float(frame["text"].str.contains(r"\{[a-z_]+\}", regex=True).mean()), 4)


def inspect(key: str) -> dict:
    spec = external_sources.SPECS[key]
    entry = {
        "key": key,
        "title": spec["title"],
        "url": spec["url"],
        "slug": spec["slug"],
        "license": spec["license"],
        "dataset_updated": spec["updated"],
        "tasks": spec["tasks"],
        "note": spec.get("note"),
        "provenance": spec.get("provenance"),
        "provenance_note": spec.get("provenance_note"),
        "label_source": _label_source(key),
    }
    if not external_sources.is_available(key):
        entry.update({"status": "not_downloaded", "rows": None})
        return entry

    frame = external_sources.load(key)
    path = external_sources.local_file(key)
    entry.update(
        {
            "status": "downloaded",
            "file": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
            "rows": int(len(frame)),
            "unique_texts": int(frame["text"].nunique()),
            "duplicate_text_share": round(1 - frame["text"].nunique() / len(frame), 4)
            if len(frame)
            else 0.0,
            "mean_characters": round(float(frame["text"].str.len().mean()), 1) if len(frame) else 0.0,
            "pii_columns_dropped": external_sources.PII_COLUMNS.get(key, []),
        }
    )
    for column in ("sentiment", "complaint_type", "priority"):
        if column not in frame.columns:
            continue
        labelled = frame[column].notna()
        entry[f"{column}_distribution"] = (
            frame.loc[labelled, column].value_counts().to_dict() if labelled.any() else {}
        )
        entry[f"{column}_labelled_share"] = round(float(labelled.mean()), 4)
        entry[f"{column}_conflicts"] = _label_conflicts(frame, column)
    if key == "tickets":
        entry["template_placeholder_share"] = _placeholder_share(frame)
        entry["complaint_unmapped_types"] = external_sources.COMPLAINT_UNMAPPED
        entry["priority_mapping"] = external_sources.PRIORITY_MAP
    return entry


def _label_source(key: str) -> str:
    if key == "tickets":
        return "Ticket Type and Ticket Priority columns, as published by the dataset author"
    if key == "flipkart":
        return "Sentiment column, as published by the dataset author (not independently verified)"
    if key == "clothing":
        return (
            "derived heuristic: Rating >= 4 Positive, 3 Neutral, <= 2 Negative. "
            "This is not a human sentiment annotation."
        )
    return "none"


def render_markdown(report: dict) -> str:
    lines = [
        "# External datasets",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "Used only to test the shipped models on language from another domain. Downloads go to",
        "`data/external/raw/` and are not committed.",
        "",
        "| Dataset | Licence | Provenance | Status | Rows | Unique texts | Duplicate share |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for entry in report["datasets"]:
        rows = f"{entry['rows']:,}" if entry.get("rows") is not None else "—"
        unique = f"{entry['unique_texts']:,}" if entry.get("unique_texts") else "—"
        duplicate = f"{entry['duplicate_text_share']:.1%}" if entry.get("duplicate_text_share") is not None else "—"
        lines.append(
            f"| [{entry['title']}]({entry['url']}) | {entry['license']} | "
            f"{entry.get('provenance') or 'not stated'} | {entry['status']} | "
            f"{rows} | {unique} | {duplicate} |"
        )
    for entry in report["datasets"]:
        lines += ["", f"## {entry['title']}", ""]
        if entry.get("note"):
            lines.append(f"- Note: {entry['note']}")
        lines.append(f"- Provenance: {entry.get('provenance') or 'not stated'}")
        if entry.get("provenance_note"):
            lines.append(f"- Provenance check: {entry['provenance_note']}")
        if entry.get("template_placeholder_share") is not None:
            lines.append(
                "- Texts that keep an unfilled template token, measured in the file: "
                f"{entry['template_placeholder_share']:.1%}"
            )
        lines.append(f"- Label source: {entry['label_source']}")
        if entry.get("pii_columns_dropped"):
            lines.append(f"- Dropped before any use: {', '.join(entry['pii_columns_dropped'])}")
        if entry.get("sha256"):
            lines.append(f"- SHA-256: `{entry['sha256']}`")
        for column in ("sentiment", "complaint_type", "priority"):
            distribution = entry.get(f"{column}_distribution")
            if not distribution:
                continue
            share = entry.get(f"{column}_labelled_share")
            conflicts = entry.get(f"{column}_conflicts", {})
            lines.append(
                f"- {column}: {distribution} (labelled share {share:.1%}; texts with more than "
                f"one label {conflicts.get('texts_with_more_than_one_label', 0)})"
            )
        if entry.get("complaint_unmapped_types"):
            lines.append(
                "- Complaint types excluded as unmappable: "
                + ", ".join(entry["complaint_unmapped_types"])
            )
        if entry.get("priority_mapping"):
            lines.append(f"- Priority map: {entry['priority_mapping']}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the external Kaggle datasets")
    parser.add_argument("--download", action="store_true", help="download missing datasets first")
    args = parser.parse_args()

    if args.download:
        for key in external_sources.SPECS:
            spec = external_sources.SPECS[key]
            if spec["status"] != "downloaded":
                print(f"skip {key}: {spec.get('note', 'marked not downloaded')}")
                continue
            path = external_sources.download(key)
            print(f"ready {key}: {path.relative_to(ROOT)}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets": [inspect(key) for key in external_sources.SPECS],
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "external_datasets.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORTS / "external_datasets.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({entry["key"]: entry["status"] for entry in report["datasets"]}))


if __name__ == "__main__":
    main()
