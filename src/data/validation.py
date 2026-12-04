"""Dataset validation and quality profiling (Phase 1).

Reports contain counts, distributions and *hashed* text identifiers only. Raw
feedback text is never written to a report, so sharing `reports/data_quality.md`
does not leak customer wording.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "customer_feedback.csv"

REQUIRED_COLUMNS = {
    "feedback_id": "int-like identifier",
    "feedback_text": "text",
    "sentiment": "label",
    "complaint_type": "label",
    "priority": "label",
    "channel": "category",
    "customer_type": "category",
    "order_value": "numeric",
    "days_as_customer": "numeric",
}

ALLOWED_LABELS = {
    "sentiment": {"Negative", "Neutral", "Positive"},
    "complaint_type": {
        "Billing",
        "Customer Service",
        "Delivery",
        "Packaging",
        "Pricing",
        "Product Quality",
        "Returns & Refunds",
        "Technical Issue",
    },
    "priority": {"Low", "Medium", "High"},
}

ALLOWED_CATEGORIES = {
    "channel": {"Email", "In-Store", "Mobile App", "Phone", "Website"},
    "customer_type": {"Loyal", "New", "Returning"},
}

_WHITESPACE = re.compile(r"\s+")
_PUNCT = re.compile(r"[^a-z0-9 ]+")


def normalise_text(value: str) -> str:
    """Lowercase, strip accents/punctuation and collapse whitespace."""
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = _PUNCT.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def text_fingerprint(value: str) -> str:
    """Stable, non-reversible identifier used in reports instead of raw text."""
    return hashlib.sha256(normalise_text(value).encode("utf-8")).hexdigest()[:12]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_dataset(frame: pd.DataFrame) -> list[dict]:
    """Run schema, type, range, category and identifier checks.

    Returns a list of findings, each with id, severity, detail and count.
    """
    findings: list[dict] = []

    def add(check_id: str, severity: str, detail: str, count: int) -> None:
        findings.append({"check": check_id, "severity": severity, "detail": detail, "count": int(count)})

    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    add("missing_columns", "error" if missing else "ok", f"missing={missing}", len(missing))

    extra = sorted(set(frame.columns) - set(REQUIRED_COLUMNS))
    add("unexpected_columns", "info" if extra else "ok", f"extra={extra}", len(extra))

    if missing:
        return findings

    nulls = int(frame.isna().sum().sum())
    add("null_cells", "error" if nulls else "ok", "cells with missing values", nulls)

    duplicate_ids = int(frame["feedback_id"].duplicated().sum())
    add("duplicate_ids", "error" if duplicate_ids else "ok", "duplicated feedback_id values", duplicate_ids)

    texts = frame["feedback_text"].astype(str)
    empty = int((texts.str.strip() == "").sum())
    add("empty_text", "error" if empty else "ok", "blank feedback_text rows", empty)

    too_short = int((texts.str.strip().str.len() < 3).sum())
    add("very_short_text", "warning" if too_short else "ok", "texts shorter than 3 characters", too_short)

    for target, allowed in ALLOWED_LABELS.items():
        values = set(frame[target].astype(str).unique())
        invalid = sorted(values - allowed)
        add(
            f"invalid_labels_{target}",
            "error" if invalid else "ok",
            f"values outside {sorted(allowed)}: {invalid}",
            len(invalid),
        )

    for column, allowed in ALLOWED_CATEGORIES.items():
        values = set(frame[column].astype(str).unique())
        invalid = sorted(values - allowed)
        add(
            f"invalid_category_{column}",
            "error" if invalid else "ok",
            f"values outside {sorted(allowed)}: {invalid}",
            len(invalid),
        )

    for column in ("order_value", "days_as_customer"):
        numeric = pd.to_numeric(frame[column], errors="coerce")
        non_numeric = int(numeric.isna().sum())
        negatives = int((numeric < 0).sum())
        add(
            f"numeric_{column}",
            "error" if non_numeric or negatives else "ok",
            f"non_numeric={non_numeric}, negative={negatives}",
            non_numeric + negatives,
        )
    return findings


def duplicate_profile(frame: pd.DataFrame) -> dict:
    """Exact, normalised and near-duplicate repetition without exposing text."""
    raw = frame["feedback_text"].astype(str)
    normalised = raw.map(normalise_text)
    unique_raw = raw.nunique()
    unique_normalised = normalised.nunique()

    counts = normalised.value_counts()
    largest_share = float(counts.iloc[0] / len(frame)) if len(counts) else 0.0
    repeated_normalised = int((counts > 1).sum())
    rows_in_repeated = int(counts[counts > 1].sum())

    near = {"threshold": 0.90, "clusters": None, "largest_cluster_texts": None, "singleton_clusters": None}
    try:
        from src.evaluation.split import cluster_texts

        clusters = cluster_texts(list(dict.fromkeys(normalised.tolist())), threshold=0.90)
        sizes = [len(cluster) for cluster in clusters]
        near.update(
            {
                "clusters": len(clusters),
                "largest_cluster_texts": max(sizes) if sizes else 0,
                "singleton_clusters": sum(1 for size in sizes if size == 1),
            }
        )
    except Exception as exc:  # pragma: no cover - defensive
        near["error"] = type(exc).__name__

    return {
        "rows": int(len(frame)),
        "unique_texts": int(unique_raw),
        "row_repetition_ratio": round(1 - unique_raw / len(frame), 4),
        "unique_normalised_texts": int(unique_normalised),
        "normalised_repetition_ratio": round(1 - unique_normalised / len(frame), 4),
        "normalised_duplicate_groups": repeated_normalised,
        "rows_in_repeated_groups": rows_in_repeated,
        "largest_normalised_group_share": round(largest_share, 4),
        "near_duplicates": near,
    }


def label_conflicts(frame: pd.DataFrame) -> dict:
    """Texts carrying more than one label per target, reported without raw text.

    Conflicts are counted on normalised text, because punctuation-only variants carry
    the same wording; the exact-text count is reported next to it for transparency.
    """
    report = {}
    texts = frame["feedback_text"].astype(str)
    normalised = texts.map(normalise_text)
    for target in ("sentiment", "complaint_type", "priority"):
        grouped = frame.groupby(normalised)[target].nunique()
        exact_grouped = frame.groupby(texts)[target].nunique()
        conflicting = grouped[grouped > 1]
        hashes = [text_fingerprint(text) for text in conflicting.index[:5]]
        report[target] = {
            "grouping": "normalised",
            "unique_texts": int(len(grouped)),
            "conflicting_texts": int(len(conflicting)),
            "conflicting_share": round(float(len(conflicting) / len(grouped)), 4),
            "exact_conflicting_texts": int((exact_grouped > 1).sum()),
            "example_text_fingerprints": hashes,
            "note": "Fingerprints are SHA-256 prefixes of normalised text; raw text is not reported.",
        }
    return report


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def build_quality_report(frame: pd.DataFrame, source: Path = DATA) -> dict:
    findings = validate_dataset(frame)
    errors = [item for item in findings if item["severity"] == "error"]
    return {
        "source": _display_path(source),
        "sha256": file_sha256(source) if source.exists() else None,
        "rows": int(len(frame)),
        "columns": list(map(str, frame.columns)),
        "schema": REQUIRED_COLUMNS,
        "findings": findings,
        "summary": {
            "checks": len(findings),
            "errors": len(errors),
            "warnings": sum(1 for item in findings if item["severity"] == "warning"),
            "passed": len(errors) == 0,
        },
        "duplicates": duplicate_profile(frame),
        "label_conflicts": label_conflicts(frame),
        "class_distribution": {
            target: {str(k): int(v) for k, v in frame[target].astype(str).value_counts().items()}
            for target in ("sentiment", "complaint_type", "priority")
        },
        "category_distribution": {
            column: {str(k): int(v) for k, v in frame[column].astype(str).value_counts().items()}
            for column in ("channel", "customer_type")
        },
        "numeric_summary": {
            column: {
                "min": float(pd.to_numeric(frame[column], errors="coerce").min()),
                "median": float(pd.to_numeric(frame[column], errors="coerce").median()),
                "max": float(pd.to_numeric(frame[column], errors="coerce").max()),
            }
            for column in ("order_value", "days_as_customer")
        },
    }


def render_markdown(report: dict) -> str:
    dup = report["duplicates"]
    near = dup["near_duplicates"]
    lines = [
        "# Data quality report",
        "",
        f"Source: `{report['source']}` · SHA-256 `{report['sha256']}` · {report['rows']:,} rows",
        "",
        "Only counts, distributions and hashed text identifiers appear here. Raw feedback text is "
        "deliberately excluded so this report can be shared.",
        "",
        "## Checks",
        "",
        "| Check | Severity | Detail | Count |",
        "|---|---|---|---:|",
    ]
    for item in report["findings"]:
        lines.append(
            f"| {item['check']} | {item['severity']} | {item['detail']} | {item['count']} |"
        )

    lines += [
        "",
        f"**Errors:** {report['summary']['errors']} · "
        f"**Warnings:** {report['summary']['warnings']} · "
        f"**Passed:** {report['summary']['passed']}",
        "",
        "## Duplication",
        "",
        f"- Unique raw texts: {dup['unique_texts']:,} of {dup['rows']:,} rows "
        f"({dup['row_repetition_ratio']:.1%} row repetition).",
        f"- Unique normalised texts: {dup['unique_normalised_texts']:,} "
        f"({dup['normalised_repetition_ratio']:.1%} normalised repetition).",
        f"- Normalised duplicate groups: {dup['normalised_duplicate_groups']:,} "
        f"covering {dup['rows_in_repeated_groups']:,} rows; largest group is "
        f"{dup['largest_normalised_group_share']:.1%} of all rows.",
        f"- Near-duplicate clusters at cosine ≥ {near['threshold']}: {near['clusters']} "
        f"({near['singleton_clusters']} singletons, largest {near['largest_cluster_texts']} texts).",
        "",
        "## Label conflicts",
        "",
        "| Target | Texts with >1 label | Share |",
        "|---|---:|---:|",
    ]
    for target, info in report["label_conflicts"].items():
        lines.append(
            f"| {target} | {info['conflicting_texts']:,} | {info['conflicting_share']:.1%} |"
        )
    lines += [
        "",
        "Conflicting texts indicate label noise, not missing model capacity. Priority is the only "
        "target where this is material; example text fingerprints are included in the JSON report "
        f"({report['label_conflicts']['priority']['example_text_fingerprints']}).",
        "",
        "## Class distribution",
        "",
    ]
    for target, counts in report["class_distribution"].items():
        total = sum(counts.values())
        parts = ", ".join(f"{label} {count:,} ({count / total:.1%})" for label, count in counts.items())
        lines.append(f"- **{target}**: {parts}")
    lines += ["", "## Numeric context", ""]
    for column, stats in report["numeric_summary"].items():
        lines.append(
            f"- **{column}**: min {stats['min']:.2f}, median {stats['median']:.2f}, max {stats['max']:.2f}"
        )
    lines.append("")
    return "\n".join(lines)


def contradictions_by_pattern(frame: pd.DataFrame, target: str = "priority") -> list[dict]:
    """Count how often each label pair co-occurs inside one text (no raw text)."""
    pairs: Counter = Counter()
    for _, group in frame.groupby(frame["feedback_text"].astype(str))[target]:
        values = sorted(set(group.astype(str)))
        for i, left in enumerate(values):
            for right in values[i + 1:]:
                pairs[(left, right)] += 1
    return [
        {"pair": f"{left} / {right}", "texts": int(count)}
        for (left, right), count in pairs.most_common()
    ]


def constant_columns(frame: pd.DataFrame) -> list[str]:
    return [str(column) for column in frame.columns if np.unique(frame[column].astype(str)).size == 1]
