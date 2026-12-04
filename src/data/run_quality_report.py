"""Write reports/data_quality.json and reports/data_quality.md.

    python src/data/run_quality_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.validation import DATA, build_quality_report, render_markdown  # noqa: E402


def main() -> None:
    frame = pd.read_csv(DATA)
    report = build_quality_report(frame, DATA)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "data_quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports / "data_quality.md").write_text(render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "rows": report["rows"],
                "errors": report["summary"]["errors"],
                "warnings": report["summary"]["warnings"],
                "unique_texts": report["duplicates"]["unique_texts"],
                "near_duplicate_clusters": report["duplicates"]["near_duplicates"]["clusters"],
                "priority_conflicts": report["label_conflicts"]["priority"]["conflicting_texts"],
                "written": ["reports/data_quality.json", "reports/data_quality.md"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
