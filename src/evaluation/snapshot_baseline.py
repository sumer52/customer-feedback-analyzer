"""Freeze the shipped v1 numbers and artifact hashes into reports/baseline_v1.json.

    python src/evaluation/snapshot_baseline.py

Read-only: it never modifies a model or a report other than writing the snapshot.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    metrics = json.loads((REPORTS / "model_metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((REPORTS / "data_summary.json").read_text(encoding="utf-8"))
    baseline = {
        "label": "v1.0-baseline",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "note": "Frozen record of the shipped artifacts. v1 grouping was exact-text only; "
        "see reports/eval_v2.json for the near-duplicate-aware re-measurement.",
        "data": {
            "file": "data/customer_feedback.csv",
            "sha256": summary["sha256"],
            "rows": summary["rows"],
            "unique_texts": summary["quality"]["unique_feedback_texts"],
        },
        "split": metrics["split"],
        "metrics": {
            name: {
                key: metrics[name][key]
                for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")
            }
            for name in ("sentiment", "complaint_type", "priority", "priority_context", "priority_ann")
        },
        "artifacts": {
            path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in sorted(MODELS.iterdir())
            if path.is_file()
        },
    }
    (REPORTS / "baseline_v1.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    print(json.dumps({"written": "reports/baseline_v1.json", "metrics": baseline["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
