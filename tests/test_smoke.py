from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.inference import artifacts_info, load_artifacts  # noqa: E402


def test_all_shipped_artifacts_load():
    artifacts = load_artifacts()
    assert set(artifacts.models) == {
        "sentiment",
        "complaint_type",
        "priority_text",
        "priority_context",
        "priority_ann",
    }
    assert artifacts.classes["priority_ann"] == ["High", "Low", "Medium"]


def test_artifacts_info_lists_model_files():
    info = artifacts_info()
    assert "priority_ann.keras" in info["artifacts"]
    assert info["artifacts"]["priority_ann.keras"]["bytes"] > 0


def test_reports_parse_and_preserve_v1():
    for name in ("model_metrics.json", "data_summary.json", "eval_v2.json", "nlp_benchmark_v2.json"):
        report = json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))
        assert isinstance(report, dict)


def test_v2_split_has_no_pairs_at_threshold():
    report = json.loads((ROOT / "reports" / "eval_v2.json").read_text(encoding="utf-8"))
    assert report["leakage_check"]["share_above_0_90"] == 0.0
    assert report["split"]["test_rows"] > 0
