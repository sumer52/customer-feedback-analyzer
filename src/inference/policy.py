"""Human-review policy: probability, class margin, high-priority risk, missing context.

Thresholds are configurable in `configs/review_policy.json`; the probability cut is
overridden by `FEEDBACK_REVIEW_THRESHOLD` and, when present, by the coverage-derived
value in `reports/eval_v2.json`. The policy decides *what to queue*, not whether a
prediction is correct.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from src.config import load_json

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
NOT_PROVIDED = "Not provided"

HIGH_PRIORITY = "High"


@dataclass(frozen=True)
class ReviewPolicy:
    probability_threshold: float = 0.4097
    margin_threshold: float = 0.08
    high_priority_risk_threshold: float = 0.35
    flag_missing_context: bool = False
    target_flagged_share: float = 0.20
    source: str = "configs/review_policy.json"

    def as_dict(self) -> dict:
        return {
            "probability_threshold": self.probability_threshold,
            "margin_threshold": self.margin_threshold,
            "high_priority_risk_threshold": self.high_priority_risk_threshold,
            "flag_missing_context": self.flag_missing_context,
            "target_flagged_share": self.target_flagged_share,
            "source": self.source,
        }


def _coverage_threshold() -> float | None:
    report = REPORTS / "eval_v2.json"
    try:
        value = json.loads(report.read_text(encoding="utf-8"))["review_threshold"]["threshold"]
        value = float(value)
        return value if 0.0 < value < 1.0 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_policy() -> ReviewPolicy:
    """Build the effective policy from config, measured report and environment."""
    raw = load_json("review_policy.json", {})
    policy = ReviewPolicy(
        probability_threshold=float(raw.get("probability_threshold", 0.4097)),
        margin_threshold=float(raw.get("margin_threshold", 0.08)),
        high_priority_risk_threshold=float(raw.get("high_priority_risk_threshold", 0.35)),
        flag_missing_context=bool(raw.get("flag_missing_context", False)),
        target_flagged_share=float(raw.get("target_flagged_share", 0.20)),
        source=str(raw.get("derived_from", "configs/review_policy.json")),
    )
    measured = _coverage_threshold()
    if measured is not None:
        policy = replace(policy, probability_threshold=measured, source="measured eval_v2 coverage")
    override = os.environ.get("FEEDBACK_REVIEW_THRESHOLD")
    if override:
        try:
            policy = replace(policy, probability_threshold=float(override), source="FEEDBACK_REVIEW_THRESHOLD")
        except ValueError:
            pass
    return policy


def review_decision(
    probabilities,
    classes,
    channel: str | None = None,
    customer_type: str | None = None,
    policy: ReviewPolicy | None = None,
) -> dict:
    """Return the review flag, its machine-readable reasons and uncertainty stats."""
    policy = policy or load_policy()
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    classes = [str(label) for label in classes]
    order = np.argsort(probabilities)[::-1]
    predicted = classes[int(order[0])]
    top = float(probabilities[int(order[0])])
    runner_up = float(probabilities[int(order[1])]) if len(order) > 1 else 0.0
    margin = top - runner_up
    high_probability = float(probabilities[classes.index(HIGH_PRIORITY)]) if HIGH_PRIORITY in classes else 0.0

    reasons: list[str] = []
    if top < policy.probability_threshold:
        reasons.append("low_confidence")
    if margin < policy.margin_threshold:
        reasons.append("ambiguous_margin")
    if predicted != HIGH_PRIORITY and high_probability >= policy.high_priority_risk_threshold:
        reasons.append("possible_high_priority")
    if policy.flag_missing_context and (
        (channel or NOT_PROVIDED) == NOT_PROVIDED
        or (customer_type or NOT_PROVIDED) == NOT_PROVIDED
    ):
        reasons.append("missing_context")

    return {
        "needs_review": bool(reasons),
        "review_reasons": reasons,
        "priority_margin": round(margin, 6),
        "high_priority_probability": round(high_probability, 6),
        "max_probability": round(top, 6),
        "policy": policy.as_dict(),
    }


def explain_policy() -> dict:
    """Human-readable policy description for the Settings page and API."""
    policy = load_policy()
    return {
        **policy.as_dict(),
        "rules": [
            f"Flag when priority probability < {policy.probability_threshold:.3f}.",
            f"Flag when the top-two probability margin < {policy.margin_threshold:.3f}.",
            f"Flag when High-priority probability >= {policy.high_priority_risk_threshold:.3f} but High is not predicted.",
            "Missing context is recorded as a reason"
            + (" and flags the record." if policy.flag_missing_context else " but does not flag on its own."),
        ],
    }
