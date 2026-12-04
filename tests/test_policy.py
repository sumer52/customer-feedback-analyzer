from __future__ import annotations

from src.inference.policy import ReviewPolicy, load_policy, review_decision

CLASSES = ["High", "Low", "Medium"]


def test_confident_unambiguous_prediction_is_not_flagged():
    decision = review_decision([0.05, 0.85, 0.10], CLASSES)
    assert decision["needs_review"] is False
    assert decision["review_reasons"] == []
    assert decision["priority_margin"] > 0.08


def test_low_confidence_and_margin_flag_the_record():
    decision = review_decision([0.35, 0.34, 0.31], CLASSES)
    assert decision["needs_review"] is True
    assert "low_confidence" in decision["review_reasons"]
    assert "ambiguous_margin" in decision["review_reasons"]


def test_high_priority_risk_flags_a_non_high_prediction():
    decision = review_decision([0.40, 0.45, 0.15], CLASSES)
    assert decision["needs_review"] is True
    assert "possible_high_priority" in decision["review_reasons"]
    assert decision["high_priority_probability"] == 0.40


def test_missing_context_is_only_a_reason_unless_enabled():
    default = review_decision([0.05, 0.85, 0.10], CLASSES, channel=None, customer_type=None)
    assert "missing_context" not in default["review_reasons"]

    strict = ReviewPolicy(flag_missing_context=True)
    flagged = review_decision(
        [0.05, 0.85, 0.10], CLASSES, channel=None, customer_type=None, policy=strict
    )
    assert "missing_context" in flagged["review_reasons"]
    assert flagged["needs_review"] is True


def test_policy_loads_measured_threshold_and_exposes_rules():
    policy = load_policy()
    assert 0.0 < policy.probability_threshold < 1.0
    assert policy.as_dict()["source"]
