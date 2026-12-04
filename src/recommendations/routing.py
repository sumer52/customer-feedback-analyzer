"""Transparent, rule-based routing. These are business rules, not model outputs.

The UI and API label these values as suggestions derived from the predicted
complaint category and priority, so nobody mistakes them for learned predictions.
"""
from __future__ import annotations

ROUTING = {
    "Billing": "Billing Operations",
    "Customer Service": "Customer Support",
    "Delivery": "Logistics",
    "Packaging": "Fulfilment",
    "Pricing": "Commercial / Pricing",
    "Product Quality": "Quality Assurance",
    "Returns & Refunds": "Returns Desk",
    "Technical Issue": "Engineering",
}

SLA_HOURS = {"High": 4, "Medium": 24, "Low": 72}

DEFAULT_TEAM = "Customer Support"
DEFAULT_SLA_HOURS = 24


def route(complaint_type: str, priority: str) -> dict:
    """Map a predicted category and priority to a suggested team and SLA target."""
    team = ROUTING.get(str(complaint_type), DEFAULT_TEAM)
    sla = SLA_HOURS.get(str(priority), DEFAULT_SLA_HOURS)
    rules = [f"complaint_type={complaint_type} -> {team}", f"priority={priority} -> {sla}h"]
    if team == "Engineering" and str(priority) == "High":
        rules.append("Technical Issue + High -> page on-call engineer")
        sla = min(sla, 2)
    return {
        "team": team,
        "sla_hours": sla,
        "basis": "rule",
        "rules_applied": rules,
    }


def as_suggestion(route_result: dict) -> str:
    return (
        f"Suggested team: {route_result['team']} · target response {route_result['sla_hours']}h "
        f"(rule-based, not a model prediction)"
    )
