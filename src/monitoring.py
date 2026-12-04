"""In-process operational metrics.

Deliberately privacy-aware: request paths, status codes, latencies and aggregate
prediction mix are counted; feedback text, query strings and headers never are.
Counters are per worker process and reset on restart, which is stated on the API.
"""
from __future__ import annotations

import statistics
import threading
from collections import Counter, deque

_LOCK = threading.Lock()
_REQUESTS = Counter()
_ERRORS = Counter()
_LATENCIES: deque[float] = deque(maxlen=1000)
_PRIORITY_MIX: Counter = Counter()
_REVIEW = {"total": 0, "flagged": 0}
_CONFIDENCE: deque[float] = deque(maxlen=1000)
_MARGIN: deque[float] = deque(maxlen=1000)


def record_request(path: str, status_code: int, duration_ms: float) -> None:
    bucket = path if path.startswith("/api/v1/") or path in {"/health", "/ready"} else "other"
    with _LOCK:
        _REQUESTS[bucket] += 1
        _LATENCIES.append(float(duration_ms))
        if status_code >= 400:
            _ERRORS[f"{status_code}"] += 1


def record_predictions(records: list[dict]) -> None:
    with _LOCK:
        for record in records:
            priority = record.get("priority")
            if priority is not None:
                _PRIORITY_MIX[str(priority)] += 1
            _REVIEW["total"] += 1
            if record.get("needs_review"):
                _REVIEW["flagged"] += 1
            confidence = record.get("priority_confidence")
            if isinstance(confidence, (int, float)):
                _CONFIDENCE.append(float(confidence))
            margin = record.get("priority_margin")
            if isinstance(margin, (int, float)):
                _MARGIN.append(float(margin))


def _percentile(values: deque[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return round(ordered[index], 2)


def snapshot() -> dict:
    """Aggregate metrics for the monitoring endpoint."""
    with _LOCK:
        requests = sum(_REQUESTS.values())
        errors = sum(_ERRORS.values())
        total = _REVIEW["total"]
        return {
            "window": "process lifetime (per worker); resets on restart",
            "requests": requests,
            "errors": errors,
            "error_rate": round(errors / requests, 4) if requests else 0.0,
            "latency_ms": {
                "p50": _percentile(_LATENCIES, 0.50),
                "p95": _percentile(_LATENCIES, 0.95),
                "samples": len(_LATENCIES),
            },
            "requests_by_route": dict(_REQUESTS),
            "errors_by_status": dict(_ERRORS),
            "predictions": total,
            "prediction_mix": dict(_PRIORITY_MIX),
            "review_rate": round(_REVIEW["flagged"] / total, 4) if total else 0.0,
            "mean_priority_confidence": round(statistics.fmean(_CONFIDENCE), 4)
            if _CONFIDENCE
            else None,
            "mean_priority_margin": round(statistics.fmean(_MARGIN), 4) if _MARGIN else None,
            "drift_note": "Prediction mix, review rate, mean confidence and mean margin are the "
            "drift proxies; live accuracy requires later verified labels.",
        }


def reset() -> None:
    """Test helper: clear all counters."""
    with _LOCK:
        _REQUESTS.clear()
        _ERRORS.clear()
        _LATENCIES.clear()
        _PRIORITY_MIX.clear()
        _CONFIDENCE.clear()
        _MARGIN.clear()
        _REVIEW["total"] = 0
        _REVIEW["flagged"] = 0
