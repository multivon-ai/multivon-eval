"""Agreement, precision, recall and F1 from confusion counts.

A rate whose denominator is zero is None, not 0.0: 0.0 would read as "the
judge was always wrong" when there was nothing to measure.
"""
from __future__ import annotations


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def confusion_rates(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | None]:
    """F1 uses the closed form 2tp / (2tp + fp + fn), which equals the
    harmonic mean of precision and recall where both are defined, is 0 when
    tp = 0 and fp + fn > 0, and is None only when tp = fp = fn = 0: no
    judged pair was labeled pass or passed by the judge (only true
    negatives, or no decisions at all). The counts are decisions: a pair
    an evaluator skipped is not in them."""
    return {
        "agreement": _ratio(tp + tn, tp + fp + fn + tn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def format_rate(value: float | None, why_undefined: str = "") -> str:
    if value is None:
        return f"undefined ({why_undefined})" if why_undefined else "undefined"
    return f"{value:.1%}"
