"""Interval geometry utilities shared across OCR localization and clip validation."""


def overlap_duration(a0: float, a1: float, b0: float, b1: float) -> float:
    """Return the non-negative overlap duration between intervals [a0, a1] and [b0, b1]."""
    return max(0.0, min(a1, b1) - max(a0, b0))
