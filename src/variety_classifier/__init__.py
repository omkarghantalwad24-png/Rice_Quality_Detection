"""Experimental variety classifier (Phase 6.7.6) — optional and isolated.

The classifier is disabled by default, is never consulted by the morphology or
statistics pipeline, and cannot change any reported measurement.
"""

from __future__ import annotations

from .adapter import (
    CLASS_ORDER,
    DEFAULT_CHECKPOINT,
    DEFAULT_PROBE,
    VarietyClassifierAdapter,
    VarietyPrediction,
)

__all__ = [
    "CLASS_ORDER",
    "DEFAULT_CHECKPOINT",
    "DEFAULT_PROBE",
    "VarietyClassifierAdapter",
    "VarietyPrediction",
]
