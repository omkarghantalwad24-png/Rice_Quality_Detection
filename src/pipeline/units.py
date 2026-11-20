"""Pixel-to-millimetre conversion for batch presentation (Phase 6.7.8).

The morphology stage already computes physical values as an exact division by the
calibration factor (``major_axis_mm = major_axis_px / pixels_per_mm``,
``area_mm2 = area_px / pixels_per_mm**2``), but the frozen Phase 6.5 export keeps
its original pixel-only column contract. This module derives the millimetre view
from the pipeline's own numbers so it can be presented without altering any
frozen artifact.

Governance: no factor is ever invented. When the calibration is UNCERTAIN, FAILED
or ABSENT — i.e. the operator did not confirm a reference diameter — every
conversion returns ``None`` and callers must fall back to pixels.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

GRAIN_TABLE = "exports/m6_5_individual_grain_analysis.csv"
MM_TABLE = "exports/per_grain_measurements_mm.csv"

MM_COLUMNS = (
    "candidate_id",
    "length_mm",
    "width_mm",
    "area_mm2",
    "perimeter_mm",
    "aspect_ratio",
    "measurement_status",
)

PER_GRAIN_DIR = "per_grain_images"


def calibration_factor(manifest: Dict[str, Any]) -> Optional[float]:
    """Return the recorded ``pixels_per_mm`` factor, or ``None`` when uncalibrated.

    Only an explicit, positive factor is accepted. ``physical_units_available``
    must also be true, so a factor left over in a result dictionary can never
    masquerade as a valid calibration.
    """
    governance = manifest.get("governance_statuses") or {}
    if not governance.get("physical_units_available"):
        return None

    candidates = (
        governance.get("pixels_per_mm"),
        (manifest.get("calibration") or {}).get("pixels_per_mm"),
    )
    for candidate in candidates:
        try:
            factor = float(candidate)
        except (TypeError, ValueError):
            continue
        if factor > 0.0:
            return factor
    return None


def mm_value(value_px: Any, factor: Optional[float], squared: bool = False) -> Optional[float]:
    """Convert one pixel measurement to millimetres (or mm² when squared)."""
    if factor is None or factor <= 0.0:
        return None
    if value_px is None or value_px == "":
        return None
    try:
        value = float(value_px)
    except (TypeError, ValueError):
        return None
    return value / (factor * factor) if squared else value / factor


def convert_length_statistics(
    statistics: Dict[str, Any], factor: Optional[float]
) -> Optional[Dict[str, Any]]:
    """Convert a pixel statistics block to millimetres.

    CV is dimensionless and therefore unchanged by the conversion.
    """
    if factor is None:
        return None

    def conv(key: str) -> Optional[float]:
        return mm_value((statistics or {}).get(key), factor)

    converted = {
        "unit": "mm",
        "mean_mm": conv("mean_px"),
        "median_mm": conv("median_px"),
        "std_mm": conv("std_px"),
        "cv_percent": (statistics or {}).get("cv_percent"),
        "min_mm": conv("min_px"),
        "max_mm": conv("max_px"),
        "range_mm": conv("range_px"),
        "q1_mm": conv("q1_px"),
        "q3_mm": conv("q3_px"),
        "iqr_mm": conv("iqr_px"),
        "p5_mm": conv("p5_px"),
        "p95_mm": conv("p95_px"),
        "pixels_per_mm": round(factor, 6),
        "derived_from": "pixel measurements divided by the recorded px/mm factor",
    }
    if converted["mean_mm"] is None:
        return None
    return converted


def convert_grain_row(row: Dict[str, Any], factor: Optional[float]) -> Dict[str, Any]:
    """Add millimetre fields to one grain row (``None`` values when uncalibrated)."""
    return {
        "candidate_id": row.get("candidate_id", ""),
        "length_mm": mm_value(row.get("major_axis_px"), factor),
        "width_mm": mm_value(row.get("minor_axis_px"), factor),
        "area_mm2": mm_value(row.get("area_px"), factor, squared=True),
        "perimeter_mm": mm_value(row.get("perimeter_px"), factor),
        "aspect_ratio": row.get("aspect_ratio"),
        "measurement_status": row.get("measurement_status", ""),
    }


def convert_grain_rows(
    rows: Iterable[Dict[str, Any]], factor: Optional[float]
) -> List[Dict[str, Any]]:
    """Convert every grain row, returning an empty list when uncalibrated."""
    if factor is None:
        return []
    return [convert_grain_row(row, factor) for row in rows]


def format_mm_table(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Round millimetre values for CSV/display without changing the underlying data."""
    formatted: List[Dict[str, Any]] = []
    for row in rows:
        formatted.append(
            {
                "candidate_id": row["candidate_id"],
                "length_mm": _round(row["length_mm"], 4),
                "width_mm": _round(row["width_mm"], 4),
                "area_mm2": _round(row["area_mm2"], 4),
                "perimeter_mm": _round(row["perimeter_mm"], 4),
                "aspect_ratio": _round(row["aspect_ratio"], 4),
                "measurement_status": row["measurement_status"],
            }
        )
    return formatted


def _round(value: Any, digits: int) -> Any:
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None
