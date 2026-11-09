"""Cross-batch comparison of length statistics (Phase 6.7.4).

Scope guardrails (scientific governance):

* Comparison is statistical only. It never ranks batches, never assigns a
  commercial grade, and never labels a batch defective or better/worse.
* Batches are only compared when their measurement units agree. Pixel-only and
  millimetre-calibrated batches are never mixed, because that comparison would
  be physically meaningless.
* Every result carries the governance notes that produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .registry import BatchSummary

COMPARABLE = "COMPARABLE"
NOT_COMPARABLE = "NOT_COMPARABLE"

_GOVERNANCE_NOTES = (
    "Length statistics are reported in pixels unless the batch carries a "
    "user-confirmed millimetre calibration; no assumed coin diameter is used.",
    "This comparison is descriptive statistics only. It does not assign a "
    "commercial grade, quality tier, or defect status to any batch.",
    "Batches flagged VALIDATION_PENDING have no empirical ground-truth "
    "validation; their statistics are provisional.",
)


@dataclass
class ComparisonRow:
    """One batch's comparable metrics."""

    batch_id: str
    image_filename: str
    measurement_unit: str
    n_included: int
    mean_px: Optional[float]
    median_px: Optional[float]
    std_px: Optional[float]
    cv_percent: Optional[float]
    min_px: Optional[float]
    max_px: Optional[float]
    review_required_grains: int
    outlier_grains: int
    calibration_status: str
    validation_status: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ComparisonResult:
    """Outcome of comparing two or more batches."""

    comparison_status: str
    rows: List[ComparisonRow] = field(default_factory=list)
    deltas: List[Dict[str, Any]] = field(default_factory=list)
    governance_notes: List[str] = field(default_factory=list)
    blocking_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "comparison_status": self.comparison_status,
            "rows": [row.to_dict() for row in self.rows],
            "deltas": list(self.deltas),
            "governance_notes": list(self.governance_notes),
            "blocking_reasons": list(self.blocking_reasons),
        }


def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round(b - a, 6)


def compare_batches(
    summaries: Sequence[BatchSummary],
    baseline_id: Optional[str] = None,
) -> ComparisonResult:
    """Compare the length statistics of several batches.

    Args:
        summaries: The batches to compare (order is preserved).
        baseline_id: Batch used as the delta baseline; defaults to the first.

    Returns:
        A :class:`ComparisonResult`. When the batches cannot be compared the
        status is ``NOT_COMPARABLE`` and ``blocking_reasons`` explains why.
    """
    notes = list(_GOVERNANCE_NOTES)

    if len(summaries) < 2:
        return ComparisonResult(
            comparison_status=NOT_COMPARABLE,
            governance_notes=notes,
            blocking_reasons=["At least two batches are required for a comparison."],
        )

    rows = [
        ComparisonRow(
            batch_id=s.batch_id,
            image_filename=s.image_filename,
            measurement_unit=s.measurement_unit,
            n_included=s.accepted_grains,
            mean_px=s.mean_px,
            median_px=s.median_px,
            std_px=s.std_px,
            cv_percent=s.cv_percent,
            min_px=s.min_px,
            max_px=s.max_px,
            review_required_grains=s.review_required_grains,
            outlier_grains=s.outlier_grains,
            calibration_status=s.calibration_status,
            validation_status=s.validation_status,
        )
        for s in summaries
    ]

    blocking: List[str] = []
    units = {row.measurement_unit for row in rows}
    if len(units) > 1:
        blocking.append(
            "Batches use different measurement units "
            f"({', '.join(sorted(units))}); a mixed-unit comparison is not valid."
        )

    calibrated = {row.calibration_status for row in rows}
    if "CALIBRATED" in calibrated and len(calibrated) > 1:
        blocking.append(
            "Calibration states differ across batches; compare only batches "
            "measured under the same calibration regime."
        )

    missing_stats = [
        row.batch_id
        for row in rows
        if row.mean_px is None or row.cv_percent is None
    ]
    if missing_stats:
        blocking.append(
            "Missing length statistics for: " + ", ".join(missing_stats)
        )

    if blocking:
        return ComparisonResult(
            comparison_status=NOT_COMPARABLE,
            rows=rows,
            governance_notes=notes,
            blocking_reasons=blocking,
        )

    baseline = next(
        (row for row in rows if row.batch_id == baseline_id), rows[0]
    )
    deltas: List[Dict[str, Any]] = []
    for row in rows:
        if row.batch_id == baseline.batch_id:
            continue
        deltas.append(
            {
                "baseline_batch_id": baseline.batch_id,
                "batch_id": row.batch_id,
                "mean_px_delta": _delta(baseline.mean_px, row.mean_px),
                "median_px_delta": _delta(baseline.median_px, row.median_px),
                "std_px_delta": _delta(baseline.std_px, row.std_px),
                "cv_percent_delta": _delta(baseline.cv_percent, row.cv_percent),
                "n_delta": row.n_included - baseline.n_included,
                "review_required_delta": (
                    row.review_required_grains - baseline.review_required_grains
                ),
                "measurement_unit": row.measurement_unit,
            }
        )

    if any(row.validation_status != "VALIDATED" for row in rows):
        notes.append(
            "At least one batch has not passed empirical validation; treat "
            "between-batch differences as provisional."
        )
    if any(row.calibration_status != "CALIBRATED" for row in rows):
        notes.append(
            "At least one batch is not calibrated; absolute differences are in "
            "image pixels and do not transfer between capture setups."
        )

    return ComparisonResult(
        comparison_status=COMPARABLE,
        rows=rows,
        deltas=deltas,
        governance_notes=notes,
        blocking_reasons=[],
    )
