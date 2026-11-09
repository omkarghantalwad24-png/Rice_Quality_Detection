"""Phase 6.3 — Batch Length Consistency Statistics Engine.

Computes Bessel-corrected sample statistics, IQR, CV%, percentiles,
and morphological outlier detection on Phase 6.2 accepted grain measurements.

PIXEL-ONLY MODE: calibration_status is UNCERTAIN; no mm conversion is performed.
Outlier classification uses the ±2.5σ criterion from the approved Phase 6 plan.
Flagged grains are labelled as 'morphological outliers for review', never as defects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class GrainLengthRecord:
    """Lightweight record carrying the fields Phase 6.3 needs from Phase 6.2 CSV rows."""

    candidate_id: str
    major_axis_px: float
    minor_axis_px: float
    aspect_ratio: float
    area_px: float
    circularity: float
    solidity: float
    measurement_status: str          # "MEASURED" or "REVIEW_REQUIRED"
    is_touching_ambiguous: bool
    measurement_review_required: bool
    calibration_status: str          # e.g. "UNCERTAIN"
    physical_units_available: bool


@dataclass
class BatchLengthStatistics:
    """All batch-level length consistency statistics for a set of grains.

    Every numeric field is in pixels.  Physical-unit fields are
    explicitly absent because calibration_status == UNCERTAIN.
    """

    # ------- sample provenance -------
    n_total_accepted: int           # Total accepted grains from Phase 6.2 (46)
    n_measured: int                 # Grains with status MEASURED (45)
    n_review_required: int          # Grains with status REVIEW_REQUIRED (1)
    n_included_in_stats: int        # Grains actually used in statistics
    includes_review_grains: bool    # Whether REVIEW_REQUIRED grains are included
    candidate_ids_included: List[str]

    # ------- raw values -------
    length_values_px: List[float]   # Ordered list of major_axis_px values used

    # ------- central tendency -------
    mean_px: Optional[float]
    median_px: Optional[float]

    # ------- dispersion -------
    std_px: Optional[float]         # Bessel-corrected (ddof=1)
    cv_percent: Optional[float]     # (std / mean) * 100
    min_px: Optional[float]
    max_px: Optional[float]
    range_px: Optional[float]       # max - min

    # ------- percentiles / quartiles -------
    p5_px: Optional[float]
    q1_px: Optional[float]          # 25th percentile
    q2_px: Optional[float]          # 50th percentile (same as median)
    q3_px: Optional[float]          # 75th percentile
    p95_px: Optional[float]
    iqr_px: Optional[float]         # Q3 - Q1

    # ------- outlier detection -------
    outlier_sigma_threshold: float  # Plan specifies 2.5
    outlier_candidate_ids: List[str]
    outlier_lengths_px: List[float]
    n_outliers: int

    # ------- calibration / unit metadata -------
    calibration_status: str
    physical_units_available: bool
    measurement_unit: str           # Always "px" in this milestone

    # ------- warnings -------
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialise to a JSON-safe dict (list values preserved as lists)."""
        return {
            "n_total_accepted": self.n_total_accepted,
            "n_measured": self.n_measured,
            "n_review_required": self.n_review_required,
            "n_included_in_stats": self.n_included_in_stats,
            "includes_review_grains": self.includes_review_grains,
            "candidate_ids_included": self.candidate_ids_included,
            "measurement_unit": self.measurement_unit,
            "calibration_status": self.calibration_status,
            "physical_units_available": self.physical_units_available,
            "statistics": {
                "mean_px": self.mean_px,
                "median_px": self.median_px,
                "std_px": self.std_px,
                "cv_percent": self.cv_percent,
                "min_px": self.min_px,
                "max_px": self.max_px,
                "range_px": self.range_px,
                "p5_px": self.p5_px,
                "q1_px": self.q1_px,
                "q2_px": self.q2_px,
                "q3_px": self.q3_px,
                "p95_px": self.p95_px,
                "iqr_px": self.iqr_px,
            },
            "outlier_detection": {
                "sigma_threshold": self.outlier_sigma_threshold,
                "n_outliers": self.n_outliers,
                "outlier_candidate_ids": self.outlier_candidate_ids,
                "outlier_lengths_px": self.outlier_lengths_px,
            },
            "warnings": self.warnings,
        }


class BatchLengthStatsEngine:
    """Compute Bessel-corrected batch length consistency statistics.

    The PLAN mandates:
      - Sample standard deviation with ddof=1 (Bessel's correction).
      - Outliers: |L_i - mean| > outlier_sigma_threshold * std.
      - Outliers labelled as 'morphological outliers for review', never defects.
      - Empty batch and single-grain edge cases handled explicitly.
      - CV% undefined when mean <= 0 or N < 2 (returned as None).
    """

    OUTLIER_SIGMA_THRESHOLD: float = 2.5

    def compute(
        self,
        records: List[GrainLengthRecord],
        include_review_grains: bool = True,
    ) -> BatchLengthStatistics:
        """Compute statistics for a list of GrainLengthRecord objects.

        Args:
            records: All accepted grain records from Phase 6.2.
            include_review_grains: If True (default), REVIEW_REQUIRED grains
                are included in statistics with a warning. Their inclusion is
                transparent; they are never silently dropped.

        Returns:
            BatchLengthStatistics with fully populated fields.
        """
        warnings: list[str] = []

        n_measured = sum(1 for r in records if r.measurement_status == "MEASURED")
        n_review = sum(1 for r in records if r.measurement_review_required)
        n_total = len(records)

        # Select grains to include in statistics
        if include_review_grains:
            selected = records
            if n_review > 0:
                review_ids = [r.candidate_id for r in records if r.measurement_review_required]
                warnings.append(
                    f"REVIEW_REQUIRED grains included in statistics: {review_ids}. "
                    "Their measurements are geometrically valid but may be affected by "
                    "watershed partition boundary proximity. Verify in Phase 6.4."
                )
        else:
            selected = [r for r in records if not r.measurement_review_required]
            if n_review > 0:
                review_ids = [r.candidate_id for r in records if r.measurement_review_required]
                warnings.append(
                    f"REVIEW_REQUIRED grains EXCLUDED from statistics: {review_ids}. "
                    "Statistics computed on MEASURED grains only."
                )

        ids_included = [r.candidate_id for r in selected]
        lengths = [r.major_axis_px for r in selected]
        n = len(lengths)

        # Derive calibration metadata from first record (consistent across all)
        cal_status = records[0].calibration_status if records else "ABSENT"
        phys_avail = records[0].physical_units_available if records else False
        if phys_avail:
            warnings.append(
                "Unexpected: physical_units_available=True but Phase 6.3 is pixel-only. "
                "This session will still report pixel statistics only."
            )

        # --- Edge case: empty batch ---
        if n == 0:
            warnings.append("Empty grain set — no statistics computed.")
            return BatchLengthStatistics(
                n_total_accepted=n_total,
                n_measured=n_measured,
                n_review_required=n_review,
                n_included_in_stats=0,
                includes_review_grains=include_review_grains,
                candidate_ids_included=[],
                length_values_px=[],
                mean_px=None, median_px=None,
                std_px=None, cv_percent=None,
                min_px=None, max_px=None, range_px=None,
                p5_px=None, q1_px=None, q2_px=None, q3_px=None, p95_px=None, iqr_px=None,
                outlier_sigma_threshold=self.OUTLIER_SIGMA_THRESHOLD,
                outlier_candidate_ids=[], outlier_lengths_px=[], n_outliers=0,
                calibration_status=cal_status,
                physical_units_available=phys_avail,
                measurement_unit="px",
                warnings=warnings,
            )

        sorted_lengths = sorted(lengths)

        # --- Central tendency ---
        mean_px = sum(lengths) / n
        median_px = self._percentile(sorted_lengths, 50.0)

        # --- Dispersion ---
        # Bessel's correction: ddof=1
        if n >= 2:
            variance = sum((x - mean_px) ** 2 for x in lengths) / (n - 1)
            std_px: Optional[float] = math.sqrt(variance)
        else:
            std_px = None
            warnings.append(
                "Single grain in batch: sample standard deviation is undefined (N=1, ddof=1). "
                "CV% is also undefined."
            )

        if std_px is not None and mean_px > 0:
            cv_percent: Optional[float] = (std_px / mean_px) * 100.0
        else:
            cv_percent = None
            if mean_px <= 0:
                warnings.append("Mean length <= 0: CV% is undefined.")

        min_px = sorted_lengths[0]
        max_px = sorted_lengths[-1]
        range_px = max_px - min_px

        # --- Percentiles ---
        p5_px   = self._percentile(sorted_lengths, 5.0)
        q1_px   = self._percentile(sorted_lengths, 25.0)
        q2_px   = self._percentile(sorted_lengths, 50.0)
        q3_px   = self._percentile(sorted_lengths, 75.0)
        p95_px  = self._percentile(sorted_lengths, 95.0)
        iqr_px  = q3_px - q1_px

        # --- Outlier detection ---
        # Plan §D: "more than 2.5s from the batch mean"
        # Requires std to be defined (N >= 2)
        outlier_ids: list[str] = []
        outlier_lengths: list[float] = []
        if std_px is not None and std_px > 0:
            for rec in selected:
                if abs(rec.major_axis_px - mean_px) > self.OUTLIER_SIGMA_THRESHOLD * std_px:
                    outlier_ids.append(rec.candidate_id)
                    outlier_lengths.append(rec.major_axis_px)
        elif std_px == 0.0:
            warnings.append("Standard deviation is zero: all grains are identical length; no outliers detected.")

        if outlier_ids:
            warnings.append(
                f"Morphological outlier(s) for review (|L - mean| > "
                f"{self.OUTLIER_SIGMA_THRESHOLD}σ): {outlier_ids}. "
                "These grains are NOT classified as defective. "
                "Physical verification recommended in Phase 6.4."
            )

        warnings.append(
            "All measurements are in pixels. Physical dimensions are withheld "
            "because calibration_status=UNCERTAIN (no user-confirmed reference diameter). "
            "Do not interpret pixel statistics as millimetre values."
        )

        return BatchLengthStatistics(
            n_total_accepted=n_total,
            n_measured=n_measured,
            n_review_required=n_review,
            n_included_in_stats=n,
            includes_review_grains=include_review_grains,
            candidate_ids_included=ids_included,
            length_values_px=lengths,
            mean_px=round(mean_px, 4),
            median_px=round(median_px, 4),
            std_px=round(std_px, 4) if std_px is not None else None,
            cv_percent=round(cv_percent, 4) if cv_percent is not None else None,
            min_px=round(min_px, 4),
            max_px=round(max_px, 4),
            range_px=round(range_px, 4),
            p5_px=round(p5_px, 4),
            q1_px=round(q1_px, 4),
            q2_px=round(q2_px, 4),
            q3_px=round(q3_px, 4),
            p95_px=round(p95_px, 4),
            iqr_px=round(iqr_px, 4),
            outlier_sigma_threshold=self.OUTLIER_SIGMA_THRESHOLD,
            outlier_candidate_ids=outlier_ids,
            outlier_lengths_px=[round(v, 4) for v in outlier_lengths],
            n_outliers=len(outlier_ids),
            calibration_status=cal_status,
            physical_units_available=phys_avail,
            measurement_unit="px",
            warnings=warnings,
        )

    @staticmethod
    def _percentile(sorted_values: List[float], p: float) -> float:
        """Linear interpolation percentile (matches numpy default).

        Args:
            sorted_values: Pre-sorted list of floats.
            p: Percentile in [0, 100].
        """
        n = len(sorted_values)
        if n == 1:
            return sorted_values[0]
        idx = (p / 100.0) * (n - 1)
        lo = int(idx)
        hi = lo + 1
        frac = idx - lo
        if hi >= n:
            return sorted_values[-1]
        return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac

