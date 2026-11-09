"""Automated-to-manual measurement pairing engine with strict calibration gating.

Enforces:
  - Physical unit gating: Automated measurements are converted to millimeters ONLY when
    source image calibration status is strictly 'VALID' and pixels_per_mm is positive.
  - If calibration is 'UNCERTAIN', 'FAILED', or 'ABSENT', physical pairing is withheld
    and logged as 'GATED_UNCALIBRATED'.
  - One-to-one identifier correspondence (matching image_id and grain_id).
  - Explicit logging of unmatched grains (both automated and manual) and exclusion reasons.
  - Full replicate preservation: repeated manual measurements of the same grain are paired
    with distinct replicate indices rather than being silently averaged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from src.validation.metrics import PairedObservation


@dataclass
class AutomatedGrainMeasurement:
    """Automated measurement extracted by Phase 6.2 morphology pipeline."""

    image_id: str
    grain_id: str
    major_axis_px: float
    minor_axis_px: float
    measurement_status: str = "MEASURED"
    is_touching_ambiguous: bool = False
    measurement_review_required: bool = False
    major_axis_mm: Optional[float] = None
    minor_axis_mm: Optional[float] = None


@dataclass
class PairingResult:
    """Container for paired observations and exclusion audit."""

    calibration_status: str
    pixels_per_mm: Optional[float]
    physical_units_available: bool
    pairs_length: List[PairedObservation] = field(default_factory=list)
    pairs_width: List[PairedObservation] = field(default_factory=list)
    unmatched_automated_ids: List[str] = field(default_factory=list)
    unmatched_manual_ids: List[str] = field(default_factory=list)
    excluded_counts: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def n_valid_pairs(self) -> int:
        return len(self.pairs_length)

    def to_dict(self) -> Dict[str, Any]:
        """Convert pairing audit to a JSON-safe dictionary."""
        return {
            "calibration_status": self.calibration_status,
            "pixels_per_mm": round(self.pixels_per_mm, 4) if self.pixels_per_mm else None,
            "physical_units_available": self.physical_units_available,
            "n_valid_pairs_length": len(self.pairs_length),
            "n_valid_pairs_width": len(self.pairs_width),
            "n_unmatched_automated": len(self.unmatched_automated_ids),
            "n_unmatched_manual": len(self.unmatched_manual_ids),
            "exclusion_breakdown": self.excluded_counts,
            "warnings": self.warnings,
        }


def pair_automated_with_manual(
    automated_records: List[AutomatedGrainMeasurement],
    manual_df: pd.DataFrame,
    calibration_status: str = "UNCERTAIN",
    pixels_per_mm: Optional[float] = None,
) -> PairingResult:
    """Pair automated grain measurements with manual caliper ground truth under calibration gating.

    Args:
        automated_records: List of AutomatedGrainMeasurement from image segmentation.
        manual_df: Validated manual caliper DataFrame.
        calibration_status: Image calibration state ('VALID', 'UNCERTAIN', 'FAILED', 'ABSENT').
        pixels_per_mm: Confirmed scale factor in px/mm.

    Returns:
        PairingResult containing valid PairedObservation lists and exclusion audit.
    """
    warnings: List[str] = []
    excluded_counts: Dict[str, int] = {
        "GATED_UNCALIBRATED": 0,
        "INVALID_AUTOMATED_STATUS": 0,
        "UNMATCHED_MANUAL": 0,
        "UNMATCHED_AUTOMATED": 0,
    }

    # 1. Calibration Gating Check
    is_calibrated = (calibration_status == "VALID") and (pixels_per_mm is not None and pixels_per_mm > 0)

    if not is_calibrated:
        reason = (
            f"Physical unit pairing is strictly GATED because image calibration status is "
            f"'{calibration_status}' (pixels_per_mm={pixels_per_mm}). "
            f"Automated measurements cannot be converted to physical millimetres."
        )
        warnings.append(reason)
        excluded_counts["GATED_UNCALIBRATED"] = len(automated_records)
        return PairingResult(
            calibration_status=calibration_status,
            pixels_per_mm=pixels_per_mm,
            physical_units_available=False,
            pairs_length=[],
            pairs_width=[],
            unmatched_automated_ids=[r.grain_id for r in automated_records],
            unmatched_manual_ids=list(manual_df["grain_id"].unique()) if len(manual_df) > 0 else [],
            excluded_counts=excluded_counts,
            warnings=warnings,
        )

    # 2. Index Automated Records
    # Key: (image_id, grain_id)
    auto_map: Dict[Tuple[str, str], AutomatedGrainMeasurement] = {}
    for r in automated_records:
        key = (r.image_id, r.grain_id)
        if r.measurement_status not in ["MEASURED", "REVIEW_REQUIRED"]:
            excluded_counts["INVALID_AUTOMATED_STATUS"] += 1
            warnings.append(f"Automated candidate {r.grain_id} excluded due to status '{r.measurement_status}'.")
            continue
        auto_map[key] = r

    # 3. Perform One-to-One / Replicate Pairing
    pairs_length: List[PairedObservation] = []
    pairs_width: List[PairedObservation] = []
    matched_auto_keys = set()
    unmatched_manual_ids: List[str] = []

    if len(manual_df) == 0:
        warnings.append("Manual caliper DataFrame is empty.")
    else:
        for _, row in manual_df.iterrows():
            img_id = str(row["image_id"]).strip()
            grain_id = str(row["grain_id"]).strip()
            key = (img_id, grain_id)

            if key not in auto_map:
                unmatched_manual_ids.append(grain_id)
                excluded_counts["UNMATCHED_MANUAL"] += 1
                continue

            auto_rec = auto_map[key]
            matched_auto_keys.add(key)

            # Compute physical dimensions from pixels using verified scale
            auto_len_mm = auto_rec.major_axis_mm or (auto_rec.major_axis_px / pixels_per_mm)
            auto_wid_mm = auto_rec.minor_axis_mm or (auto_rec.minor_axis_px / pixels_per_mm)

            manual_len_mm = float(row["manual_length_mm"])
            manual_wid_mm = float(row["manual_width_mm"])
            rep_idx = int(row.get("measurement_replicate", 1)) if pd.notna(row.get("measurement_replicate")) else 1
            operator = str(row.get("measurement_operator")) if pd.notna(row.get("measurement_operator")) else None
            caliper_id = str(row.get("caliper_id")) if pd.notna(row.get("caliper_id")) else None
            notes = str(row.get("measurement_notes")) if pd.notna(row.get("measurement_notes")) else None

            p_len = PairedObservation(
                image_id=img_id,
                grain_id=grain_id,
                automated_mm=auto_len_mm,
                manual_mm=manual_len_mm,
                dimension="length",
                replicate_index=rep_idx,
                operator=operator,
                caliper_id=caliper_id,
                notes=notes,
            )
            p_wid = PairedObservation(
                image_id=img_id,
                grain_id=grain_id,
                automated_mm=auto_wid_mm,
                manual_mm=manual_wid_mm,
                dimension="width",
                replicate_index=rep_idx,
                operator=operator,
                caliper_id=caliper_id,
                notes=notes,
            )
            pairs_length.append(p_len)
            pairs_width.append(p_wid)

    # 4. Audit Unmatched Automated Records
    unmatched_auto_ids = [
        r.grain_id for key, r in auto_map.items() if key not in matched_auto_keys
    ]
    excluded_counts["UNMATCHED_AUTOMATED"] = len(unmatched_auto_ids)

    return PairingResult(
        calibration_status=calibration_status,
        pixels_per_mm=pixels_per_mm,
        physical_units_available=True,
        pairs_length=pairs_length,
        pairs_width=pairs_width,
        unmatched_automated_ids=unmatched_auto_ids,
        unmatched_manual_ids=unmatched_manual_ids,
        excluded_counts=excluded_counts,
        warnings=warnings,
    )
