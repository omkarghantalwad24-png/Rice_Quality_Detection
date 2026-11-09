"""Physical scale calibration service for DhanyaDrishti AI.

Implements strict physical scale calibration and calibration gating for rice analysis.
Enforces that physical millimeter units are populated ONLY when a verified physical
reference diameter is explicitly confirmed by the user. Default mode is strictly pixel-only.
"""

from __future__ import annotations

import datetime
from enum import Enum
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


# ===========================================================================
# Phase 6 Strict Calibration Architecture
# ===========================================================================

class CalibrationState(str, Enum):
    """Authoritative calibration states for Phase 6."""

    VALID = "VALID"          # Reference detected reliably + physical diameter explicitly confirmed
    UNCERTAIN = "UNCERTAIN"  # Reference detected, but distorted/boundary-clipped OR unconfirmed diameter
    FAILED = "FAILED"        # Conflicting/unreliable reference geometry prevents calibration
    ABSENT = "ABSENT"        # No reference object detected in image


@dataclass
class StrictCalibrationResult:
    """Detailed result of Phase 6 strict physical calibration gating."""

    status: CalibrationState
    reference_object_detected: bool
    detected_diameter_px: Optional[float]
    user_confirmed_diameter_mm: Optional[float]
    pixels_per_mm: Optional[float]
    physical_units_available: bool
    calibration_message: str
    calibration_timestamp: str = field(default_factory=lambda: datetime.datetime.now().isoformat())
    coin_center: Optional[Tuple[int, int]] = None
    coin_radius_px: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize calibration result to structured dictionary."""
        return {
            "status": self.status.value if isinstance(self.status, CalibrationState) else str(self.status),
            "reference_object_detected": self.reference_object_detected,
            "detected_diameter_px": round(self.detected_diameter_px, 2) if self.detected_diameter_px is not None else None,
            "user_confirmed_diameter_mm": round(self.user_confirmed_diameter_mm, 3) if self.user_confirmed_diameter_mm is not None else None,
            "pixels_per_mm": round(self.pixels_per_mm, 4) if self.pixels_per_mm is not None else None,
            "physical_units_available": self.physical_units_available,
            "calibration_message": self.calibration_message,
            "calibration_timestamp": self.calibration_timestamp,
            "coin_center": list(self.coin_center) if self.coin_center else None,
            "coin_radius_px": self.coin_radius_px,
        }


class StrictCalibrator:
    """Strict physical scale calibrator enforcing gating rules.

    Default mode: PIXEL-ONLY.
    Physical millimeter units are populated ONLY when:
      1. A reference object is reliably detected.
      2. Its detected geometry passes configured validity checks.
      3. An explicitly confirmed physical diameter (--reference-diameter-mm) is supplied by the user.

    If any of these conditions fails:
      - physical_units_available is strictly False.
      - pixels_per_mm is None.
      - Calibration state is UNCERTAIN (detected but unconfirmed), FAILED, or ABSENT.
      - Never zero-impute physical measurements.
    """

    def __init__(
        self,
        reference_diameter_mm: Optional[float] = None,
        min_diameter_px: float = 80.0,
        max_diameter_px: float = 1500.0,
        min_circularity: float = 0.75,
    ) -> None:
        """Initialize calibrator.

        Args:
            reference_diameter_mm: User-confirmed diameter in mm. If None, operates in pixel-only mode.
            min_diameter_px: Minimum plausible pixel diameter for reference coin.
            max_diameter_px: Maximum plausible pixel diameter for reference coin.
            min_circularity: Minimum circularity for undistorted reference coin.
        """
        if reference_diameter_mm is not None:
            self._validate_diameter(reference_diameter_mm)
        self.reference_diameter_mm = float(reference_diameter_mm) if reference_diameter_mm is not None else None
        self.min_diameter_px = min_diameter_px
        self.max_diameter_px = max_diameter_px
        self.min_circularity = min_circularity

    @staticmethod
    def _validate_diameter(val: Any) -> None:
        """Validate that user-supplied reference diameter is positive and finite."""
        if val is None:
            return
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise TypeError(f"Reference diameter must be numeric, got {type(val).__name__}")
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"Reference diameter must be a finite number, got {val}")
        if val <= 0.0:
            raise ValueError(f"Reference diameter must be strictly positive (> 0), got {val}")

    def calibrate(
        self,
        coin_info: Optional[Tuple[int, int, int]],  # (cx, cy, r_px)
        coin_circularity: Optional[float] = None,
        img_shape: Optional[Tuple[int, int]] = None,
    ) -> StrictCalibrationResult:
        """Evaluate calibration state from detected reference object and user input.

        Args:
            coin_info: (cx, cy, r_px) or None if coin was not detected.
            coin_circularity: 4*pi*area/perimeter² of reference contour.
            img_shape: (height, width) of the photograph for boundary guard check.

        Returns:
            StrictCalibrationResult with calibration state and scale factor.
        """
        # State: ABSENT (No reference coin detected)
        if coin_info is None:
            return StrictCalibrationResult(
                status=CalibrationState.ABSENT,
                reference_object_detected=False,
                detected_diameter_px=None,
                user_confirmed_diameter_mm=self.reference_diameter_mm,
                pixels_per_mm=None,
                physical_units_available=False,
                calibration_message="No reference object detected in image. Operating strictly in pixel-only mode.",
            )

        cx, cy, r_px = coin_info
        detected_diameter_px = float(r_px * 2)

        # State: FAILED (Diameter out of plausible bounds)
        if detected_diameter_px < self.min_diameter_px or detected_diameter_px > self.max_diameter_px:
            return StrictCalibrationResult(
                status=CalibrationState.FAILED,
                reference_object_detected=True,
                detected_diameter_px=detected_diameter_px,
                user_confirmed_diameter_mm=self.reference_diameter_mm,
                pixels_per_mm=None,
                physical_units_available=False,
                coin_center=(cx, cy),
                coin_radius_px=r_px,
                calibration_message=(
                    f"Detected reference diameter ({detected_diameter_px:.1f}px) is outside plausible range "
                    f"[{self.min_diameter_px}, {self.max_diameter_px}]. Calibration failed."
                ),
            )

        # State: UNCERTAIN (Distorted circularity)
        if coin_circularity is not None and coin_circularity < self.min_circularity:
            return StrictCalibrationResult(
                status=CalibrationState.UNCERTAIN,
                reference_object_detected=True,
                detected_diameter_px=detected_diameter_px,
                user_confirmed_diameter_mm=self.reference_diameter_mm,
                pixels_per_mm=None,
                physical_units_available=False,
                coin_center=(cx, cy),
                coin_radius_px=r_px,
                calibration_message=(
                    f"Detected reference circularity ({coin_circularity:.3f}) below threshold ({self.min_circularity}). "
                    f"Geometric distortion suspected; physical units withheld."
                ),
            )

        # State: UNCERTAIN (Boundary clipping/proximity)
        if img_shape is not None:
            h, w = img_shape[:2]
            if cx - r_px < 5 or cx + r_px > w - 5 or cy - r_px < 5 or cy + r_px > h - 5:
                return StrictCalibrationResult(
                    status=CalibrationState.UNCERTAIN,
                    reference_object_detected=True,
                    detected_diameter_px=detected_diameter_px,
                    user_confirmed_diameter_mm=self.reference_diameter_mm,
                    pixels_per_mm=None,
                    physical_units_available=False,
                    coin_center=(cx, cy),
                    coin_radius_px=r_px,
                    calibration_message=(
                        "Reference object intersects or is clipped by image boundary. "
                        "Calibration uncertain; physical units withheld."
                    ),
                )

        # State: UNCERTAIN (Detected, but user has not confirmed physical diameter)
        if self.reference_diameter_mm is None:
            return StrictCalibrationResult(
                status=CalibrationState.UNCERTAIN,
                reference_object_detected=True,
                detected_diameter_px=detected_diameter_px,
                user_confirmed_diameter_mm=None,
                pixels_per_mm=None,
                physical_units_available=False,
                coin_center=(cx, cy),
                coin_radius_px=r_px,
                calibration_message=(
                    f"Reference object detected ({detected_diameter_px:.1f}px), but physical diameter is unconfirmed. "
                    f"Operating in default pixel-only mode. Physical units withheld."
                ),
            )

        # State: VALID (Reference detected reliably AND physical diameter explicitly confirmed)
        scale = float(detected_diameter_px / self.reference_diameter_mm)
        return StrictCalibrationResult(
            status=CalibrationState.VALID,
            reference_object_detected=True,
            detected_diameter_px=detected_diameter_px,
            user_confirmed_diameter_mm=self.reference_diameter_mm,
            pixels_per_mm=scale,
            physical_units_available=True,
            coin_center=(cx, cy),
            coin_radius_px=r_px,
            calibration_message=(
                f"Valid calibration established: {scale:.4f} px/mm (detected {detected_diameter_px:.1f}px "
                f"for confirmed {self.reference_diameter_mm:.2f}mm)."
            ),
        )


# ===========================================================================
# Phase 2 Backward-Compatibility Interface
# ===========================================================================

@dataclass
class CalibrationResult:
    """Outcome of physical coin calibration (Legacy Phase 2 compatibility)."""

    status: str  # 'valid', 'uncertain', 'failed'
    detected_coin_diameter_px: Optional[float]
    verified_coin_diameter_mm: float
    pixels_per_mm: Optional[float]
    physical_units_available: bool
    coin_center: Optional[Tuple[int, int]] = None
    coin_radius_px: Optional[int] = None
    notes: str = ""

    def to_dict(self):
        return {
            "status": self.status,
            "detected_coin_diameter_px": self.detected_coin_diameter_px,
            "verified_coin_diameter_mm": self.verified_coin_diameter_mm,
            "pixels_per_mm": self.pixels_per_mm,
            "physical_units_available": self.physical_units_available,
            "coin_center": self.coin_center,
            "coin_radius_px": self.coin_radius_px,
            "notes": self.notes,
        }


class CoinCalibrator:
    """Performs non-destructive physical scale calibration (Legacy Phase 2 compatibility)."""

    def __init__(
        self,
        verified_coin_diameter_mm: float = 21.93,
        min_diameter_px: int = 500,
        max_diameter_px: int = 1200,
        require_verification: bool = True,
    ):
        self.verified_coin_diameter_mm = verified_coin_diameter_mm
        self.min_diameter_px = min_diameter_px
        self.max_diameter_px = max_diameter_px
        self.require_verification = require_verification

    def calibrate(
        self,
        coin_info: Optional[Tuple[int, int, int]],  # (cx, cy, radius_px)
        grain_box: Optional[Tuple[int, int, int, int]] = None,  # (x, y, w, h)
        img_shape: Optional[Tuple[int, int]] = None,  # (h, w)
    ) -> CalibrationResult:
        if coin_info is None:
            return CalibrationResult(
                status="failed",
                detected_coin_diameter_px=None,
                verified_coin_diameter_mm=self.verified_coin_diameter_mm,
                pixels_per_mm=None,
                physical_units_available=False,
                notes="Coin was not detected in image. Physical calibration unavailable; report in pixel units only.",
            )

        cx, cy, r_px = coin_info
        detected_diameter_px = float(r_px * 2)

        if detected_diameter_px < self.min_diameter_px or detected_diameter_px > self.max_diameter_px:
            return CalibrationResult(
                status="uncertain",
                detected_coin_diameter_px=detected_diameter_px,
                verified_coin_diameter_mm=self.verified_coin_diameter_mm,
                pixels_per_mm=None,
                physical_units_available=False,
                coin_center=(cx, cy),
                coin_radius_px=r_px,
                notes=f"Detected coin diameter ({detected_diameter_px:.1f} px) is outside expected range [{self.min_diameter_px}, {self.max_diameter_px}]. Physical units withheld.",
            )

        boundary_warning = ""
        if img_shape is not None:
            h, w = img_shape[:2]
            if cx - r_px < 20 or cx + r_px > w - 20 or cy - r_px < 20 or cy + r_px > h - 20:
                boundary_warning = "Coin candidate intersects or is very close to image boundary. "

        touching_warning = ""
        if grain_box is not None:
            gx, gy, gw, gh = grain_box
            grain_cx = gx + gw / 2.0
            grain_cy = gy + gh / 2.0
            distance = math.hypot(cx - grain_cx, cy - grain_cy)
            min_safe_dist = r_px + max(gw, gh) / 2.0
            if distance < min_safe_dist:
                touching_warning = f"Grain and coin are in close proximity or touching (center distance {distance:.1f} px < threshold {min_safe_dist:.1f} px). "

        notes = (boundary_warning + touching_warning).strip()
        if touching_warning:
            status = "uncertain"
            physical_available = False
            pixels_per_mm = None
            notes += " Potential perspective/occlusion interference; physical units withheld."
        elif boundary_warning:
            status = "uncertain"
            pixels_per_mm = None
            physical_available = False
            notes += " Partial occlusion/perspective risk due to coin boundary proximity; physical units withheld."
        else:
            status = "valid"
            pixels_per_mm = round(detected_diameter_px / self.verified_coin_diameter_mm, 4)
            physical_available = True
            notes = f"Verified scale factor: {pixels_per_mm:.2f} px/mm (Coin diameter: {detected_diameter_px:.1f} px for {self.verified_coin_diameter_mm} mm)."

        return CalibrationResult(
            status=status,
            detected_coin_diameter_px=detected_diameter_px,
            verified_coin_diameter_mm=self.verified_coin_diameter_mm,
            pixels_per_mm=pixels_per_mm,
            physical_units_available=physical_available,
            coin_center=(cx, cy),
            coin_radius_px=r_px,
            notes=notes,
        )
