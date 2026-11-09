"""Rice grain morphological feature extraction service for DhanyaDrishti AI.

Implements authoritative, rotation-independent individual grain geometric measurements
and strict physical calibration gating according to Phase 6.2 specifications.

Terminology:
- Primary length: "Oriented minimum-area bounding-rectangle length" (cv2.minAreaRect)
- Primary width: "Oriented minimum-area bounding-rectangle width" (cv2.minAreaRect)
- Secondary comparison: Fitted ellipse major/minor axis (cv2.fitEllipse, >= 5 points)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


# ===========================================================================
# Phase 6.2 Individual Grain Record Schema
# ===========================================================================

@dataclass
class SingleGrainRecord:
    """Authoritative individual rice grain morphological record for Phase 6.2.

    Strictly complies with the Phase 6.2 schema (26 required fields).
    """

    candidate_id: str
    measurement_status: str              # 'MEASURED', 'REVIEW_REQUIRED', 'INVALID_CONTOUR', 'DEGENERATE_GEOMETRY'
    is_touching_ambiguous: bool
    measurement_review_required: bool
    centroid_x: float
    centroid_y: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    major_axis_px: float                 # Oriented minimum-area bounding-rectangle length
    minor_axis_px: float                 # Oriented minimum-area bounding-rectangle width
    area_px: float                       # Contour area
    perimeter_px: float                  # Contour perimeter
    aspect_ratio: float                  # major_axis_px / minor_axis_px
    circularity: float                   # 4 * pi * area / perimeter²
    solidity: float                      # area / convex_hull_area
    extent: float                        # area / rotated_rectangle_area
    orientation_deg: float               # Major-axis angle [-90.0, 90.0) degrees relative to horizontal
    ellipse_major_axis_px: Optional[float]
    ellipse_minor_axis_px: Optional[float]
    calibration_status: str              # 'VALID', 'UNCERTAIN', 'FAILED', 'ABSENT'
    physical_units_available: bool
    major_axis_mm: Optional[float] = None
    minor_axis_mm: Optional[float] = None
    area_mm2: Optional[float] = None
    perimeter_mm: Optional[float] = None

    # Internal geometry cached for inspection rendering (excluded from CSV serialization)
    contour: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    rotated_box_points: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to dictionary matching the strict 26-field Phase 6.2 CSV schema."""
        return {
            "candidate_id": self.candidate_id,
            "measurement_status": self.measurement_status,
            "is_touching_ambiguous": self.is_touching_ambiguous,
            "measurement_review_required": self.measurement_review_required,
            "centroid_x": round(self.centroid_x, 2),
            "centroid_y": round(self.centroid_y, 2),
            "bbox_x": int(self.bbox_x),
            "bbox_y": int(self.bbox_y),
            "bbox_w": int(self.bbox_w),
            "bbox_h": int(self.bbox_h),
            "major_axis_px": round(self.major_axis_px, 2),
            "minor_axis_px": round(self.minor_axis_px, 2),
            "area_px": round(self.area_px, 1),
            "perimeter_px": round(self.perimeter_px, 2),
            "aspect_ratio": round(self.aspect_ratio, 3),
            "circularity": round(self.circularity, 4),
            "solidity": round(self.solidity, 4),
            "extent": round(self.extent, 4),
            "orientation_deg": round(self.orientation_deg, 2),
            "ellipse_major_axis_px": round(self.ellipse_major_axis_px, 2) if self.ellipse_major_axis_px is not None else None,
            "ellipse_minor_axis_px": round(self.ellipse_minor_axis_px, 2) if self.ellipse_minor_axis_px is not None else None,
            "calibration_status": self.calibration_status,
            "physical_units_available": self.physical_units_available,
            "major_axis_mm": round(self.major_axis_mm, 3) if self.major_axis_mm is not None else None,
            "minor_axis_mm": round(self.minor_axis_mm, 3) if self.minor_axis_mm is not None else None,
            "area_mm2": round(self.area_mm2, 3) if self.area_mm2 is not None else None,
            "perimeter_mm": round(self.perimeter_mm, 3) if self.perimeter_mm is not None else None,
        }


# ===========================================================================
# Phase 6.2 Morphology Measurement Engine
# ===========================================================================

class IndividualGrainMorphologyExtractor:
    """Extracts authoritative morphological measurements for individual rice grains."""

    @staticmethod
    def calculate_orientation_deg(contour: np.ndarray) -> float:
        """Calculate rotation-independent major-axis angle in degrees relative to horizontal x-axis.

        Convention: Angle of the oriented bounding box's longer side relative to the positive
        horizontal axis, normalized to [-90.0, 90.0) degrees.
        0.0° = horizontal, 90.0° / -90.0° = vertical.
        """
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        e0 = box[1] - box[0]
        e1 = box[2] - box[1]
        len0 = float(np.linalg.norm(e0))
        len1 = float(np.linalg.norm(e1))
        v_maj = e0 if len0 >= len1 else e1

        angle_deg = math.degrees(math.atan2(float(v_maj[1]), float(v_maj[0])))
        while angle_deg < -90.0:
            angle_deg += 180.0
        while angle_deg >= 90.0:
            angle_deg -= 180.0
        return float(angle_deg)

    def extract_record(
        self,
        contour: np.ndarray,
        candidate_id: str,
        is_touching_ambiguous: bool = False,
        calibration_result: Optional[Any] = None,
    ) -> SingleGrainRecord:
        """Extract authoritative geometric measurements for a single grain contour.

        Args:
            contour: OpenCV contour point array (N, 1, 2) or (N, 2).
            candidate_id: Grain identifier (e.g. 'GRAIN_001').
            is_touching_ambiguous: Whether candidate touched watershed boundary ridge.
            calibration_result: Optional StrictCalibrationResult from calibrator.

        Returns:
            SingleGrainRecord with complete geometric and calibrated physical metrics.
        """
        # 1. Guard against empty or invalid contours
        if contour is None or len(contour) < 3:
            return self._create_invalid_record(
                candidate_id=candidate_id,
                is_touching_ambiguous=is_touching_ambiguous,
                status="INVALID_CONTOUR",
                calibration_result=calibration_result,
            )

        # Ensure correct contour format (N, 1, 2) int32
        cnt = contour.astype(np.int32)
        if cnt.ndim == 2:
            cnt = cnt.reshape((-1, 1, 2))

        # Basic scalar metrics
        area_px = float(cv2.contourArea(cnt))
        perimeter_px = float(cv2.arcLength(cnt, closed=True))

        # Guard against zero area or degenerate perimeter
        if area_px <= 0.0 or perimeter_px <= 0.0:
            return self._create_invalid_record(
                candidate_id=candidate_id,
                is_touching_ambiguous=is_touching_ambiguous,
                status="INVALID_CONTOUR",
                calibration_result=calibration_result,
                contour=cnt,
            )

        # 2. Primary Length and Width: Oriented Minimum-Area Rotated Rectangle
        rect = cv2.minAreaRect(cnt)
        (rcx, rcy), (rw, rh), _ = rect
        major_axis_px = float(max(rw, rh))
        minor_axis_px = float(min(rw, rh))

        if minor_axis_px <= 0.0:
            return self._create_invalid_record(
                candidate_id=candidate_id,
                is_touching_ambiguous=is_touching_ambiguous,
                status="DEGENERATE_GEOMETRY",
                calibration_result=calibration_result,
                contour=cnt,
            )

        box_points = cv2.boxPoints(rect)

        # 3. Secondary Ellipse Comparison
        ellipse_major_px: Optional[float] = None
        ellipse_minor_px: Optional[float] = None
        if len(cnt) >= 5:
            try:
                (_, _), (d1, d2), _ = cv2.fitEllipse(cnt)
                ellipse_major_px = float(max(d1, d2))
                ellipse_minor_px = float(min(d1, d2))
            except cv2.error:
                ellipse_major_px = None
                ellipse_minor_px = None

        # 4. Dimensionless shape descriptors
        aspect_ratio = float(major_axis_px / minor_axis_px)
        circularity = float(4.0 * math.pi * area_px / (perimeter_px ** 2))

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area_px / hull_area) if hull_area > 0.0 else 1.0

        rotated_rect_area = major_axis_px * minor_axis_px
        extent = float(area_px / rotated_rect_area) if rotated_rect_area > 0.0 else 0.0

        # Orientation angle
        orientation_deg = self.calculate_orientation_deg(cnt)

        # Centroid and bounding box
        M = cv2.moments(cnt)
        if abs(M["m00"]) > 1e-5:
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
        else:
            cx = float(rcx)
            cy = float(rcy)

        bx, by, bw, bh = cv2.boundingRect(cnt)

        # 5. Measurement Status Evaluation
        if is_touching_ambiguous:
            measurement_status = "REVIEW_REQUIRED"
            measurement_review_required = True
        else:
            measurement_status = "MEASURED"
            measurement_review_required = False

        # 6. Physical Calibration Scaling
        cal_status_str = "UNCERTAIN"
        physical_available = False
        major_axis_mm: Optional[float] = None
        minor_axis_mm: Optional[float] = None
        area_mm2: Optional[float] = None
        perimeter_mm: Optional[float] = None

        if calibration_result is not None:
            cal_status_val = (
                calibration_result.status.value
                if hasattr(calibration_result.status, "value")
                else str(calibration_result.status)
            )
            cal_status_str = cal_status_val
            physical_available = bool(calibration_result.physical_units_available)

            if physical_available and calibration_result.pixels_per_mm and calibration_result.pixels_per_mm > 0.0:
                scale = float(calibration_result.pixels_per_mm)
                scale2 = scale * scale
                major_axis_mm = float(major_axis_px / scale)
                minor_axis_mm = float(minor_axis_px / scale)
                area_mm2 = float(area_px / scale2)
                perimeter_mm = float(perimeter_px / scale)

        return SingleGrainRecord(
            candidate_id=candidate_id,
            measurement_status=measurement_status,
            is_touching_ambiguous=is_touching_ambiguous,
            measurement_review_required=measurement_review_required,
            centroid_x=cx,
            centroid_y=cy,
            bbox_x=bx,
            bbox_y=by,
            bbox_w=bw,
            bbox_h=bh,
            major_axis_px=major_axis_px,
            minor_axis_px=minor_axis_px,
            area_px=area_px,
            perimeter_px=perimeter_px,
            aspect_ratio=aspect_ratio,
            circularity=circularity,
            solidity=solidity,
            extent=extent,
            orientation_deg=orientation_deg,
            ellipse_major_axis_px=ellipse_major_px,
            ellipse_minor_axis_px=ellipse_minor_px,
            calibration_status=cal_status_str,
            physical_units_available=physical_available,
            major_axis_mm=major_axis_mm,
            minor_axis_mm=minor_axis_mm,
            area_mm2=area_mm2,
            perimeter_mm=perimeter_mm,
            contour=cnt,
            rotated_box_points=box_points,
        )

    def _create_invalid_record(
        self,
        candidate_id: str,
        is_touching_ambiguous: bool,
        status: str,
        calibration_result: Optional[Any],
        contour: Optional[np.ndarray] = None,
    ) -> SingleGrainRecord:
        """Create a safe record for degenerate or unmeasurable contours."""
        cal_status_str = "UNCERTAIN"
        if calibration_result is not None:
            cal_status_str = (
                calibration_result.status.value
                if hasattr(calibration_result.status, "value")
                else str(calibration_result.status)
            )

        return SingleGrainRecord(
            candidate_id=candidate_id,
            measurement_status=status,
            is_touching_ambiguous=is_touching_ambiguous,
            measurement_review_required=True,
            centroid_x=0.0,
            centroid_y=0.0,
            bbox_x=0,
            bbox_y=0,
            bbox_w=0,
            bbox_h=0,
            major_axis_px=0.0,
            minor_axis_px=0.0,
            area_px=0.0,
            perimeter_px=0.0,
            aspect_ratio=0.0,
            circularity=0.0,
            solidity=0.0,
            extent=0.0,
            orientation_deg=0.0,
            ellipse_major_axis_px=None,
            ellipse_minor_axis_px=None,
            calibration_status=cal_status_str,
            physical_units_available=False,
            major_axis_mm=None,
            minor_axis_mm=None,
            area_mm2=None,
            perimeter_mm=None,
            contour=contour if contour is not None else np.array([]),
            rotated_box_points=np.array([]),
        )


# ===========================================================================
# Phase 6.2 Inspection Overlay Generator
# ===========================================================================

def draw_phase6_measurement_overlay(
    image_bgr: np.ndarray,
    records: List[SingleGrainRecord],
    coin_info: Optional[Tuple[int, int, int]] = None,
    coin_circularity: Optional[float] = None,
    calibration_result: Optional[Any] = None,
) -> np.ndarray:
    """Render publication-quality Phase 6.2 measurement inspection overlay.

    Annotates:
    - Original photograph.
    - Grain ID and primary oriented rotated rectangle.
    - Measured length and width in pixels (or mm if VALID).
    - Ambiguous grains highlighted with amber/orange box and REVIEW tag.
    - Reference coin highlighted in cyan with detected radius.
    - Top metadata banner displaying measurement counts and calibration status.
    """
    overlay = image_bgr.copy()
    h, w = overlay.shape[:2]

    # Colors (BGR)
    col_normal_box = (255, 200, 0)       # Cyan rotated box
    col_normal_cnt = (0, 220, 0)         # Green contour
    col_review_box = (0, 140, 255)       # Amber/Orange rotated box
    col_review_cnt = (0, 100, 255)       # Orange contour
    col_coin = (255, 230, 0)             # Bright Cyan
    col_text = (255, 255, 255)
    col_tag_bg = (20, 20, 20)

    # 1. Highlight Reference Coin
    if coin_info is not None:
        cx, cy, r = coin_info
        cv2.circle(overlay, (cx, cy), r, col_coin, 2, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), 3, col_coin, -1, cv2.LINE_AA)
        coin_tag = f"REF COIN (d={r*2}px)"
        cv2.putText(overlay, coin_tag, (cx - 55, cy - r - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col_coin, 1, cv2.LINE_AA)

    # 2. Draw Grain Contours, Rotated Rectangles, and Measurement Tags
    for g in records:
        is_review = g.measurement_review_required
        box_color = col_review_box if is_review else col_normal_box
        cnt_color = col_review_cnt if is_review else col_normal_cnt

        # Draw contour
        if len(g.contour) > 0:
            cv2.drawContours(overlay, [g.contour], -1, cnt_color, 1, cv2.LINE_AA)

        # Draw oriented minimum-area rectangle
        if len(g.rotated_box_points) > 0:
            box_int = np.int32(g.rotated_box_points)
            cv2.drawContours(overlay, [box_int], 0, box_color, 1, cv2.LINE_AA)

        # Centroid dot
        cx, cy = int(round(g.centroid_x)), int(round(g.centroid_y))
        cv2.circle(overlay, (cx, cy), 2, (0, 0, 255), -1, cv2.LINE_AA)

        # Measurement Label (ID + Length x Width in px)
        tag_id = g.candidate_id.replace("GRAIN_", "G")
        if g.physical_units_available and g.major_axis_mm is not None:
            tag_text = f"{tag_id}:{g.major_axis_mm:.1f}x{g.minor_axis_mm:.1f}mm"
        else:
            tag_text = f"{tag_id}:{g.major_axis_px:.0f}x{g.minor_axis_px:.0f}px"

        if is_review:
            tag_text += " [REV]"

        # Position label cleanly above grain centroid
        tx, ty = cx - 20, cy - 8
        (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.rectangle(overlay, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2), col_tag_bg, -1)
        text_color = (0, 200, 255) if is_review else (0, 255, 255)
        cv2.putText(overlay, tag_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, text_color, 1, cv2.LINE_AA)

    # 3. Top Metadata Banner
    banner_h = 42
    banner = overlay[:banner_h, :].copy()
    cv2.rectangle(banner, (0, 0), (w, banner_h), (25, 25, 25), -1)
    overlay[:banner_h, :] = cv2.addWeighted(banner, 0.88, overlay[:banner_h, :], 0.12, 0)

    n_total = len(records)
    n_meas = sum(1 for r in records if r.measurement_status == "MEASURED")
    n_rev = sum(1 for r in records if r.measurement_review_required)
    cal_status_str = (
        calibration_result.status.value
        if hasattr(calibration_result, "status") and hasattr(calibration_result.status, "value")
        else "UNCERTAIN"
    )

    line1 = (
        f"DhanyaDrishti AI | Phase 6.2 Morphological Measurements | "
        f"Accepted: {n_total} | Measured: {n_meas} | Review: {n_rev}"
    )
    line2 = f"Mode: PIXEL-ONLY (Unconfirmed Reference Diameter) | Calibration: {cal_status_str}"
    if calibration_result and getattr(calibration_result, "physical_units_available", False):
        scale = getattr(calibration_result, "pixels_per_mm", 0.0) or 0.0
        line2 = f"Mode: CALIBRATED ({scale:.2f} px/mm) | Calibration: VALID"

    cv2.putText(overlay, line1, (12, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(overlay, line2, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 230, 255), 1, cv2.LINE_AA)

    return overlay


# Alias for backward compatibility
draw_morphology_overlay = draw_phase6_measurement_overlay


# ===========================================================================
# Phase 3 Legacy Single-Grain Compatibility Interface
# ===========================================================================

@dataclass
class GrainMorphology:
    """Complete morphological feature record for a single rice grain (Legacy Phase 3)."""

    image_id: str
    variety_label: str
    split: str
    segmentation_status: str
    segmentation_warnings: str
    calibration_status: str
    pixels_per_mm: Optional[float]
    physical_units_available: bool
    quality_status: str
    quality_warnings: str
    area_px: float
    perimeter_px: float
    major_axis_px: float
    minor_axis_px: float
    equivalent_diameter_px: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    min_area_rect_len_px: float
    min_area_rect_width_px: float
    aspect_ratio: float
    circularity: float
    solidity: float
    extent: float
    oriented_extent: float
    orientation_deg: float
    hull_area_px: float
    centroid_x: float
    centroid_y: float
    area_mm2: Optional[float]
    perimeter_mm: Optional[float]
    major_axis_mm: Optional[float]
    minor_axis_mm: Optional[float]
    equivalent_diameter_mm: Optional[float]
    min_area_rect_len_mm: Optional[float]
    min_area_rect_width_mm: Optional[float]
    morphology_warning: str
    is_valid_morphology: bool
    review_notes: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MorphologyExtractor:
    """Extracts geometric and calibrated morphological features from binary masks (Legacy Phase 3)."""

    def __init__(
        self,
        min_valid_area_px: float = 1000.0,
        max_valid_area_px: float = 80000.0,
        min_aspect_ratio: float = 1.2,
        max_aspect_ratio: float = 8.0,
        min_solidity: float = 0.50,
        max_solidity: float = 1.05,
    ):
        self.min_valid_area_px = min_valid_area_px
        self.max_valid_area_px = max_valid_area_px
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_solidity = min_solidity
        self.max_solidity = max_solidity

    def extract_from_mask(
        self,
        mask: np.ndarray,
        pixels_per_mm: Optional[float] = None,
        calibration_status: str = "uncertain",
        image_id: str = "",
        variety_label: str = "",
        split: str = "train",
        segmentation_status: str = "accepted",
        segmentation_warnings: str = "none_detected",
        quality_status: str = "passed",
        quality_warnings: str = "none_detected",
    ) -> GrainMorphology:
        warnings: List[str] = []
        is_valid = True

        if mask is None or mask.size == 0 or mask.ndim != 2:
            return self._create_empty_record(
                image_id=image_id,
                variety_label=variety_label,
                split=split,
                segmentation_status=segmentation_status,
                segmentation_warnings=segmentation_warnings,
                calibration_status=calibration_status,
                pixels_per_mm=pixels_per_mm,
                quality_status=quality_status,
                quality_warnings=quality_warnings,
                warning="empty_or_invalid_mask",
            )

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return self._create_empty_record(
                image_id=image_id,
                variety_label=variety_label,
                split=split,
                segmentation_status=segmentation_status,
                segmentation_warnings=segmentation_warnings,
                calibration_status=calibration_status,
                pixels_per_mm=pixels_per_mm,
                quality_status=quality_status,
                quality_warnings=quality_warnings,
                warning="no_contours_found",
            )

        primary_contour = max(contours, key=cv2.contourArea)
        area_px = float(cv2.contourArea(primary_contour))

        if area_px <= 0.0:
            nonzero_count = float(np.count_nonzero(mask))
            if nonzero_count > 0:
                area_px = nonzero_count
                warnings.append("contour_area_zero_fallback_to_pixel_count")
            else:
                return self._create_empty_record(
                    image_id=image_id,
                    variety_label=variety_label,
                    split=split,
                    segmentation_status=segmentation_status,
                    segmentation_warnings=segmentation_warnings,
                    calibration_status=calibration_status,
                    pixels_per_mm=pixels_per_mm,
                    quality_status=quality_status,
                    quality_warnings=quality_warnings,
                    warning="zero_pixel_area",
                )

        perimeter_px = float(cv2.arcLength(primary_contour, closed=True))
        if perimeter_px <= 0.0:
            perimeter_px = 1.0
            warnings.append("zero_perimeter_clamped")
            is_valid = False

        M = cv2.moments(primary_contour)
        if abs(M["m00"]) > 1e-5:
            centroid_x = float(M["m10"] / M["m00"])
            centroid_y = float(M["m01"] / M["m00"])
        else:
            centroid_x = 0.0
            centroid_y = 0.0
            warnings.append("degenerate_moments_zero_centroid")

        (rcx, rcy), (rw, rh), rect_angle = cv2.minAreaRect(primary_contour)
        min_area_rect_len_px = float(max(rw, rh))
        min_area_rect_width_px = float(min(rw, rh))

        bx, by, bw, bh = cv2.boundingRect(primary_contour)
        bbox_area = float(bw * bh)

        if len(primary_contour) >= 5:
            try:
                (ecx, ecy), (d1, d2), ellipse_angle = cv2.fitEllipse(primary_contour)
                major_axis_px = float(max(d1, d2))
                minor_axis_px = float(min(d1, d2))
                orientation_deg = float(ellipse_angle)
            except cv2.error:
                major_axis_px = min_area_rect_len_px
                minor_axis_px = min_area_rect_width_px
                orientation_deg = float(rect_angle)
                warnings.append("fit_ellipse_failed_fallback_to_min_area_rect")
        else:
            major_axis_px = min_area_rect_len_px
            minor_axis_px = min_area_rect_width_px
            orientation_deg = float(rect_angle)
            warnings.append("less_than_5_contour_points")

        if minor_axis_px <= 1e-4:
            minor_axis_px = 1.0
            warnings.append("degenerate_minor_axis_clamped")
            is_valid = False

        aspect_ratio = float(major_axis_px / minor_axis_px)
        circularity = float(4.0 * math.pi * area_px / (perimeter_px ** 2))

        hull = cv2.convexHull(primary_contour)
        hull_area_px = float(cv2.contourArea(hull))
        solidity = float(area_px / hull_area_px) if hull_area_px > 0.0 else 1.0

        extent = float(area_px / bbox_area) if bbox_area > 0.0 else 0.0
        oriented_rect_area = min_area_rect_len_px * min_area_rect_width_px
        oriented_extent = float(area_px / oriented_rect_area) if oriented_rect_area > 0.0 else 0.0
        equivalent_diameter_px = float(math.sqrt(4.0 * area_px / math.pi))

        has_physical = (
            calibration_status == "valid"
            and pixels_per_mm is not None
            and not math.isnan(pixels_per_mm)
            and not math.isinf(pixels_per_mm)
            and pixels_per_mm > 0.0
        )

        if has_physical:
            scale = float(pixels_per_mm)
            scale2 = scale * scale
            area_mm2 = float(area_px / scale2)
            perimeter_mm = float(perimeter_px / scale)
            major_axis_mm = float(major_axis_px / scale)
            minor_axis_mm = float(minor_axis_px / scale)
            equivalent_diameter_mm = float(equivalent_diameter_px / scale)
            min_area_rect_len_mm = float(min_area_rect_len_px / scale)
            min_area_rect_width_mm = float(min_area_rect_width_px / scale)
        else:
            area_mm2 = None
            perimeter_mm = None
            major_axis_mm = None
            minor_axis_mm = None
            equivalent_diameter_mm = None
            min_area_rect_len_mm = None
            min_area_rect_width_mm = None

        return GrainMorphology(
            image_id=image_id,
            variety_label=variety_label,
            split=split,
            segmentation_status=segmentation_status,
            segmentation_warnings=segmentation_warnings,
            calibration_status=calibration_status,
            pixels_per_mm=pixels_per_mm if has_physical else None,
            physical_units_available=has_physical,
            quality_status=quality_status,
            quality_warnings=quality_warnings,
            area_px=round(area_px, 2),
            perimeter_px=round(perimeter_px, 2),
            major_axis_px=round(major_axis_px, 2),
            minor_axis_px=round(minor_axis_px, 2),
            equivalent_diameter_px=round(equivalent_diameter_px, 2),
            bbox_x=int(bx),
            bbox_y=int(by),
            bbox_w=int(bw),
            bbox_h=int(bh),
            min_area_rect_len_px=round(min_area_rect_len_px, 2),
            min_area_rect_width_px=round(min_area_rect_width_px, 2),
            aspect_ratio=round(aspect_ratio, 3),
            circularity=round(circularity, 3),
            solidity=round(solidity, 3),
            extent=round(extent, 3),
            oriented_extent=round(oriented_extent, 3),
            orientation_deg=round(orientation_deg, 2),
            hull_area_px=round(hull_area_px, 2),
            centroid_x=round(centroid_x, 2),
            centroid_y=round(centroid_y, 2),
            area_mm2=round(area_mm2, 4) if area_mm2 is not None else None,
            perimeter_mm=round(perimeter_mm, 3) if perimeter_mm is not None else None,
            major_axis_mm=round(major_axis_mm, 3) if major_axis_mm is not None else None,
            minor_axis_mm=round(minor_axis_mm, 3) if minor_axis_mm is not None else None,
            equivalent_diameter_mm=round(equivalent_diameter_mm, 3) if equivalent_diameter_mm is not None else None,
            min_area_rect_len_mm=round(min_area_rect_len_mm, 3) if min_area_rect_len_mm is not None else None,
            min_area_rect_width_mm=round(min_area_rect_width_mm, 3) if min_area_rect_width_mm is not None else None,
            morphology_warning=";".join(warnings) if warnings else "none_detected",
            is_valid_morphology=is_valid,
            review_notes="",
        )

    def _create_empty_record(self, **kwargs) -> GrainMorphology:
        return GrainMorphology(
            image_id=kwargs.get("image_id", ""),
            variety_label=kwargs.get("variety_label", ""),
            split=kwargs.get("split", ""),
            segmentation_status=kwargs.get("segmentation_status", "failed"),
            segmentation_warnings=kwargs.get("segmentation_warnings", "none"),
            calibration_status=kwargs.get("calibration_status", "uncertain"),
            pixels_per_mm=None,
            physical_units_available=False,
            quality_status=kwargs.get("quality_status", "failed"),
            quality_warnings=kwargs.get("quality_warnings", "none"),
            area_px=0.0,
            perimeter_px=0.0,
            major_axis_px=0.0,
            minor_axis_px=0.0,
            equivalent_diameter_px=0.0,
            bbox_x=0,
            bbox_y=0,
            bbox_w=0,
            bbox_h=0,
            min_area_rect_len_px=0.0,
            min_area_rect_width_px=0.0,
            aspect_ratio=0.0,
            circularity=0.0,
            solidity=0.0,
            extent=0.0,
            oriented_extent=0.0,
            orientation_deg=0.0,
            hull_area_px=0.0,
            centroid_x=0.0,
            centroid_y=0.0,
            area_mm2=None,
            perimeter_mm=None,
            major_axis_mm=None,
            minor_axis_mm=None,
            equivalent_diameter_mm=None,
            min_area_rect_len_mm=None,
            min_area_rect_width_mm=None,
            morphology_warning=kwargs.get("warning", "empty"),
            is_valid_morphology=False,
            review_notes="Empty or degenerate mask",
        )
