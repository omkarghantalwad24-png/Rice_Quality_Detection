"""Grain segmentation and coin detection using OpenCV.

Detects ₹1 coin candidate, isolates single intact rice grain, generates
binary mask, tight crop with consistent padding, and review overlays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class DetectionResult:
    """Outcome of grain and coin detection."""

    status: str  # 'accepted', 'warning', 'rejected'
    coin_found: bool
    coin_info: Optional[Tuple[int, int, int]]  # (cx, cy, r_px)
    grain_found: bool
    grain_box: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)
    grain_area_px: Optional[float]
    grain_mask: Optional[np.ndarray]  # Full resolution binary mask
    grain_crop: Optional[np.ndarray]  # Padded RGB crop
    mask_crop: Optional[np.ndarray]   # Padded mask crop
    overlay_img: Optional[np.ndarray] # Visual review overlay
    grain_candidates_count: int = 0
    warnings: List[str] = field(default_factory=list)
    rejection_reason: str = ""


class GrainCoinDetector:
    """Detects coin reference and segments individual rice grain."""

    def __init__(
        self,
        search_scale: float = 0.25,
        gaussian_blur_kernel: int = 7,
        min_grain_area_px: int = 1500,
        max_grain_area_px: int = 60000,
        border_margin_px: int = 80,
        crop_padding_ratio: float = 0.20,
        coin_margin_factor: float = 1.30,
        primary_threshold: int = 175,
        fallback_threshold: int = 155,
    ):
        self.search_scale = search_scale
        self.gaussian_blur_kernel = gaussian_blur_kernel
        self.min_grain_area_px = min_grain_area_px
        self.max_grain_area_px = max_grain_area_px
        self.border_margin_px = border_margin_px
        self.crop_padding_ratio = crop_padding_ratio
        self.coin_margin_factor = coin_margin_factor
        self.primary_threshold = primary_threshold
        self.fallback_threshold = fallback_threshold

    def detect_coin(self, gray_img: np.ndarray) -> Optional[Tuple[int, int, int]]:
        """Detects circular coin candidate via Hough Circle Transform."""
        h, w = gray_img.shape[:2]
        small = cv2.resize(gray_img, (0, 0), fx=self.search_scale, fy=self.search_scale)
        small_blur = cv2.medianBlur(small, 9)

        # Expected radius in downscaled image: ~60 to 140 pixels
        min_r = int(60 * (min(h, w) / 2250))
        max_r = int(140 * (min(h, w) / 2250))

        circles = cv2.HoughCircles(
            small_blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=small.shape[0] // 3,
            param1=80,
            param2=30,
            minRadius=max(min_r, 40),
            maxRadius=max(max_r, 160),
        )

        if circles is None or len(circles) == 0:
            return None

        # Take primary detected circle
        c = circles[0][0]
        cx = int(round(c[0] / self.search_scale))
        cy = int(round(c[1] / self.search_scale))
        r = int(round(c[2] / self.search_scale))
        return (cx, cy, r)

    def _extract_candidates(
        self,
        blur_gray: np.ndarray,
        threshold_val: int,
        coin_info: Optional[Tuple[int, int, int]],
        h: int,
        w: int,
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """Thresholds and extracts candidate contours."""
        _, binary = cv2.threshold(blur_gray, threshold_val, 255, cv2.THRESH_BINARY)

        # Exclude coin region plus margin
        if coin_info is not None:
            cx, cy, r = coin_info
            exclude_r = int(round(r * self.coin_margin_factor))
            cv2.circle(binary, (cx, cy), exclude_r, 0, -1)

        # Exclude image boundaries
        bm = self.border_margin_px
        binary[:bm, :] = 0
        binary[h - bm :, :] = 0
        binary[:, :bm] = 0
        binary[:, w - bm :] = 0

        # Morphological opening and closing
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

        cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_candidates = []
        for c in cnts:
            area = cv2.contourArea(c)
            if self.min_grain_area_px <= area <= self.max_grain_area_px:
                valid_candidates.append(c)

        # Sort descending by area
        valid_candidates.sort(key=cv2.contourArea, reverse=True)
        return valid_candidates, cleaned

    def process(self, img_bgr: np.ndarray) -> DetectionResult:
        """Processes an image to detect coin and segment grain."""
        if img_bgr is None or img_bgr.size == 0:
            return DetectionResult(
                status="rejected",
                coin_found=False,
                coin_info=None,
                grain_found=False,
                grain_box=None,
                grain_area_px=None,
                grain_mask=None,
                grain_crop=None,
                mask_crop=None,
                overlay_img=None,
                rejection_reason="unreadable_image_array",
            )

        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Detect coin
        coin_info = self.detect_coin(gray)

        # 2. Segment grain
        k = self.gaussian_blur_kernel
        blur_gray = cv2.GaussianBlur(gray, (k, k), 0)

        candidates, cleaned_bin = self._extract_candidates(
            blur_gray, self.primary_threshold, coin_info, h, w
        )

        # If primary threshold found nothing, try fallback threshold
        if len(candidates) == 0:
            candidates, cleaned_bin = self._extract_candidates(
                blur_gray, self.fallback_threshold, coin_info, h, w
            )

        warnings: List[str] = []

        if len(candidates) == 0:
            return DetectionResult(
                status="rejected",
                coin_found=coin_info is not None,
                coin_info=coin_info,
                grain_found=False,
                grain_box=None,
                grain_area_px=None,
                grain_mask=None,
                grain_crop=None,
                mask_crop=None,
                overlay_img=None,
                grain_candidates_count=0,
                rejection_reason="no_grain_candidate_detected_in_area_range",
            )

        # Primary grain is the largest candidate
        grain_contour = candidates[0]
        grain_area = float(cv2.contourArea(grain_contour))
        gx, gy, gw, gh = cv2.boundingRect(grain_contour)
        grain_box = (gx, gy, gw, gh)

        if len(candidates) > 1:
            warnings.append(f"multiple_candidates_detected_{len(candidates)}")

        # Check proximity to coin
        if coin_info is not None:
            cx, cy, cr = coin_info
            dist_to_coin = np.hypot(cx - (gx + gw / 2), cy - (gy + gh / 2))
            if dist_to_coin < (cr + max(gw, gh) / 2):
                warnings.append("grain_touches_or_overlaps_coin")

        # 3. Create full-resolution binary mask
        grain_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(grain_mask, [grain_contour], -1, 255, -1)

        # 4. Extract padded crop
        pad = int(round(max(gw, gh) * self.crop_padding_ratio))
        x1 = max(0, gx - pad)
        y1 = max(0, gy - pad)
        x2 = min(w, gx + gw + pad)
        y2 = min(h, gy + gh + pad)

        grain_crop = img_bgr[y1:y2, x1:x2].copy()
        mask_crop = grain_mask[y1:y2, x1:x2].copy()

        # 5. Create review overlay (downscaled to max 1200px width for fast inspection)
        overlay_scale = min(1.0, 1200.0 / w)
        disp_w = int(round(w * overlay_scale))
        disp_h = int(round(h * overlay_scale))

        disp_img = cv2.resize(img_bgr, (disp_w, disp_h))
        disp_mask = cv2.resize(grain_mask, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)

        # Red tint on grain mask
        color_mask = np.zeros_like(disp_img)
        color_mask[:, :, 2] = disp_mask  # Red channel
        disp_overlay = cv2.addWeighted(disp_img, 0.82, color_mask, 0.35, 0)

        # Draw coin circle (green)
        if coin_info is not None:
            cx, cy, cr = coin_info
            dcx, dcy, dcr = int(cx * overlay_scale), int(cy * overlay_scale), int(cr * overlay_scale)
            cv2.circle(disp_overlay, (dcx, dcy), dcr, (0, 255, 0), 2)
            cv2.putText(
                disp_overlay,
                f"Coin d={cr*2}px",
                (dcx - 40, dcy - dcr - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        # Draw grain bounding box (cyan)
        dgx = int(gx * overlay_scale)
        dgy = int(gy * overlay_scale)
        dgw = int(gw * overlay_scale)
        dgh = int(gh * overlay_scale)
        cv2.rectangle(disp_overlay, (dgx, dgy), (dgx + dgw, dgy + dgh), (255, 255, 0), 2)
        cv2.putText(
            disp_overlay,
            f"Grain ({gw}x{gh}px)",
            (dgx, max(15, dgy - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

        status = "warning" if len(warnings) > 0 else "accepted"

        return DetectionResult(
            status=status,
            coin_found=coin_info is not None,
            coin_info=coin_info,
            grain_found=True,
            grain_box=grain_box,
            grain_area_px=grain_area,
            grain_mask=grain_mask,
            grain_crop=grain_crop,
            mask_crop=mask_crop,
            overlay_img=disp_overlay,
            grain_candidates_count=len(candidates),
            warnings=warnings,
            rejection_reason="",
        )
