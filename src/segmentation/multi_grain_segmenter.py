"""Multi-grain watershed segmentation and candidate audit logging engine.

Phase 6.1 foundational module for DhanyaDrishti AI.
Segments multiple rice grains from a single photograph, separates conjoined grains
using Euclidean distance transform and marker-controlled watershed, classifies candidates
under an explicit rejection taxonomy, and generates numbered visual inspection overlays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import pandas as pd
import yaml


@dataclass
class CandidateRecord:
    """Detailed record for a segmented grain candidate (accepted or rejected)."""

    candidate_id: str               # e.g., 'GRAIN_001' or 'REJ_001'
    status: str                     # 'ACCEPTED' or 'REJECTED'
    rejection_reason: str           # 'NONE', 'REJECT_TOO_SMALL', 'REJECT_TOO_LARGE', etc.
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    centroid_x: float
    centroid_y: float
    area_px: float
    perimeter_px: float
    major_axis_px: float            # From cv2.minAreaRect
    minor_axis_px: float            # From cv2.minAreaRect
    aspect_ratio: float             # major / minor
    solidity: float                 # area / convex_hull_area
    circularity: float              # 4 * pi * area / perimeter²
    is_touching_ambiguous: bool     # True if touching watershed partition boundary
    contour: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to dictionary for tabular logging."""
        return {
            "candidate_id": self.candidate_id,
            "status": self.status,
            "rejection_reason": self.rejection_reason,
            "bbox_x": self.bbox_x,
            "bbox_y": self.bbox_y,
            "bbox_w": self.bbox_w,
            "bbox_h": self.bbox_h,
            "centroid_x": round(self.centroid_x, 2),
            "centroid_y": round(self.centroid_y, 2),
            "area_px": round(self.area_px, 1),
            "perimeter_px": round(self.perimeter_px, 2),
            "major_axis_px": round(self.major_axis_px, 2),
            "minor_axis_px": round(self.minor_axis_px, 2),
            "aspect_ratio": round(self.aspect_ratio, 3),
            "solidity": round(self.solidity, 4),
            "circularity": round(self.circularity, 4),
            "is_touching_ambiguous": self.is_touching_ambiguous,
        }


@dataclass
class SegmentationResult:
    """Outcome of multi-grain segmentation and candidate logging."""

    image_path: Optional[str]
    image_shape: Tuple[int, int, int]
    coin_detected: bool
    coin_info: Optional[Tuple[int, int, int]]       # (cx, cy, r_px)
    coin_circularity: Optional[float]
    total_candidates: int
    accepted_count: int
    rejected_count: int
    rejection_breakdown: Dict[str, int]
    candidates: List[CandidateRecord]
    accepted_grains: List[CandidateRecord]
    rejected_candidates: List[CandidateRecord]
    labeled_mask: np.ndarray = field(repr=False)
    overlay_image: np.ndarray = field(repr=False)

    def to_dataframe(self) -> pd.DataFrame:
        """Export all candidates to a pandas DataFrame."""
        rows = [c.to_dict() for c in self.candidates]
        return pd.DataFrame(rows)

    def save_audit_log(self, csv_path: Union[str, Path]) -> Path:
        """Save structured candidate audit log to CSV."""
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(path, index=False, encoding="utf-8")
        return path

    def save_overlay(self, image_path: Union[str, Path]) -> Path:
        """Save rendered numbered visual overlay to image file."""
        path = Path(image_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), self.overlay_image)
        return path


class MultiGrainSegmenter:
    """Adaptive multi-grain segmentation engine using marker-controlled watershed."""

    DEFAULT_CONFIG: Dict[str, Any] = {
        "preprocessing": {
            "enable_clahe": True,
            "clahe_clip_limit": 2.0,
            "clahe_tile_grid_size": [8, 8],
            "gaussian_blur_ksize": 5,
            "gaussian_blur_sigma": 0.0,
        },
        "calibration": {
            "enable_coin_detection": True,
            "min_coin_area_px": 15000,
            "min_coin_circularity": 0.75,
            "coin_mask_margin_factor": 1.15,
        },
        "binarization": {
            "method": "otsu",
            "morph_open_ksize": 3,
            "border_margin_px": 15,
        },
        "watershed": {
            "enable_watershed": True,
            "dist_transform_type": "DIST_L2",
            "dist_transform_mask_size": 5,
            "peak_threshold_rel": 0.38,
            "bg_dilate_iterations": 2,
        },
        "grain_filtering": {
            "min_area_px": 300,
            "max_area_px": 10000,
            "min_solidity": 0.78,
            "min_aspect_ratio": 1.40,
            "border_margin_px": 6,
        },
        "visualization": {
            "overlay_alpha": 0.55,
            "contour_thickness": 2,
            "box_thickness": 1,
            "font_scale": 0.42,
            "font_thickness": 1,
            "colors": {
                "accepted": [0, 215, 0],       # Green (BGR)
                "rejected": [0, 140, 255],     # Orange (BGR)
                "coin": [255, 200, 0],         # Cyan (BGR)
                "text": [255, 255, 255],
                "text_bg": [20, 20, 20],
            },
        },
    }

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initialize segmenter with optional config dict or YAML path."""
        self.config = self._merge_config(config, config_path)

    def _merge_config(
        self,
        config: Optional[Dict[str, Any]],
        config_path: Optional[Union[str, Path]],
    ) -> Dict[str, Any]:
        """Load and merge user config with defaults."""
        merged = dict(self.DEFAULT_CONFIG)
        if config_path and Path(config_path).exists():
            with open(config_path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if isinstance(v, dict) and k in merged:
                            merged[k] = {**merged[k], **v}
                        else:
                            merged[k] = v
        if config and isinstance(config, dict):
            for k, v in config.items():
                if isinstance(v, dict) and k in merged:
                    merged[k] = {**merged[k], **v}
                else:
                    merged[k] = v
        return merged

    def segment(self, image_input: Union[str, Path, np.ndarray]) -> SegmentationResult:
        """Execute full multi-grain watershed segmentation and candidate logging.

        Args:
            image_input: File path string, Path object, or BGR numpy array.

        Returns:
            SegmentationResult containing candidate audit records and visual overlay.
        """
        image_path: Optional[str] = None
        if isinstance(image_input, (str, Path)):
            image_path = str(image_input)
            img = cv2.imread(image_path)
            if img is None:
                raise FileNotFoundError(f"Failed to load image from: {image_path}")
        elif isinstance(image_input, np.ndarray):
            img = image_input.copy()
        else:
            raise TypeError(f"Unsupported image_input type: {type(image_input)}")

        h, w = img.shape[:2]

        # 1. Preprocessing & Binarization
        cl_gray, blur_gray, thresh_mask = self._preprocess_and_binarize(img)

        # 2. Reference Coin Isolation & Masking
        coin_found, coin_info, coin_circ, coin_mask = self._detect_coin(thresh_mask, h, w)

        # 3. Clean Rice Mask (Subtract coin & apply border guards)
        rice_mask = cv2.bitwise_and(thresh_mask, thresh_mask, mask=cv2.bitwise_not(coin_mask))
        bm = self.config["binarization"].get("border_margin_px", 15)
        if bm > 0:
            rice_mask[:bm, :] = 0
            rice_mask[-bm:, :] = 0
            rice_mask[:, :bm] = 0
            rice_mask[:, -bm:] = 0

        # Morphological opening to suppress fine boundary spurs
        open_k = self.config["binarization"].get("morph_open_ksize", 3)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        rice_mask = cv2.morphologyEx(rice_mask, cv2.MORPH_OPEN, kernel)

        # 4. Touching Grain Separation via Marker-Controlled Watershed
        markers, watershed_boundaries = self._apply_watershed(img, rice_mask, kernel)

        # 5. Candidate Extraction, Filtering, and Audit Categorization
        candidates = self._extract_candidates(markers, watershed_boundaries, h, w)

        # Sort accepted grains spatially: top-to-bottom, left-to-right
        accepted = [c for c in candidates if c.status == "ACCEPTED"]
        rejected = [c for c in candidates if c.status == "REJECTED"]

        accepted.sort(key=lambda c: (round(c.centroid_y / 30.0), c.centroid_x))
        # Re-index accepted grains sequentially
        for idx, grain in enumerate(accepted, start=1):
            grain.candidate_id = f"GRAIN_{idx:03d}"

        all_candidates = accepted + rejected

        # Rejection breakdown
        rejection_breakdown: Dict[str, int] = {}
        for r in rejected:
            rejection_breakdown[r.rejection_reason] = rejection_breakdown.get(r.rejection_reason, 0) + 1

        # 6. Render Numbered Inspection Overlay
        overlay = self._render_overlay(img, all_candidates, coin_info, coin_circ)

        return SegmentationResult(
            image_path=image_path,
            image_shape=(h, w, img.shape[2] if len(img.shape) > 2 else 1),
            coin_detected=coin_found,
            coin_info=coin_info,
            coin_circularity=coin_circ if coin_found else None,
            total_candidates=len(all_candidates),
            accepted_count=len(accepted),
            rejected_count=len(rejected),
            rejection_breakdown=rejection_breakdown,
            candidates=all_candidates,
            accepted_grains=accepted,
            rejected_candidates=rejected,
            labeled_mask=markers,
            overlay_image=overlay,
        )

    def _preprocess_and_binarize(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply CLAHE, Gaussian smoothing, and adaptive thresholding."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        prep_cfg = self.config["preprocessing"]
        if prep_cfg.get("enable_clahe", True):
            clip = prep_cfg.get("clahe_clip_limit", 2.0)
            tiles = tuple(prep_cfg.get("clahe_tile_grid_size", [8, 8]))
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
            cl_gray = clahe.apply(gray)
        else:
            cl_gray = gray.copy()

        ksize = prep_cfg.get("gaussian_blur_ksize", 5)
        sigma = prep_cfg.get("gaussian_blur_sigma", 0.0)
        blur_gray = cv2.GaussianBlur(cl_gray, (ksize, ksize), sigma)

        # Otsu thresholding
        _, thresh = cv2.threshold(blur_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cl_gray, blur_gray, thresh

    def _detect_coin(
        self, thresh_mask: np.ndarray, h: int, w: int
    ) -> Tuple[bool, Optional[Tuple[int, int, int]], float, np.ndarray]:
        """Detect reference coin candidate and generate circular exclusion mask."""
        coin_cfg = self.config["calibration"]
        coin_mask = np.zeros((h, w), dtype=np.uint8)

        if not coin_cfg.get("enable_coin_detection", True):
            return False, None, 0.0, coin_mask

        min_area = coin_cfg.get("min_coin_area_px", 15000)
        min_circ = coin_cfg.get("min_coin_circularity", 0.75)
        margin_factor = coin_cfg.get("coin_mask_margin_factor", 1.15)

        contours, _ = cv2.findContours(thresh_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            a = cv2.contourArea(c)
            if a >= min_area:
                p = cv2.arcLength(c, True)
                circ = (4.0 * np.pi * a) / (p ** 2) if p > 0 else 0.0
                if circ >= min_circ:
                    (cx, cy), radius = cv2.minEnclosingCircle(c)
                    coin_info = (int(round(cx)), int(round(cy)), int(round(radius)))
                    mask_radius = int(round(radius * margin_factor))
                    cv2.circle(coin_mask, (coin_info[0], coin_info[1]), mask_radius, 255, -1)
                    return True, coin_info, circ, coin_mask

        return False, None, 0.0, coin_mask

    def _apply_watershed(
        self, img: np.ndarray, rice_mask: np.ndarray, kernel: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Perform distance transform and marker-controlled watershed segmentation."""
        ws_cfg = self.config["watershed"]

        # Euclidean distance transform
        dist = cv2.distanceTransform(rice_mask, cv2.DIST_L2, ws_cfg.get("dist_transform_mask_size", 5))

        # Peak extraction for sure foreground
        peak_rel = ws_cfg.get("peak_threshold_rel", 0.38)
        max_dist = dist.max() if dist.size > 0 else 0.0
        if max_dist > 0:
            _, sure_fg = cv2.threshold(dist, peak_rel * max_dist, 255, cv2.THRESH_BINARY)
            sure_fg = np.uint8(sure_fg)
        else:
            sure_fg = np.zeros_like(rice_mask)

        # Sure background
        bg_iter = ws_cfg.get("bg_dilate_iterations", 2)
        sure_bg = cv2.dilate(rice_mask, kernel, iterations=bg_iter)
        unknown = cv2.subtract(sure_bg, sure_fg)

        # Connected component markers
        num_markers, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        # Run watershed
        markers = cv2.watershed(img, markers)

        # Watershed boundary ridges have value -1
        watershed_boundaries = (markers == -1).astype(np.uint8)
        return markers, watershed_boundaries

    def _extract_candidates(
        self, markers: np.ndarray, watershed_boundaries: np.ndarray, h: int, w: int
    ) -> List[CandidateRecord]:
        """Extract individual contour candidates and categorize under rejection taxonomy."""
        filt_cfg = self.config["grain_filtering"]
        min_area = filt_cfg.get("min_area_px", 300)
        max_area = filt_cfg.get("max_area_px", 10000)
        min_solidity = filt_cfg.get("min_solidity", 0.78)
        min_aspect_ratio = filt_cfg.get("min_aspect_ratio", 1.40)
        bm = filt_cfg.get("border_margin_px", 6)

        labels = [l for l in np.unique(markers) if l > 1]
        candidates: List[CandidateRecord] = []
        rej_counter = 1

        # Precompute grain-grain watershed boundary ridges to determine genuine ambiguity.
        # A watershed ridge pixel (-1) is a true partition boundary if it is adjacent to
        # at least two distinct grain regions (label > 1). Ridges bordering only background (1)
        # are region outer boundaries and do not represent grain-grain ambiguity.
        wb = (watershed_boundaries > 0)
        dil_kernel = np.ones((3, 3), np.uint8)
        ridge_touch_count = np.zeros((h, w), dtype=np.uint8)
        label_ridge_contacts: Dict[int, np.ndarray] = {}

        for l in labels:
            mask_l_bin = (markers == l).astype(np.uint8)
            dil = cv2.dilate(mask_l_bin, dil_kernel, iterations=1)
            contact = (dil > 0) & wb
            label_ridge_contacts[l] = contact
            ridge_touch_count[contact] += 1

        grain_grain_ridges = (ridge_touch_count >= 2) & wb

        for l in labels:
            mask_l = (markers == l).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(mask_l, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue

            c = max(cnts, key=cv2.contourArea)
            area = float(cv2.contourArea(c))
            perim = float(cv2.arcLength(c, True))
            circ = float((4.0 * np.pi * area) / (perim ** 2)) if perim > 0 else 0.0

            hull = cv2.convexHull(c)
            hull_area = float(cv2.contourArea(hull))
            solidity = float(area / hull_area) if hull_area > 0 else 0.0

            # Bounding box & centroid
            bx, by, bw, bh = cv2.boundingRect(c)
            M = cv2.moments(c)
            if M["m00"] > 0:
                cx = float(M["m10"] / M["m00"])
                cy = float(M["m01"] / M["m00"])
            else:
                cx, cy = float(bx + bw / 2.0), float(by + bh / 2.0)

            # Minimum area rotated rectangle
            rect = cv2.minAreaRect(c)
            (rx, ry), (rw, rh), angle = rect
            major = float(max(rw, rh))
            minor = float(min(rw, rh))
            aspect_ratio = float(major / minor) if minor > 0 else 0.0

            # Border touching check
            touches_border = (bx <= bm or by <= bm or (bx + bw) >= (w - bm) or (by + bh) >= (h - bm))

            # Ambiguity check: does contour touch a grain-grain watershed partition ridge?
            touching_ridge = bool(np.any(label_ridge_contacts[l] & grain_grain_ridges))

            # Rejection taxonomy evaluation
            rejection_reason = "NONE"
            status = "ACCEPTED"

            if area < min_area:
                status = "REJECTED"
                rejection_reason = "REJECT_TOO_SMALL"
            elif area > max_area:
                status = "REJECTED"
                rejection_reason = "REJECT_TOO_LARGE"
            elif touches_border:
                status = "REJECTED"
                rejection_reason = "REJECT_BORDER_TOUCHING"
            elif solidity < min_solidity:
                status = "REJECTED"
                rejection_reason = "REJECT_LOW_SOLIDITY"
            elif aspect_ratio < min_aspect_ratio:
                status = "REJECTED"
                rejection_reason = "REJECT_LOW_ASPECT_RATIO"

            if status == "ACCEPTED":
                candidate_id = "GRAIN_TMP"  # Assigned deterministically after spatial sort
            else:
                candidate_id = f"REJ_{rej_counter:03d}"
                rej_counter += 1

            candidates.append(
                CandidateRecord(
                    candidate_id=candidate_id,
                    status=status,
                    rejection_reason=rejection_reason,
                    bbox_x=bx,
                    bbox_y=by,
                    bbox_w=bw,
                    bbox_h=bh,
                    centroid_x=cx,
                    centroid_y=cy,
                    area_px=area,
                    perimeter_px=perim,
                    major_axis_px=major,
                    minor_axis_px=minor,
                    aspect_ratio=aspect_ratio,
                    solidity=solidity,
                    circularity=circ,
                    is_touching_ambiguous=bool(touching_ridge),
                    contour=c,
                )
            )

        return candidates

    def _render_overlay(
        self,
        img: np.ndarray,
        candidates: List[CandidateRecord],
        coin_info: Optional[Tuple[int, int, int]],
        coin_circ: Optional[float],
    ) -> np.ndarray:
        """Render publication-quality numbered visual inspection overlay."""
        overlay = img.copy()
        vis_cfg = self.config["visualization"]
        colors = vis_cfg.get("colors", {})
        acc_col = tuple(colors.get("accepted", [0, 215, 0]))
        rej_col = tuple(colors.get("rejected", [0, 140, 255]))
        coin_col = tuple(colors.get("coin", [255, 200, 0]))
        thick = vis_cfg.get("contour_thickness", 2)
        font_scale = vis_cfg.get("font_scale", 0.42)

        # 1. Highlight reference coin if detected
        if coin_info is not None:
            cx, cy, r = coin_info
            cv2.circle(overlay, (cx, cy), r, coin_col, thick + 1, cv2.LINE_AA)
            cv2.circle(overlay, (cx, cy), 3, coin_col, -1, cv2.LINE_AA)
            coin_label = f"REF COIN (r={r}px)"
            cv2.putText(
                overlay,
                coin_label,
                (cx - 50, cy - r - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                coin_col,
                1,
                cv2.LINE_AA,
            )

        # 2. Draw rejected candidates (subtle dashed/thin orange)
        for r in candidates:
            if r.status == "REJECTED":
                if len(r.contour) > 0:
                    cv2.drawContours(overlay, [r.contour], -1, rej_col, 1, cv2.LINE_AA)
                cv2.putText(
                    overlay,
                    r.candidate_id.replace("REJ_", "R"),
                    (int(r.centroid_x) - 10, int(r.centroid_y) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale * 0.85,
                    rej_col,
                    1,
                    cv2.LINE_AA,
                )

        # 3. Draw accepted grains (bold green + ID label)
        for g in candidates:
            if g.status == "ACCEPTED":
                if len(g.contour) > 0:
                    cv2.drawContours(overlay, [g.contour], -1, acc_col, thick, cv2.LINE_AA)

                # Centroid marker
                cx, cy = int(round(g.centroid_x)), int(round(g.centroid_y))
                cv2.circle(overlay, (cx, cy), 2, (0, 0, 255), -1, cv2.LINE_AA)

                # Numbered tag (e.g. G01, G02)
                tag = g.candidate_id.replace("GRAIN_", "G")
                # Put label slightly above grain centroid
                tx, ty = cx - 12, cy - 8
                # Label background box for crisp contrast
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                cv2.rectangle(overlay, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2), (15, 15, 15), -1)
                cv2.putText(overlay, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), 1, cv2.LINE_AA)

        # 4. Header metadata banner
        h, w = img.shape[:2]
        banner_h = 36
        banner = overlay[:banner_h, :].copy()
        cv2.rectangle(banner, (0, 0), (w, banner_h), (25, 25, 25), -1)
        overlay[:banner_h, :] = cv2.addWeighted(banner, 0.85, overlay[:banner_h, :], 0.15, 0)

        n_acc = sum(1 for c in candidates if c.status == "ACCEPTED")
        n_rej = sum(1 for c in candidates if c.status == "REJECTED")
        header_text = (
            f"DhanyaDrishti AI | Phase 6.1 Segmentation Overlay | "
            f"Accepted: {n_acc} | Rejected: {n_rej} | "
            f"Coin: {'FOUND' if coin_info else 'ABSENT'}"
        )
        cv2.putText(
            overlay,
            header_text,
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        return overlay

