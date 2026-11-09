"""Image quality checks and validation for DhanyaDrishti AI.

Inspects raw images for blur (Laplacian variance), contrast anomalies,
excessive glare/shadows, and boundary proximity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import cv2
import numpy as np


@dataclass
class QualityAssessment:
    """Quality evaluation results for a single image."""

    is_acceptable: bool
    quality_status: str  # 'passed', 'flagged_review'
    blur_score: float  # Laplacian variance (higher = sharper)
    contrast_std: float  # Pixel intensity standard deviation
    mean_intensity: float
    saturated_pixels_ratio: float  # Fraction of pixels with brightness >= 250
    warnings: List[str] = field(default_factory=list)


def inspect_image_quality(
    img: np.ndarray,
    min_laplacian_variance: float = 200.0,
    min_contrast_std: float = 25.0,
    max_saturation_ratio: float = 0.005,
) -> QualityAssessment:
    """Inspects image quality metrics non-destructively.

    Args:
        img: BGR image array.
        min_laplacian_variance: Minimum sharpness threshold (dataset median ~980).
        min_contrast_std: Minimum contrast threshold (dataset mean ~32.0).
        max_saturation_ratio: Maximum allowable proportion of saturated pixels.

    Returns:
        QualityAssessment dataclass with metrics, status, and warning flags.
    """
    if img is None or img.size == 0:
        return QualityAssessment(
            is_acceptable=False,
            quality_status="flagged_review",
            blur_score=0.0,
            contrast_std=0.0,
            mean_intensity=0.0,
            saturated_pixels_ratio=0.0,
            warnings=["unreadable_image"],
        )

    # Compute on downscaled image for performance on 4000x2250 images
    scale = 0.25
    small = cv2.resize(img, (0, 0), fx=scale, fy=scale)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Sharpness via Laplacian variance
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    blur_score = float(laplacian.var())

    # Contrast and brightness
    contrast_std = float(gray.std())
    mean_intensity = float(gray.mean())

    # Saturation / glare ratio
    saturated_count = int(np.sum(gray >= 254))
    saturated_ratio = float(saturated_count / gray.size)

    warnings: List[str] = []

    if blur_score < min_laplacian_variance:
        warnings.append(f"low_sharpness_{blur_score:.1f}")

    if contrast_std < min_contrast_std:
        warnings.append(f"low_contrast_{contrast_std:.1f}")

    if saturated_ratio > max_saturation_ratio:
        warnings.append(f"high_glare_saturation_{saturated_ratio:.3f}")

    is_acceptable = (len(warnings) == 0)
    quality_status = "passed" if is_acceptable else "flagged_review"

    return QualityAssessment(
        is_acceptable=is_acceptable,
        quality_status=quality_status,
        blur_score=round(blur_score, 2),
        contrast_std=round(contrast_std, 2),
        mean_intensity=round(mean_intensity, 2),
        saturated_pixels_ratio=round(saturated_ratio, 4),
        warnings=warnings,
    )
