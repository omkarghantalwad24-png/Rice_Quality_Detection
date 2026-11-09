"""Phase 6.2 Unit Tests — Individual Grain Morphological Feature Extraction.

Validates:
- Primary length & width: oriented minimum-area bounding rectangle (cv2.minAreaRect).
- Secondary comparison: fitted ellipse (cv2.fitEllipse, >= 5 points).
- Additional geometric features: area, perimeter, aspect ratio, circularity, solidity, extent, orientation angle.
- Numerical rotation stability across 0°, 45°, 90°, 135°.
- Safe handling of degenerate contours, zero area, zero perimeter, < 5 points.
- Status assignment: MEASURED, REVIEW_REQUIRED, INVALID_CONTOUR, DEGENERATE_GEOMETRY.
"""

import math
import pathlib
import sys
import cv2
import numpy as np
import pytest

for p in ["d:/GrainIQ", "E:/Grain_quality"]:
    if pathlib.Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

from src.morphology.extractor import (
    IndividualGrainMorphologyExtractor,
    SingleGrainRecord,
)


@pytest.fixture
def extractor() -> IndividualGrainMorphologyExtractor:
    return IndividualGrainMorphologyExtractor()


def create_synthetic_ellipse_contour(
    center: tuple[int, int] = (200, 200),
    axes: tuple[int, int] = (50, 15),  # semi-major=50 (len=100), semi-minor=15 (width=30)
    angle_deg: float = 0.0,
    num_points: int = 180,
) -> np.ndarray:
    """Generate high-resolution synthetic discrete ellipse contour."""
    delta = 360 // num_points
    return cv2.ellipse2Poly(center, axes, int(round(angle_deg)), 0, 360, delta)


class TestGeometryAndRotationStability:
    """Validate geometric measurements and rotation stability."""

    def test_horizontal_grain(self, extractor: IndividualGrainMorphologyExtractor):
        cnt = create_synthetic_ellipse_contour(axes=(50, 15), angle_deg=0.0)
        rec = extractor.extract_record(cnt, candidate_id="GRAIN_H")

        assert rec.measurement_status == "MEASURED"
        assert not rec.measurement_review_required
        # Expected major ~ 100, minor ~ 30
        assert abs(rec.major_axis_px - 100.0) < 1.0
        assert abs(rec.minor_axis_px - 30.0) < 1.5
        assert abs(rec.orientation_deg - 0.0) < 2.0
        assert rec.aspect_ratio == pytest.approx(100.0 / 30.0, abs=0.2)

    def test_vertical_grain(self, extractor: IndividualGrainMorphologyExtractor):
        cnt = create_synthetic_ellipse_contour(axes=(50, 15), angle_deg=90.0)
        rec = extractor.extract_record(cnt, candidate_id="GRAIN_V")

        assert rec.measurement_status == "MEASURED"
        assert abs(rec.major_axis_px - 100.0) < 1.0
        assert abs(rec.minor_axis_px - 30.0) < 1.5
        # Vertical angle normalized to -90.0 or 90.0
        assert abs(abs(rec.orientation_deg) - 90.0) < 2.0

    def test_rotated_45_deg(self, extractor: IndividualGrainMorphologyExtractor):
        cnt = create_synthetic_ellipse_contour(axes=(50, 15), angle_deg=45.0)
        rec = extractor.extract_record(cnt, candidate_id="GRAIN_45")

        assert rec.measurement_status == "MEASURED"
        assert abs(rec.major_axis_px - 100.0) < 1.5
        assert abs(rec.minor_axis_px - 30.0) < 2.5
        # Discrete polygon facet tilt tolerance (< 4.0 degrees)
        assert abs(rec.orientation_deg - 45.0) < 4.0

    def test_rotation_stability_across_angles(self, extractor: IndividualGrainMorphologyExtractor):
        """Length and width must remain stable across rotations within numerical grid tolerance."""
        angles = [0.0, 30.0, 45.0, 60.0, 90.0, 120.0, 135.0]
        majors, minors = [], []

        for ang in angles:
            cnt = create_synthetic_ellipse_contour(axes=(50, 15), angle_deg=ang)
            rec = extractor.extract_record(cnt, candidate_id=f"GRAIN_{int(ang)}")
            majors.append(rec.major_axis_px)
            minors.append(rec.minor_axis_px)

        # Numerical tolerance on discrete pixel raster: max variation <= 2.5 px (< 3%)
        max_major_diff = max(majors) - min(majors)
        max_minor_diff = max(minors) - min(minors)
        assert max_major_diff <= 2.0, f"Major axis rotation variation too high: {max_major_diff:.2f}px"
        assert max_minor_diff <= 2.5, f"Minor axis rotation variation too high: {max_minor_diff:.2f}px"


class TestShapeDescriptors:
    """Validate mathematical descriptors: aspect ratio, circularity, solidity, extent."""

    def test_descriptors_calculation(self, extractor: IndividualGrainMorphologyExtractor):
        cnt = create_synthetic_ellipse_contour(axes=(60, 20), angle_deg=0.0)
        rec = extractor.extract_record(cnt, candidate_id="GRAIN_001")

        # Area ~ pi * 60 * 20 ~ 3769.9
        expected_area = math.pi * 60 * 20
        assert abs(rec.area_px - expected_area) / expected_area < 0.02

        # Aspect ratio = 120 / 40 = 3.0
        assert rec.aspect_ratio == pytest.approx(3.0, abs=0.1)

        # Ellipse solidity is close to 1.0 (convex shape)
        assert 0.95 <= rec.solidity <= 1.0

        # Ellipse extent = (pi * a * b) / (2a * 2b) = pi / 4 ~ 0.785
        assert rec.extent == pytest.approx(math.pi / 4.0, abs=0.03)

        # Circularity of 3:1 ellipse < 1.0 (circle is 1.0)
        assert 0.4 <= rec.circularity <= 0.8


class TestSecondaryEllipseFitting:
    """Validate cv2.fitEllipse integration and fallback handling."""

    def test_fit_ellipse_supported(self, extractor: IndividualGrainMorphologyExtractor):
        cnt = create_synthetic_ellipse_contour(axes=(50, 15), angle_deg=30.0)
        rec = extractor.extract_record(cnt, candidate_id="GRAIN_ELL")

        assert rec.ellipse_major_axis_px is not None
        assert rec.ellipse_minor_axis_px is not None
        assert abs(rec.ellipse_major_axis_px - 100.0) < 1.5
        assert abs(rec.ellipse_minor_axis_px - 30.0) < 1.5

    def test_fewer_than_five_points_handles_safely(self, extractor: IndividualGrainMorphologyExtractor):
        """Contours with < 5 points cannot be fitted with an ellipse; must set fields to None."""
        small_cnt = np.array([[[10, 10]], [[20, 10]], [[20, 30]], [[10, 30]]], dtype=np.int32)
        rec = extractor.extract_record(small_cnt, candidate_id="GRAIN_4PTS")

        assert rec.measurement_status == "MEASURED"
        assert rec.major_axis_px > 0
        assert rec.ellipse_major_axis_px is None
        assert rec.ellipse_minor_axis_px is None


class TestDegenerateContourGuards:
    """Validate guards against zero-area, collinear, and degenerate inputs."""

    def test_none_or_empty_contour(self, extractor: IndividualGrainMorphologyExtractor):
        rec1 = extractor.extract_record(None, candidate_id="GRAIN_NONE")
        assert rec1.measurement_status == "INVALID_CONTOUR"
        assert rec1.measurement_review_required is True
        assert rec1.major_axis_px == 0.0

        empty_cnt = np.array([], dtype=np.int32)
        rec2 = extractor.extract_record(empty_cnt, candidate_id="GRAIN_EMPTY")
        assert rec2.measurement_status == "INVALID_CONTOUR"

    def test_collinear_or_zero_area_contour(self, extractor: IndividualGrainMorphologyExtractor):
        # A single line (collinear points, 0 area)
        line_cnt = np.array([[[10, 10]], [[10, 20]], [[10, 30]], [[10, 40]]], dtype=np.int32)
        rec = extractor.extract_record(line_cnt, candidate_id="GRAIN_LINE")

        assert rec.measurement_status in ["INVALID_CONTOUR", "DEGENERATE_GEOMETRY"]
        assert rec.measurement_review_required is True

    def test_ambiguity_flag_marks_review_required(self, extractor: IndividualGrainMorphologyExtractor):
        cnt = create_synthetic_ellipse_contour(axes=(50, 15), angle_deg=0.0)
        rec = extractor.extract_record(cnt, candidate_id="GRAIN_AMBIG", is_touching_ambiguous=True)

        assert rec.measurement_status == "REVIEW_REQUIRED"
        assert rec.is_touching_ambiguous is True
        assert rec.measurement_review_required is True
        assert rec.major_axis_px > 0.0
