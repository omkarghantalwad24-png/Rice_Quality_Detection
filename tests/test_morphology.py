"""Unit and integration tests for Phase 3: Morphological Feature Extraction."""

import math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest

from src.morphology.extractor import (
    GrainMorphology,
    MorphologyExtractor,
    draw_morphology_overlay,
)


def _create_synthetic_circle(radius: int = 50, canvas_size: int = 200) -> np.ndarray:
    """Creates a binary mask containing a filled circle."""
    mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    center = (canvas_size // 2, canvas_size // 2)
    cv2.circle(mask, center, radius, 255, -1)
    return mask


def _create_synthetic_ellipse(
    major_r: int = 60, minor_r: int = 20, angle_deg: float = 0.0, canvas_size: int = 300
) -> np.ndarray:
    """Creates a binary mask containing an ellipse (aspect ratio = major_r / minor_r)."""
    mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    center = (canvas_size // 2, canvas_size // 2)
    cv2.ellipse(mask, center, (major_r, minor_r), angle_deg, 0, 360, 255, -1)
    return mask


def _create_synthetic_rectangle(
    length: int = 120, width: int = 30, canvas_size: int = 300
) -> np.ndarray:
    """Creates a binary mask containing a filled rectangle."""
    mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    cx, cy = canvas_size // 2, canvas_size // 2
    x1, y1 = cx - length // 2, cy - width // 2
    x2, y2 = cx + length // 2, cy + width // 2
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    return mask


class TestSyntheticShapeFormulas:
    """Tests feature extraction accuracy against known analytic geometric shapes."""

    def test_circle_measurements(self):
        r = 50
        mask = _create_synthetic_circle(radius=r, canvas_size=200)
        extractor = MorphologyExtractor()
        morph = extractor.extract_from_mask(mask, image_id="SYN_CIRCLE")

        expected_area = math.pi * (r**2)
        expected_perimeter = 2.0 * math.pi * r

        # Area within 2% of analytic circle area (raster discretization)
        assert abs(morph.area_px - expected_area) / expected_area < 0.02
        # Perimeter within 6% of analytic perimeter (discrete pixel staircase effect)
        assert abs(morph.perimeter_px - expected_perimeter) / expected_perimeter < 0.06
        # Aspect ratio for circle must be ~1.0
        assert 0.98 <= morph.aspect_ratio <= 1.02
        # Circularity for circle must be ~0.88-1.02 due to pixelated perimeter
        assert 0.85 <= morph.circularity <= 1.05
        # Solidity for convex circle must be ~1.0
        assert 0.98 <= morph.solidity <= 1.00
        # Extent = area / bounding_box = pi*r^2 / (2r * 2r) = pi/4 ~ 0.785
        assert 0.75 <= morph.extent <= 0.82

    def test_ellipse_aspect_ratio_and_axes(self):
        maj_r, min_r = 60, 20
        mask = _create_synthetic_ellipse(major_r=maj_r, minor_r=min_r, canvas_size=300)
        extractor = MorphologyExtractor()
        morph = extractor.extract_from_mask(mask, image_id="SYN_ELLIPSE")

        expected_maj_diam = maj_r * 2.0  # 120
        expected_min_diam = min_r * 2.0  # 40
        expected_ar = expected_maj_diam / expected_min_diam  # 3.0

        # Ellipse fit accuracy within 2%
        assert abs(morph.major_axis_px - expected_maj_diam) / expected_maj_diam < 0.03
        assert abs(morph.minor_axis_px - expected_min_diam) / expected_min_diam < 0.03
        assert abs(morph.aspect_ratio - expected_ar) / expected_ar < 0.03
        assert 0.98 <= morph.solidity <= 1.00

    def test_rectangle_extent_and_solidity(self):
        length, width = 120, 30
        mask = _create_synthetic_rectangle(length=length, width=width, canvas_size=300)
        extractor = MorphologyExtractor()
        morph = extractor.extract_from_mask(mask, image_id="SYN_RECT")

        expected_area = length * width
        assert abs(morph.area_px - expected_area) / expected_area < 0.02
        assert 0.98 <= morph.solidity <= 1.00
        # Axis-aligned rectangle extent for discrete raster grid (121x31 bbox) is ~0.96
        assert 0.95 <= morph.extent <= 1.00
        assert 0.98 <= morph.oriented_extent <= 1.00


class TestCalibrationRules:
    """Verifies physical millimeter conversion and strict withholding on uncertain calibration."""

    def test_valid_calibration_populates_physical_units(self):
        mask = _create_synthetic_ellipse(major_r=60, minor_r=20)
        scale = 40.0  # 40 pixels per mm
        extractor = MorphologyExtractor()
        morph = extractor.extract_from_mask(
            mask,
            pixels_per_mm=scale,
            calibration_status="valid",
            image_id="TEST_CAL_VALID",
        )

        assert morph.physical_units_available is True
        assert morph.pixels_per_mm == scale
        assert morph.major_axis_mm is not None
        assert morph.minor_axis_mm is not None
        assert morph.area_mm2 is not None

        # Length in mm = pixels / scale
        assert abs(morph.major_axis_mm - (morph.major_axis_px / scale)) < 1e-3
        assert abs(morph.minor_axis_mm - (morph.minor_axis_px / scale)) < 1e-3
        # Area in mm2 = pixels / scale^2
        assert abs(morph.area_mm2 - (morph.area_px / (scale**2))) < 1e-3

    def test_uncertain_calibration_withholds_physical_units(self):
        mask = _create_synthetic_ellipse(major_r=60, minor_r=20)
        extractor = MorphologyExtractor()
        morph = extractor.extract_from_mask(
            mask,
            pixels_per_mm=40.0,
            calibration_status="uncertain",
            image_id="TEST_CAL_UNCERTAIN",
        )

        assert morph.physical_units_available is False
        assert morph.pixels_per_mm is None
        assert morph.major_axis_mm is None
        assert morph.minor_axis_mm is None
        assert morph.area_mm2 is None
        assert morph.perimeter_mm is None

        # Pixel measurements must remain fully available
        assert morph.major_axis_px > 0.0
        assert morph.minor_axis_px > 0.0
        assert morph.area_px > 0.0

    def test_failed_or_negative_calibration_withholds_physical_units(self):
        mask = _create_synthetic_circle(radius=30)
        extractor = MorphologyExtractor()
        morph = extractor.extract_from_mask(
            mask,
            pixels_per_mm=-10.0,
            calibration_status="failed",
            image_id="TEST_CAL_FAILED",
        )
        assert morph.physical_units_available is False
        assert morph.major_axis_mm is None
        assert morph.area_mm2 is None


class TestDegenerateAndEdgeCases:
    """Verifies robust handling of empty masks, single pixels, and degenerate contours."""

    def test_empty_mask_handled_safely(self):
        empty_mask = np.zeros((100, 100), dtype=np.uint8)
        extractor = MorphologyExtractor()
        morph = extractor.extract_from_mask(empty_mask, image_id="EMPTY_001")

        assert morph.is_valid_morphology is False
        assert morph.area_px == 0.0
        assert morph.major_axis_px == 0.0
        assert morph.aspect_ratio == 0.0
        assert "empty_or_invalid_mask" in morph.morphology_warning or "no_contours_found" in morph.morphology_warning

    def test_none_mask_handled_safely(self):
        extractor = MorphologyExtractor()
        morph = extractor.extract_from_mask(None, image_id="NONE_001")

        assert morph.is_valid_morphology is False
        assert morph.area_px == 0.0
        assert "empty_or_invalid_mask" in morph.morphology_warning

    def test_single_pixel_mask_handled_safely(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[25, 25] = 255
        extractor = MorphologyExtractor()
        morph = extractor.extract_from_mask(mask, image_id="SINGLE_PIXEL")

        # Must not raise division by zero or OpenCV crash
        assert morph.area_px >= 0.0
        assert morph.is_valid_morphology is False or "unusual_area_px" in morph.morphology_warning


class TestPhase3ManifestAndDatasetIntegrity:
    """Integration tests on generated Phase 3 morphology dataset and report artifacts."""

    @pytest.fixture
    def features_df(self) -> pd.DataFrame:
        csv_path = Path("artifacts/phase3/morphology_features.csv")
        assert csv_path.is_file(), f"Phase 3 CSV not found at {csv_path}"
        return pd.read_csv(csv_path)

    def test_exact_1000_rows_and_unique_ids(self, features_df):
        assert len(features_df) == 1000
        assert features_df["image_id"].nunique() == 1000

    def test_class_balance_and_split_counts(self, features_df):
        v_counts = features_df["variety_label"].value_counts().to_dict()
        assert v_counts == {"Basmati": 500, "Kolam": 500}

        s_counts = features_df["split"].value_counts().to_dict()
        assert s_counts == {"train": 700, "val": 150, "test": 150}

    def test_calibration_counts_reconciled(self, features_df):
        cal_counts = features_df["calibration_status"].value_counts().to_dict()
        assert cal_counts == {"valid": 918, "uncertain": 82}

        # 918 valid samples must have physical measurements
        valid_sub = features_df[features_df["calibration_status"] == "valid"]
        assert bool(valid_sub["physical_units_available"].all()) is True
        assert valid_sub["major_axis_mm"].notna().all()
        assert valid_sub["minor_axis_mm"].notna().all()
        assert valid_sub["area_mm2"].notna().all()

        # 82 uncertain samples must strictly have NaN physical measurements
        uncertain_sub = features_df[features_df["calibration_status"] == "uncertain"]
        assert bool((~uncertain_sub["physical_units_available"]).all()) is True
        assert uncertain_sub["major_axis_mm"].isna().all()
        assert uncertain_sub["minor_axis_mm"].isna().all()
        assert uncertain_sub["area_mm2"].isna().all()

    def test_segmentation_warnings_preserved(self, features_df):
        seg_counts = features_df["segmentation_status"].value_counts().to_dict()
        assert seg_counts == {"accepted": 972, "warning": 28}

        # All 28 warning samples must have valid pixel morphology
        warn_sub = features_df[features_df["segmentation_status"] == "warning"]
        assert (warn_sub["area_px"] > 1000.0).all()
        assert (warn_sub["major_axis_px"] > 50.0).all()

    def test_physical_plausibility_basmati_vs_kolam(self, features_df):
        valid_df = features_df[features_df["physical_units_available"] == True]

        basmati_len = valid_df[valid_df["variety_label"] == "Basmati"]["major_axis_mm"].mean()
        kolam_len = valid_df[valid_df["variety_label"] == "Kolam"]["major_axis_mm"].mean()

        basmati_ar = valid_df[valid_df["variety_label"] == "Basmati"]["aspect_ratio"].mean()
        kolam_ar = valid_df[valid_df["variety_label"] == "Kolam"]["aspect_ratio"].mean()

        # Basmati grains must be significantly longer than Kolam
        assert basmati_len > kolam_len, f"Basmati ({basmati_len:.2f}) must be longer than Kolam ({kolam_len:.2f})"
        # Basmati must have higher aspect ratio (more slender)
        assert basmati_ar > kolam_ar, f"Basmati AR ({basmati_ar:.2f}) must be greater than Kolam AR ({kolam_ar:.2f})"
        # Lengths must be physically realistic (between 4.0mm and 9.0mm)
        assert 5.0 <= basmati_len <= 8.5
        assert 4.0 <= kolam_len <= 6.5

    def test_class_level_counts_reconciled(self, features_df):
        # Segmentation: 485 accepted Basmati, 487 accepted Kolam, 15 warning Basmati, 13 warning Kolam
        seg_xtab = pd.crosstab(features_df["variety_label"], features_df["segmentation_status"]).to_dict()
        assert seg_xtab["accepted"]["Basmati"] == 485
        assert seg_xtab["accepted"]["Kolam"] == 487
        assert seg_xtab["warning"]["Basmati"] == 15
        assert seg_xtab["warning"]["Kolam"] == 13

        # Calibration: 470 valid Basmati, 448 valid Kolam, 30 uncertain Basmati, 52 uncertain Kolam
        cal_xtab = pd.crosstab(features_df["variety_label"], features_df["calibration_status"]).to_dict()
        assert cal_xtab["valid"]["Basmati"] == 470
        assert cal_xtab["valid"]["Kolam"] == 448
        assert cal_xtab["uncertain"]["Basmati"] == 30
        assert cal_xtab["uncertain"]["Kolam"] == 52

    def test_investigated_outlier_basmati_0179(self, features_df):
        # BASMATI_0179 is the 2.29mm apical tip fragment flagged for low solidity
        r = features_df[features_df["image_id"] == "BASMATI_0179"].iloc[0]
        assert r["segmentation_status"] == "warning"
        assert abs(r["major_axis_mm"] - 2.291) < 0.05
        assert abs(r["solidity"] - 0.495) < 0.05
        assert "unusual_solidity" in r["morphology_warning"]
        assert "unusual_physical_length" in r["morphology_warning"]
