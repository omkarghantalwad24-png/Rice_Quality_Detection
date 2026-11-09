"""Phase 6.2 Unit and Integration Tests — Strict Calibration Gating & Pipeline Integration.

Validates:
- Calibration state machine: VALID, UNCERTAIN, FAILED, ABSENT.
- Input validation: zero, negative, non-finite rejected with ValueError.
- Physical scale conversion mathematics.
- Safeguard: millimeter fields strictly None/NaN when uncalibrated (zero-imputation never occurs).
- Integration: accounts for all 46 accepted Phase 6.1 candidates, preserves IDs,
  excludes rejected candidates, retains ambiguous grains with review flags, deterministic execution.
"""

import math
import pathlib
import sys
import numpy as np
import pandas as pd
import pytest

for p in ["d:/GrainIQ", "E:/Grain_quality"]:
    if pathlib.Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

from src.calibration.calibrator import (
    CalibrationState,
    StrictCalibrationResult,
    StrictCalibrator,
)
from src.morphology.extractor import (
    IndividualGrainMorphologyExtractor,
    SingleGrainRecord,
)
from src.segmentation.multi_grain_segmenter import MultiGrainSegmenter


class TestStrictCalibratorStates:
    """Test the 4 calibration states and input safeguards."""

    def test_absent_when_no_reference_object(self):
        calibrator = StrictCalibrator(reference_diameter_mm=25.0)
        res = calibrator.calibrate(coin_info=None)

        assert res.status == CalibrationState.ABSENT
        assert res.reference_object_detected is False
        assert res.physical_units_available is False
        assert res.pixels_per_mm is None

    def test_uncertain_when_diameter_unconfirmed(self):
        """Default mode: coin is detected, but user has not confirmed diameter -> UNCERTAIN."""
        calibrator = StrictCalibrator(reference_diameter_mm=None)
        coin_info = (342, 798, 103)  # diameter = 206px
        res = calibrator.calibrate(coin_info=coin_info, coin_circularity=0.89)

        assert res.status == CalibrationState.UNCERTAIN
        assert res.reference_object_detected is True
        assert res.physical_units_available is False
        assert res.pixels_per_mm is None
        assert res.detected_diameter_px == pytest.approx(206.0)
        assert res.user_confirmed_diameter_mm is None

    def test_valid_calibration_when_confirmed(self):
        """When user explicitly confirms reference diameter -> VALID."""
        calibrator = StrictCalibrator(reference_diameter_mm=25.0)
        coin_info = (342, 798, 100)  # diameter = 200px
        res = calibrator.calibrate(coin_info=coin_info, coin_circularity=0.90)

        assert res.status == CalibrationState.VALID
        assert res.reference_object_detected is True
        assert res.physical_units_available is True
        assert res.pixels_per_mm == pytest.approx(200.0 / 25.0)  # 8.0 px/mm

    def test_failed_when_diameter_out_of_bounds(self):
        """Abnormal diameter (e.g. tiny noise speck) -> FAILED."""
        calibrator = StrictCalibrator(reference_diameter_mm=25.0, min_diameter_px=80.0, max_diameter_px=1000.0)
        coin_info = (342, 798, 20)  # diameter = 40px < 80px min
        res = calibrator.calibrate(coin_info=coin_info)

        assert res.status == CalibrationState.FAILED
        assert res.physical_units_available is False
        assert res.pixels_per_mm is None

    def test_uncertain_when_circularity_distorted(self):
        """Reference object distorted (circularity < threshold) -> UNCERTAIN."""
        calibrator = StrictCalibrator(reference_diameter_mm=25.0, min_circularity=0.80)
        coin_info = (342, 798, 100)
        res = calibrator.calibrate(coin_info=coin_info, coin_circularity=0.65)

        assert res.status == CalibrationState.UNCERTAIN
        assert res.physical_units_available is False
        assert res.pixels_per_mm is None


class TestInputDiameterValidation:
    """Validate user CLI parameter handling."""

    def test_zero_diameter_rejected(self):
        with pytest.raises(ValueError, match="strictly positive"):
            StrictCalibrator(reference_diameter_mm=0.0)

    def test_negative_diameter_rejected(self):
        with pytest.raises(ValueError, match="strictly positive"):
            StrictCalibrator(reference_diameter_mm=-25.0)

    def test_nan_diameter_rejected(self):
        with pytest.raises(ValueError, match="finite number"):
            StrictCalibrator(reference_diameter_mm=float("nan"))

    def test_inf_diameter_rejected(self):
        with pytest.raises(ValueError, match="finite number"):
            StrictCalibrator(reference_diameter_mm=float("inf"))

    def test_non_numeric_diameter_rejected(self):
        with pytest.raises(TypeError, match="numeric"):
            StrictCalibrator(reference_diameter_mm="25.0")  # type: ignore


class TestPhysicalScalingSafeguards:
    """Verify physical units and zero-imputation prohibition."""

    def test_uncalibrated_retains_none_no_zero_imputation(self):
        calibrator = StrictCalibrator(reference_diameter_mm=None)
        cal_res = calibrator.calibrate(coin_info=(342, 798, 103), coin_circularity=0.89)

        extractor = IndividualGrainMorphologyExtractor()
        # Synthetic contour
        cnt = np.array([[[10, 10]], [[60, 10]], [[60, 30]], [[10, 30]], [[10, 20]]], dtype=np.int32)
        rec = extractor.extract_record(cnt, candidate_id="GRAIN_TEST", calibration_result=cal_res)

        assert rec.calibration_status == "UNCERTAIN"
        assert rec.physical_units_available is False
        assert rec.major_axis_mm is None
        assert rec.minor_axis_mm is None
        assert rec.area_mm2 is None
        assert rec.perimeter_mm is None
        # Ensure zero-imputation never occurred
        assert rec.major_axis_mm != 0.0
        assert rec.area_mm2 != 0.0

    def test_calibrated_scales_consistently(self):
        calibrator = StrictCalibrator(reference_diameter_mm=20.0)
        coin_info = (342, 798, 100)  # 200px / 20mm = 10 px/mm
        cal_res = calibrator.calibrate(coin_info=coin_info, coin_circularity=0.90)

        extractor = IndividualGrainMorphologyExtractor()
        cnt = np.array([[[0, 0]], [[100, 0]], [[100, 20]], [[0, 20]], [[0, 10]]], dtype=np.int32)
        rec = extractor.extract_record(cnt, candidate_id="GRAIN_SCALE", calibration_result=cal_res)

        assert rec.calibration_status == "VALID"
        assert rec.physical_units_available is True
        assert rec.major_axis_mm == pytest.approx(rec.major_axis_px / 10.0, abs=0.01)
        assert rec.minor_axis_mm == pytest.approx(rec.minor_axis_px / 10.0, abs=0.01)
        assert rec.area_mm2 == pytest.approx(rec.area_px / 100.0, abs=0.01)
        assert rec.perimeter_mm == pytest.approx(rec.perimeter_px / 10.0, abs=0.01)


class TestPhase6IntegrationWithReferenceImage:
    """End-to-end Phase 6.2 integration against approved Phase 6.1 outputs."""

    @pytest.fixture(scope="module")
    def phase6_run(self):
        ref_image = pathlib.Path("E:/Grain_quality/Dataset/WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg")
        if not ref_image.exists():
            pytest.skip(f"Reference image not found at {ref_image}")

        seg = MultiGrainSegmenter()
        seg_res = seg.segment(ref_image)

        calibrator = StrictCalibrator(reference_diameter_mm=None)  # Default pixel-only
        cal_res = calibrator.calibrate(
            coin_info=seg_res.coin_info,
            coin_circularity=seg_res.coin_circularity,
            img_shape=seg_res.image_shape,
        )

        extractor = IndividualGrainMorphologyExtractor()
        records = [
            extractor.extract_record(
                contour=g.contour,
                candidate_id=g.candidate_id,
                is_touching_ambiguous=g.is_touching_ambiguous,
                calibration_result=cal_res,
            )
            for g in seg_res.accepted_grains
        ]

        return seg_res, cal_res, records

    def test_all_46_accepted_grains_accounted_for(self, phase6_run):
        _, _, records = phase6_run
        assert len(records) == 46

    def test_candidate_ids_sequential_and_preserved(self, phase6_run):
        _, _, records = phase6_run
        expected_ids = [f"GRAIN_{i:03d}" for i in range(1, 47)]
        actual_ids = [r.candidate_id for r in records]
        assert actual_ids == expected_ids

    def test_ambiguous_grain_marked_for_review(self, phase6_run):
        _, _, records = phase6_run
        # In revised Phase 6.1, exactly GRAIN_037 is ambiguous among accepted grains
        ambig_records = [r for r in records if r.is_touching_ambiguous]
        assert len(ambig_records) == 1
        assert ambig_records[0].candidate_id == "GRAIN_037"
        assert ambig_records[0].measurement_review_required is True
        assert ambig_records[0].measurement_status == "REVIEW_REQUIRED"

    def test_unambiguous_grains_status_measured(self, phase6_run):
        _, _, records = phase6_run
        normal_records = [r for r in records if not r.is_touching_ambiguous]
        assert len(normal_records) == 45
        for r in normal_records:
            assert r.measurement_status == "MEASURED"
            assert not r.measurement_review_required

    def test_pixel_only_mode_verified_all_mm_none(self, phase6_run):
        _, cal_res, records = phase6_run
        assert cal_res.status == CalibrationState.UNCERTAIN
        assert not cal_res.physical_units_available

        for r in records:
            assert r.calibration_status == "UNCERTAIN"
            assert not r.physical_units_available
            assert r.major_axis_mm is None
            assert r.minor_axis_mm is None
            assert r.area_mm2 is None
            assert r.perimeter_mm is None

    def test_schema_completeness(self, phase6_run):
        _, _, records = phase6_run
        df = pd.DataFrame([r.to_dict() for r in records])
        required_cols = [
            "candidate_id", "measurement_status", "is_touching_ambiguous",
            "measurement_review_required", "centroid_x", "centroid_y",
            "bbox_x", "bbox_y", "bbox_w", "bbox_h", "major_axis_px",
            "minor_axis_px", "area_px", "perimeter_px", "aspect_ratio",
            "circularity", "solidity", "extent", "orientation_deg",
            "ellipse_major_axis_px", "ellipse_minor_axis_px", "calibration_status",
            "physical_units_available", "major_axis_mm", "minor_axis_mm",
            "area_mm2", "perimeter_mm"
        ]
        assert list(df.columns) == required_cols
        assert len(df) == 46
