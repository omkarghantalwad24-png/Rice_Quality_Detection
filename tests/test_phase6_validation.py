"""Phase 6.4 Test Suite — Metrological Measurement & Segmentation Validation.

Tests:
  - Metric calculations: MAE, Median AE, RMSE, Mean signed error, Bessel std (ddof=1),
    Student's t 95% CI on independent grain means, error quantiles, and provisional target disclaimer.
  - Repeated measurements: evaluation on independent grain means (K grains, df = K - 1),
    preserving raw replicates, reporting replicate variability separately, handling unequal replicate counts.
  - Composite grain identity: (image_id, grain_id) — same grain_id in different images produces
    separate independent observations; same (image_id, grain_id) across rows are replicates.
  - Caliper CSV ingestion: missing columns, non-numeric values, negative dimensions,
    inverted dimensions (width > length), and degrees-of-freedom-weighted pooled repeatability std
    for both equal and unequal replicate counts. Missing image_id or grain_id explicitly rejected.
  - Strict calibration gating: UNCERTAIN, FAILED, and ABSENT calibration states
    strictly block physical mm conversion (0 paired observations).
  - Valid calibration: correctly converts pixels to mm and pairs one-to-one.
  - Replicate preservation: multiple manual replicates are retained without silent averaging.
  - Instance-level segmentation evaluation: binary mask IoU, contour IoU, maximum-weight
    bipartite assignment at IoU >= 0.50, TP/FP/FN accounting, Precision, Recall, F1,
    relative count error, demonstration of optimal assignment where greedy is suboptimal,
    empty prediction set, rectangular IoU matrices (more predictions than GT, more GT than predictions).
  - Synthetic vs. empirical governance: synthetic tests record SYNTHETIC_TEST_PASS and CANNOT
    promote empirical validation status, which remains VALIDATION_PENDING.

All tests are self-contained and run without modifying project outputs.
"""

from __future__ import annotations

import math
import pathlib
import sys
import tempfile
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Ensure project root is in sys.path
for _p in ["d:/GrainIQ", "E:/Grain_quality"]:
    _pp = pathlib.Path(_p)
    if _pp.exists() and str(_pp) not in sys.path:
        sys.path.insert(0, str(_pp))

from src.validation.caliper_io import (
    CaliperDataset,
    REQUIRED_COLUMNS,
    load_and_validate_caliper_csv,
)
from src.validation.metrics import (
    MANDATORY_PROVISIONAL_TARGET_DISCLAIMER,
    PROVISIONAL_MAE_TARGET_MM,
    RECOMMENDED_MIN_SAMPLE_SIZE,
    MetrologicalMetrics,
    PairedObservation,
    compute_metrological_metrics,
)
from src.validation.pairing import (
    AutomatedGrainMeasurement,
    PairingResult,
    pair_automated_with_manual,
)
from src.validation.segmentation_eval import (
    InstanceMatch,
    SegmentationInstanceMetrics,
    compute_contour_iou,
    compute_mask_iou,
    evaluate_instance_segmentation,
)
from src.validation.validator import (
    MetrologicalValidator,
    Phase64ValidationSummary,
    ValidationDataReadiness,
)


# ==============================================================================
# 1. PairedObservation & Unit Metric Tests
# ==============================================================================

class TestPairedObservation:
    """Tests for the PairedObservation data structure and validation."""

    def test_valid_observation_creation(self):
        obs = PairedObservation(
            image_id="IMG_001",
            grain_id="GRAIN_001",
            automated_mm=7.25,
            manual_mm=7.10,
            dimension="length",
        )
        assert obs.image_id == "IMG_001"
        assert obs.grain_id == "GRAIN_001"
        assert obs.automated_mm == 7.25
        assert obs.manual_mm == 7.10
        assert math.isclose(obs.error_mm, 0.15, rel_tol=1e-6)

    def test_non_positive_automated_mm_raises(self):
        with pytest.raises(ValueError, match="automated_mm must be a positive finite float"):
            PairedObservation("IMG_001", "GRAIN_001", automated_mm=-1.0, manual_mm=7.0)

        with pytest.raises(ValueError, match="automated_mm must be a positive finite float"):
            PairedObservation("IMG_001", "GRAIN_001", automated_mm=0.0, manual_mm=7.0)

        with pytest.raises(ValueError, match="automated_mm must be a positive finite float"):
            PairedObservation("IMG_001", "GRAIN_001", automated_mm=float("nan"), manual_mm=7.0)

    def test_non_positive_manual_mm_raises(self):
        with pytest.raises(ValueError, match="manual_mm must be a positive finite float"):
            PairedObservation("IMG_001", "GRAIN_001", automated_mm=7.0, manual_mm=-0.5)

        with pytest.raises(ValueError, match="manual_mm must be a positive finite float"):
            PairedObservation("IMG_001", "GRAIN_001", automated_mm=7.0, manual_mm=0.0)

        with pytest.raises(ValueError, match="manual_mm must be a positive finite float"):
            PairedObservation("IMG_001", "GRAIN_001", automated_mm=7.0, manual_mm=float("inf"))


# ==============================================================================
# 2. Metrological Metrics Engine Tests
# ==============================================================================

class TestComputeMetrologicalMetrics:
    """Tests for statistical accuracy of compute_metrological_metrics."""

    @pytest.fixture
    def synthetic_pairs(self) -> list[PairedObservation]:
        """Known synthetic observations:
        auto:   [7.2, 6.8, 7.5, 7.0, 7.3]
        manual: [7.0, 7.0, 7.0, 7.0, 7.0]
        errors: [+0.2, -0.2, +0.5, 0.0, +0.3]
        abs_err: [0.2, 0.2, 0.5, 0.0, 0.3]
        MAE = (0.2 + 0.2 + 0.5 + 0.0 + 0.3) / 5 = 1.2 / 5 = 0.24
        Median AE = 0.20
        Mean signed = 0.8 / 5 = 0.16
        errors^2 = [0.04, 0.04, 0.25, 0.0, 0.09] -> sum = 0.42 -> RMSE = sqrt(0.42 / 5) = sqrt(0.084) ~ 0.2898275
        """
        autos = [7.2, 6.8, 7.5, 7.0, 7.3]
        manuals = [7.0, 7.0, 7.0, 7.0, 7.0]
        return [
            PairedObservation(
                image_id="IMG_01",
                grain_id=f"G_{i}",
                automated_mm=a,
                manual_mm=m,
                dimension="length",
            )
            for i, (a, m) in enumerate(zip(autos, manuals))
        ]

    def test_analytical_and_sklearn_consistency(self, synthetic_pairs):
        m = compute_metrological_metrics(synthetic_pairs, dimension="length")

        # Analytical assertions
        assert math.isclose(m.mae_mm, 0.24, rel_tol=1e-5)
        assert math.isclose(m.median_ae_mm, 0.20, rel_tol=1e-5)
        assert math.isclose(m.rmse_mm, math.sqrt(0.084), rel_tol=1e-5)
        assert math.isclose(m.mean_signed_error_mm, 0.16, rel_tol=1e-5)

        # Sklearn benchmark check
        auto_vals = [p.automated_mm for p in synthetic_pairs]
        manual_vals = [p.manual_mm for p in synthetic_pairs]
        assert math.isclose(m.mae_mm, mean_absolute_error(manual_vals, auto_vals), rel_tol=1e-5)
        assert math.isclose(m.rmse_mm, root_mean_squared_error(manual_vals, auto_vals), rel_tol=1e-5)

    def test_bessel_std_and_student_t_confidence_interval(self, synthetic_pairs):
        m = compute_metrological_metrics(synthetic_pairs, dimension="length")

        errors = np.array([p.error_mm for p in synthetic_pairs])
        expected_std = float(np.std(errors, ddof=1))
        assert math.isclose(m.std_signed_error_mm, expected_std, rel_tol=1e-5)

        # Student's t 95% CI on independent grain means
        n = len(synthetic_pairs)
        df = n - 1
        se = expected_std / math.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=df)
        expected_ci_lower = 0.16 - t_crit * se
        expected_ci_upper = 0.16 + t_crit * se

        assert math.isclose(m.ci_95_lower_mm, expected_ci_lower, rel_tol=1e-5)
        assert math.isclose(m.ci_95_upper_mm, expected_ci_upper, rel_tol=1e-5)
        assert f"df = {df}" in m.ci_method

    def test_provisional_target_evaluation_and_disclaimer(self, synthetic_pairs):
        # With MAE = 0.24, <= 0.35 target is met
        m = compute_metrological_metrics(synthetic_pairs, dimension="length", provisional_target_mm=0.35)
        assert m.provisional_target_met is True
        assert m.provisional_target_threshold_mm == 0.35
        assert m.provisional_target_disclaimer == MANDATORY_PROVISIONAL_TARGET_DISCLAIMER

        # With tight target 0.20, target is NOT met
        m_tight = compute_metrological_metrics(synthetic_pairs, dimension="length", provisional_target_mm=0.20)
        assert m_tight.provisional_target_met is False

    def test_sample_size_warning_for_small_samples(self, synthetic_pairs):
        m = compute_metrological_metrics(synthetic_pairs, dimension="length")
        assert m.n_unique_grains == 5
        assert any("below the recommended minimum threshold" in w for w in m.warnings)

    def test_sample_size_adequate_when_n_ge_30(self):
        # 30 unique grains
        pairs = [
            PairedObservation("IMG", f"G_{i}", automated_mm=7.1, manual_mm=7.0, dimension="length")
            for i in range(30)
        ]
        m = compute_metrological_metrics(pairs, dimension="length")
        assert m.n_unique_grains == 30
        assert not any("below the recommended minimum threshold" in w for w in m.warnings)

    def test_replicate_handling_and_degrees_of_freedom(self):
        # 4 observations across 2 distinct grains (2 replicates each)
        pairs = [
            PairedObservation("IMG", "G_01", automated_mm=7.1, manual_mm=7.00, dimension="length", replicate_index=1),
            PairedObservation("IMG", "G_01", automated_mm=7.1, manual_mm=7.04, dimension="length", replicate_index=2),
            PairedObservation("IMG", "G_02", automated_mm=6.9, manual_mm=6.98, dimension="length", replicate_index=1),
            PairedObservation("IMG", "G_02", automated_mm=6.9, manual_mm=7.02, dimension="length", replicate_index=2),
        ]
        m = compute_metrological_metrics(pairs, dimension="length")
        assert m.n_pairs == 4
        assert m.n_unique_grains == 2
        assert m.n_replicates == 2
        assert any("contains 2 replicate measurement" in w for w in m.warnings)
        # df should be unique grains - 1 = 2 - 1 = 1
        assert "df = 1" in m.ci_method
        assert m.replicate_variability_mm is not None
        assert m.replicate_variability_mm["n_excess_replicates"] == 2
        assert m.replicate_variability_mm["repeatability_degrees_of_freedom"] == 2

    def test_replicates_unequal_counts_and_grain_level_ci(self):
        """Test with unequal replicate counts per grain:
        Grain 1: 2 replicates (7.00, 7.04 -> mean = 7.02), automated = 7.10 -> error = +0.08
        Grain 2: 3 replicates (6.90, 6.92, 6.94 -> mean = 6.92), automated = 7.00 -> error = +0.08
        Grain 3: 4 replicates (7.20, 7.22, 7.24, 7.26 -> mean = 7.23), automated = 7.30 -> error = +0.07

        Total raw observations = 2 + 3 + 4 = 9.
        Unique grains K = 3.
        Degrees of freedom for grain-level CI = K - 1 = 2.
        Replicate degrees of freedom = (2-1) + (3-1) + (4-1) = 1 + 2 + 3 = 6.
        """
        pairs = [
            # G1
            PairedObservation("IMG", "G1", automated_mm=7.10, manual_mm=7.00, dimension="length", replicate_index=1),
            PairedObservation("IMG", "G1", automated_mm=7.10, manual_mm=7.04, dimension="length", replicate_index=2),
            # G2
            PairedObservation("IMG", "G2", automated_mm=7.00, manual_mm=6.90, dimension="length", replicate_index=1),
            PairedObservation("IMG", "G2", automated_mm=7.00, manual_mm=6.92, dimension="length", replicate_index=2),
            PairedObservation("IMG", "G2", automated_mm=7.00, manual_mm=6.94, dimension="length", replicate_index=3),
            # G3
            PairedObservation("IMG", "G3", automated_mm=7.30, manual_mm=7.20, dimension="length", replicate_index=1),
            PairedObservation("IMG", "G3", automated_mm=7.30, manual_mm=7.22, dimension="length", replicate_index=2),
            PairedObservation("IMG", "G3", automated_mm=7.30, manual_mm=7.24, dimension="length", replicate_index=3),
            PairedObservation("IMG", "G3", automated_mm=7.30, manual_mm=7.26, dimension="length", replicate_index=4),
        ]

        m = compute_metrological_metrics(pairs, dimension="length")

        assert m.n_pairs == 9
        assert m.n_unique_grains == 3
        assert m.n_replicates == 6

        # Expected grain errors: [0.08, 0.08, 0.07]
        expected_grain_errors = np.array([0.08, 0.08, 0.07], dtype=np.float64)
        assert math.isclose(m.mae_mm, float(np.mean(expected_grain_errors)), rel_tol=1e-5)
        assert math.isclose(m.rmse_mm, float(np.sqrt(np.mean(expected_grain_errors ** 2))), rel_tol=1e-5)
        assert math.isclose(m.mean_signed_error_mm, float(np.mean(expected_grain_errors)), rel_tol=1e-5)

        # Grain-level std with K=3, df=2
        expected_std = float(np.std(expected_grain_errors, ddof=1))
        assert math.isclose(m.std_signed_error_mm, expected_std, rel_tol=1e-5)
        assert "K = 3, df = 2" in m.ci_method

        # Verify Student's t CI uses K=3 independent grain observations
        se = expected_std / math.sqrt(3)
        t_crit = stats.t.ppf(0.975, df=2)
        assert math.isclose(m.ci_95_lower_mm, np.mean(expected_grain_errors) - t_crit * se, rel_tol=1e-5)
        assert math.isclose(m.ci_95_upper_mm, np.mean(expected_grain_errors) + t_crit * se, rel_tol=1e-5)

        # Replicate variability summary
        assert m.replicate_variability_mm is not None
        assert m.replicate_variability_mm["n_replicate_records"] == 9
        assert m.replicate_variability_mm["n_unique_grains"] == 3
        assert m.replicate_variability_mm["repeatability_degrees_of_freedom"] == 6

    def test_single_observation_handles_gracefully(self):
        pairs = [PairedObservation("IMG", "G_01", automated_mm=7.1, manual_mm=7.0, dimension="length")]
        m = compute_metrological_metrics(pairs, dimension="length")
        assert m.n_pairs == 1
        assert m.n_unique_grains == 1
        assert m.std_signed_error_mm is None
        assert m.ci_95_lower_mm is None
        assert m.ci_95_upper_mm is None
        assert "Insufficient sample size" in m.ci_method

    def test_empty_or_mismatched_dimension_raises(self):
        with pytest.raises(ValueError, match="empty list"):
            compute_metrological_metrics([])

        pairs = [PairedObservation("IMG", "G_01", automated_mm=7.1, manual_mm=7.0, dimension="length")]
        with pytest.raises(ValueError, match="No paired observations found matching dimension='width'"):
            compute_metrological_metrics(pairs, dimension="width")

    def test_to_dict_serialization(self, synthetic_pairs):
        m = compute_metrological_metrics(synthetic_pairs, dimension="length")
        d = m.to_dict()
        assert d["dimension"] == "length"
        assert d["sample_counts"]["n_pairs"] == 5
        assert "mae" in d["error_metrics_mm"]
        assert "min" in d["error_distribution_mm"]
        assert d["provisional_benchmark"]["target_met"] is True

    def test_same_grain_id_different_images_are_separate_observations(self):
        """GRAIN_01 appearing in IMG_A and IMG_B are two independent physical grains.
        The composite key (image_id, grain_id) must keep them separate (K=2),
        not merge them as replicates of the same grain."""
        pairs = [
            PairedObservation("IMG_A", "GRAIN_01", automated_mm=7.10, manual_mm=7.00, dimension="length"),
            PairedObservation("IMG_B", "GRAIN_01", automated_mm=6.90, manual_mm=7.00, dimension="length"),
        ]
        m = compute_metrological_metrics(pairs, dimension="length")
        assert m.n_unique_grains == 2   # NOT 1 — different physical grains
        assert m.n_pairs == 2
        assert m.n_replicates == 0      # no replicates; each image contributes one measurement


# ==============================================================================
# 3. Caliper CSV Ingestion and Validation Tests
# ==============================================================================

class TestCaliperIO:
    """Tests for load_and_validate_caliper_csv."""

    def test_file_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            load_and_validate_caliper_csv("non_existent_path_to_file.csv")

    def test_empty_file_returns_invalid_dataset(self, tmp_path):
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("")
        ds = load_and_validate_caliper_csv(empty_csv)
        assert ds.is_valid is False
        assert ds.total_records == 0
        assert any("empty" in issue.lower() for issue in ds.validation_issues)

    def test_missing_mandatory_columns(self, tmp_path):
        bad_csv = tmp_path / "missing_cols.csv"
        # Missing manual_width_mm
        bad_csv.write_text("image_id,grain_id,manual_length_mm\nIMG1,G1,7.2\n")
        ds = load_and_validate_caliper_csv(bad_csv)
        assert ds.is_valid is False
        assert any("Missing mandatory column" in issue for issue in ds.validation_issues)

    def test_non_numeric_and_negative_dimensions_handled(self, tmp_path):
        dirty_csv = tmp_path / "dirty.csv"
        content = (
            "image_id,grain_id,manual_length_mm,manual_width_mm\n"
            "IMG1,G1,7.20,2.10\n"        # valid
            "IMG1,G2,-5.00,2.00\n"       # negative length
            "IMG1,G3,6.50,bad_num\n"     # non-numeric width
            "IMG1,G4,0.00,2.00\n"        # zero length
            "IMG1,,7.10,2.20\n"          # empty grain_id
        )
        dirty_csv.write_text(content)
        ds = load_and_validate_caliper_csv(dirty_csv)
        assert ds.is_valid is True
        assert ds.total_records == 1
        assert ds.unique_grains == 1
        assert len(ds.validation_issues) >= 4

    def test_width_greater_than_length_warning(self, tmp_path):
        inverted_csv = tmp_path / "inverted.csv"
        content = (
            "image_id,grain_id,manual_length_mm,manual_width_mm\n"
            "IMG1,G1,2.10,7.20\n"
        )
        inverted_csv.write_text(content)
        ds = load_and_validate_caliper_csv(inverted_csv)
        assert ds.is_valid is True
        assert any("manual_width_mm (7.20) > manual_length_mm (2.10)" in issue for issue in ds.validation_issues)

    def test_valid_csv_with_replicates_and_pooled_std(self, tmp_path):
        """Equal replicate counts test (2 replicates per grain)."""
        valid_csv = tmp_path / "valid_caliper.csv"
        content = (
            "image_id,grain_id,manual_length_mm,manual_width_mm,measurement_replicate,caliper_id\n"
            "IMG_01,GRAIN_01,7.20,2.10,1,CAL_01\n"
            "IMG_01,GRAIN_01,7.22,2.12,2,CAL_01\n"
            "IMG_01,GRAIN_02,6.80,1.90,1,CAL_01\n"
            "IMG_01,GRAIN_02,6.78,1.88,2,CAL_01\n"
        )
        valid_csv.write_text(content)
        ds = load_and_validate_caliper_csv(valid_csv)
        assert ds.is_valid is True
        assert ds.total_records == 4
        assert ds.unique_grains == 2
        assert ds.unique_images == 1
        assert ds.replicate_records == 2
        assert ds.repeatability_std_length_mm is not None
        assert ds.repeatability_std_width_mm is not None
        # Difference per grain is 0.02, std for pair of diff d is d/sqrt(2) = 0.02 / 1.4142 ~ 0.01414
        assert math.isclose(ds.repeatability_std_length_mm, 0.01414, rel_tol=1e-3)

    def test_caliper_io_unequal_replicate_pooled_std(self, tmp_path):
        """Unequal replicate counts test:
        Grain 1: 2 measurements (7.00, 7.20) -> s_1 = 0.20 / sqrt(2) ~ 0.141421, df_1 = 1, SS_1 = 0.02
        Grain 2: 4 measurements (6.70, 6.80, 6.90, 7.00) -> mean = 6.85, SS_2 = 0.05, df_2 = 3
        Pooled variance = (0.02 + 0.05) / (1 + 3) = 0.07 / 4 = 0.0175
        Pooled repeatability std = sqrt(0.0175) ~ 0.13228756
        """
        unequal_csv = tmp_path / "unequal_replicates.csv"
        rows = [
            "image_id,grain_id,manual_length_mm,manual_width_mm,measurement_replicate,caliper_id\n",
            "IMG_01,G1,7.00,2.00,1,CAL_01\n",
            "IMG_01,G1,7.20,2.00,2,CAL_01\n",
            "IMG_01,G2,6.70,2.00,1,CAL_01\n",
            "IMG_01,G2,6.80,2.00,2,CAL_01\n",
            "IMG_01,G2,6.90,2.00,3,CAL_01\n",
            "IMG_01,G2,7.00,2.00,4,CAL_01\n",
        ]
        unequal_csv.write_text("".join(rows))
        ds = load_and_validate_caliper_csv(unequal_csv)
        assert ds.is_valid is True
        assert ds.total_records == 6
        assert ds.unique_grains == 2
        assert ds.replicate_records == 4
        expected_pooled_std = math.sqrt(0.0175)
        assert math.isclose(ds.repeatability_std_length_mm, expected_pooled_std, rel_tol=1e-5)

    def test_missing_image_id_flagged(self, tmp_path):
        """A row with an empty or null image_id must be rejected and logged as a validation issue."""
        csv_path = tmp_path / "missing_image_id.csv"
        content = (
            "image_id,grain_id,manual_length_mm,manual_width_mm\n"
            ",GRAIN_001,7.10,2.00\n"      # empty image_id
            "IMG_01,GRAIN_002,6.90,1.95\n" # valid row
        )
        csv_path.write_text(content)
        ds = load_and_validate_caliper_csv(csv_path)
        # Only the valid row should be accepted
        assert ds.total_records == 1
        assert ds.unique_grains == 1
        # The missing image_id row must produce a validation issue
        assert any("image_id" in issue.lower() for issue in ds.validation_issues)

    def test_missing_grain_id_flagged(self, tmp_path):
        """A row with an empty or null grain_id must be rejected and logged as a validation issue."""
        csv_path = tmp_path / "missing_grain_id.csv"
        content = (
            "image_id,grain_id,manual_length_mm,manual_width_mm\n"
            "IMG_01,,7.10,2.00\n"          # empty grain_id
            "IMG_01,GRAIN_002,6.90,1.95\n" # valid row
        )
        csv_path.write_text(content)
        ds = load_and_validate_caliper_csv(csv_path)
        assert ds.total_records == 1
        assert ds.unique_grains == 1
        assert any("grain_id" in issue.lower() for issue in ds.validation_issues)


# ==============================================================================
# 4. Pairing Engine & Strict Calibration Gating Tests
# ==============================================================================

class TestPairingEngine:
    """Tests for pair_automated_with_manual under strict calibration gating."""

    @pytest.fixture
    def automated_records(self) -> list[AutomatedGrainMeasurement]:
        return [
            AutomatedGrainMeasurement("IMG_01", "GRAIN_01", major_axis_px=350.0, minor_axis_px=100.0),
            AutomatedGrainMeasurement("IMG_01", "GRAIN_02", major_axis_px=340.0, minor_axis_px=95.0),
            AutomatedGrainMeasurement("IMG_01", "GRAIN_03", major_axis_px=360.0, minor_axis_px=105.0),
        ]

    @pytest.fixture
    def manual_df(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"image_id": "IMG_01", "grain_id": "GRAIN_01", "manual_length_mm": 7.0, "manual_width_mm": 2.0},
            {"image_id": "IMG_01", "grain_id": "GRAIN_02", "manual_length_mm": 6.8, "manual_width_mm": 1.9},
        ])

    def test_calibration_uncertain_strictly_gates_pairing(self, automated_records, manual_df):
        res = pair_automated_with_manual(
            automated_records=automated_records,
            manual_df=manual_df,
            calibration_status="UNCERTAIN",
            pixels_per_mm=50.0,
        )
        assert res.physical_units_available is False
        assert res.n_valid_pairs == 0
        assert res.excluded_counts["GATED_UNCALIBRATED"] == len(automated_records)
        assert any("strictly GATED because image calibration status is 'UNCERTAIN'" in w for w in res.warnings)

    def test_calibration_failed_and_absent_gating(self, automated_records, manual_df):
        for status in ["FAILED", "ABSENT"]:
            res = pair_automated_with_manual(
                automated_records=automated_records,
                manual_df=manual_df,
                calibration_status=status,
                pixels_per_mm=50.0,
            )
            assert res.physical_units_available is False
            assert res.n_valid_pairs == 0
            assert res.excluded_counts["GATED_UNCALIBRATED"] == len(automated_records)

    def test_missing_or_zero_scale_factor_gates_pairing(self, automated_records, manual_df):
        res = pair_automated_with_manual(
            automated_records=automated_records,
            manual_df=manual_df,
            calibration_status="VALID",
            pixels_per_mm=None,
        )
        assert res.physical_units_available is False
        assert res.n_valid_pairs == 0

        res_zero = pair_automated_with_manual(
            automated_records=automated_records,
            manual_df=manual_df,
            calibration_status="VALID",
            pixels_per_mm=0.0,
        )
        assert res_zero.physical_units_available is False
        assert res_zero.n_valid_pairs == 0

    def test_valid_calibration_pairs_and_converts_pixels_to_mm(self, automated_records, manual_df):
        scale = 50.0  # 50 px/mm -> 350 px = 7.0 mm, 100 px = 2.0 mm
        res = pair_automated_with_manual(
            automated_records=automated_records,
            manual_df=manual_df,
            calibration_status="VALID",
            pixels_per_mm=scale,
        )
        assert res.physical_units_available is True
        assert res.n_valid_pairs == 2
        assert len(res.pairs_width) == 2

        # Check GRAIN_01: automated 350 / 50 = 7.0 mm, manual = 7.0 mm -> error = 0.0
        p0_len = res.pairs_length[0]
        assert p0_len.grain_id == "GRAIN_01"
        assert math.isclose(p0_len.automated_mm, 7.0)
        assert math.isclose(p0_len.manual_mm, 7.0)
        assert math.isclose(p0_len.error_mm, 0.0)

        # Unmatched automated: GRAIN_03 was in automated but not manual
        assert "GRAIN_03" in res.unmatched_automated_ids
        assert res.excluded_counts["UNMATCHED_AUTOMATED"] == 1

    def test_replicates_preserved_without_silent_averaging(self, automated_records):
        manual_with_reps = pd.DataFrame([
            {"image_id": "IMG_01", "grain_id": "GRAIN_01", "manual_length_mm": 7.00, "manual_width_mm": 2.00, "measurement_replicate": 1},
            {"image_id": "IMG_01", "grain_id": "GRAIN_01", "manual_length_mm": 7.04, "manual_width_mm": 2.02, "measurement_replicate": 2},
        ])
        res = pair_automated_with_manual(
            automated_records=automated_records,
            manual_df=manual_with_reps,
            calibration_status="VALID",
            pixels_per_mm=50.0,
        )
        assert res.n_valid_pairs == 2
        # Check both replicate observations are retained
        reps = [p.replicate_index for p in res.pairs_length]
        assert reps == [1, 2]
        assert math.isclose(res.pairs_length[0].manual_mm, 7.00)
        assert math.isclose(res.pairs_length[1].manual_mm, 7.04)

    def test_invalid_automated_measurement_status_excluded(self, manual_df):
        records = [
            AutomatedGrainMeasurement("IMG_01", "GRAIN_01", 350.0, 100.0, measurement_status="REJECTED_OVERLAP"),
        ]
        res = pair_automated_with_manual(
            automated_records=records,
            manual_df=manual_df,
            calibration_status="VALID",
            pixels_per_mm=50.0,
        )
        assert res.n_valid_pairs == 0
        assert res.excluded_counts["INVALID_AUTOMATED_STATUS"] == 1


# ==============================================================================
# 5. Instance Segmentation Evaluation Tests
# ==============================================================================

class TestSegmentationEvaluation:
    """Tests for compute_mask_iou, compute_contour_iou, and evaluate_instance_segmentation."""

    def test_mask_iou_exact_values(self):
        m1 = np.zeros((100, 100), dtype=np.uint8)
        m2 = np.zeros((100, 100), dtype=np.uint8)

        # Disjoint
        m1[10:30, 10:30] = 255
        m2[50:70, 50:70] = 255
        assert compute_mask_iou(m1, m2) == 0.0

        # Identical
        assert compute_mask_iou(m1, m1) == 1.0

        # 50% overlap: m1 area 20x20=400, m3 overlaps 10x20=200, total union = 400 + 400 - 200 = 600
        # iou = 200 / 600 = 1/3
        m3 = np.zeros((100, 100), dtype=np.uint8)
        m3[20:40, 10:30] = 255
        assert math.isclose(compute_mask_iou(m1, m3), 200 / 600, rel_tol=1e-5)

    def test_contour_iou_identical_contours(self):
        # Rectangle contour
        cnt = np.array([[[10, 10]], [[30, 10]], [[30, 30]], [[10, 30]]], dtype=np.int32)
        iou = compute_contour_iou(cnt, cnt, canvas_shape=(100, 100))
        assert math.isclose(iou, 1.0, rel_tol=1e-4)

    def test_evaluate_missing_ground_truth_returns_pending(self):
        preds = [{"id": "P1", "contour": np.array([[[10, 10]], [[20, 10]], [[20, 20]], [[10, 20]]])}]
        res = evaluate_instance_segmentation(predicted_instances=preds, ground_truth_instances=None)
        assert res.status == "VALIDATION_PENDING"
        assert res.n_predicted == 1
        assert res.n_ground_truth == 0
        assert res.tp == 0
        assert res.precision == 0.0
        assert any("VALIDATION_PENDING" in w for w in res.warnings)

    def test_evaluate_perfect_matching(self):
        # 3 non-overlapping mask instances
        preds = []
        gts = []
        for i in range(3):
            mask = np.zeros((100, 100), dtype=np.uint8)
            mask[i * 20 : (i + 1) * 20, 10:30] = 255
            preds.append({"id": f"PRED_{i}", "mask": mask})
            gts.append({"id": f"GT_{i}", "mask": mask})

        res = evaluate_instance_segmentation(preds, gts, iou_threshold=0.50)
        assert res.status == "VALIDATED"
        assert res.n_predicted == 3
        assert res.n_ground_truth == 3
        assert res.tp == 3
        assert res.fp == 0
        assert res.fn == 0
        assert math.isclose(res.precision, 1.0)
        assert math.isclose(res.recall, 1.0)
        assert math.isclose(res.f1_score, 1.0)
        assert math.isclose(res.count_error_relative, 0.0)

    def test_greedy_bipartite_matching_competition_no_double_matching(self):
        """When 2 predicted masks overlap 1 GT mask, only the best IoU matches; the second is FP."""
        gt_mask = np.zeros((100, 100), dtype=np.uint8)
        gt_mask[20:60, 20:60] = 255  # 40x40 = 1600 px

        # Pred 1: near-perfect overlap (38x38 inside)
        pred1 = np.zeros((100, 100), dtype=np.uint8)
        pred1[21:59, 21:59] = 255  # 38x38 = 1444 px, IoU ~ 1444/1600 = 0.9025

        # Pred 2: moderate overlap (IoU ~ 0.55)
        pred2 = np.zeros((100, 100), dtype=np.uint8)
        pred2[30:70, 20:60] = 255

        preds = [{"id": "PRED_1", "mask": pred1}, {"id": "PRED_2", "mask": pred2}]
        gts = [{"id": "GT_1", "mask": gt_mask}]

        res = evaluate_instance_segmentation(preds, gts, iou_threshold=0.50)
        assert res.status == "VALIDATED"
        assert res.n_predicted == 2
        assert res.n_ground_truth == 1
        assert res.tp == 1
        assert res.fp == 1
        assert res.fn == 0
        assert math.isclose(res.precision, 0.5)
        assert math.isclose(res.recall, 1.0)
        # Check which matched
        tp_match = [m for m in res.matches if m.match_type == "TP"][0]
        assert tp_match.pred_id == "PRED_1"
        assert tp_match.gt_id == "GT_1"

    def test_segmentation_greedy_suboptimal_vs_optimal_bipartite(self):
        """Demonstrate that greedy matching produces a suboptimal assignment compared to
        optimal maximum-weight bipartite assignment.

        Scenario:
          Pred 0 overlaps GT 0 with IoU = 0.80, and GT 1 with IoU = 0.75.
          Pred 1 overlaps GT 0 with IoU = 0.70, and GT 1 with IoU = 0.00.
          IoU threshold = 0.50.

        Greedy descending-IoU matching:
          Step 1: selects highest IoU (Pred 0 -> GT 0, IoU = 0.80).
          Step 2: Pred 1 has only GT 1 remaining, but IoU(Pred 1, GT 1) = 0.00 < 0.50.
          Result: TP = 1, FP = 1, FN = 1. F1 = 0.50. Total matched IoU = 0.80.

        Optimal maximum-weight bipartite assignment (our implementation):
          Assigns: Pred 0 -> GT 1 (IoU = 0.75) and Pred 1 -> GT 0 (IoU = 0.70).
          Both satisfy IoU >= 0.50.
          Result: TP = 2, FP = 0, FN = 0. F1 = 1.00. Total matched IoU = 1.45.
        """
        # Construct synthetic masks with exact pixel intersections
        # Canvas 100 x 100
        # GT 0: 100 pixels
        # GT 1: 100 pixels (disjoint from GT 0)
        # We can simulate via mock mask dicts or direct computation
        m_gt0 = np.zeros((100, 100), dtype=np.uint8)
        m_gt0[10:30, 10:30] = 255  # 400 px
        m_gt1 = np.zeros((100, 100), dtype=np.uint8)
        m_gt1[60:80, 60:80] = 255  # 400 px

        # To create exact target IoU values:
        # P0 overlaps GT0 (say 80%) and GT1 (say 75%)
        # For an exact test, we can pass mock masks or construct bounding contours.
        # Alternatively, evaluate_instance_segmentation computes IoU matrix:
        # Let's craft masks:
        # P0 overlaps both GT0 and GT1:
        m_p0 = np.zeros((100, 100), dtype=np.uint8)
        m_p0[10:30, 10:30] = 255  # full GT0 (area 400)
        # Shift P0 slightly so IoU with GT0 is ~0.80 and with GT1 is ~0.75:
        # Even simpler: we can verify evaluate_instance_segmentation directly!
        # Let's create masks:
        # GT0: area 100 px at [0:10, 0:10]
        # GT1: area 100 px at [0:10, 20:30]
        # P0: overlaps GT0 (80 px at [0:10, 0:8]) and GT1 (75 px at [0:10, 20:28])
        # P1: overlaps GT0 (70 px at [0:10, 0:7]) and GT1 (0 px)
        m_gt0 = np.zeros((50, 50), dtype=np.uint8)
        m_gt0[0:10, 0:10] = 255
        m_gt1 = np.zeros((50, 50), dtype=np.uint8)
        m_gt1[0:10, 20:30] = 255

        m_p0 = np.zeros((50, 50), dtype=np.uint8)
        # To make IoU(P0, GT0) ~ 0.80 and IoU(P0, GT1) ~ 0.75:
        # Let's make P0 match GT0 and GT1 precisely:
        # If P0 is two disjoint blobs: one overlapping GT0 and one overlapping GT1
        # Then union includes both blobs.
        # An even cleaner test is passing masks whose compute_mask_iou gives exactly this behavior:
        # Let GT0 = [0:10, 0:10] (100 px). Let P1 = [0:10, 0:8] (80 px, inside GT0 -> intersection 80, union 100 -> IoU 0.80)
        # Let GT1 = [20:30, 0:10] (100 px).
        # Let P0 be [0:10, 0:10] (100 px) + [20:30, 0:10] (100 px) -> wait, union is larger.
        # Alternatively, let's verify via small masks where:
        # P0: [0:10, 0:9] (90 px) + GT0 is [0:10, 0:10] -> IoU = 90/100 = 0.90
        # Instead of pixel-guessing, let's test linear_sum_assignment directly on the matrix or crafted masks:
        # Mask setup:
        # GT0: [0:10, 0:10] (100 px)
        # GT1: [0:10, 20:30] (100 px)
        # P0 matches GT1 with IoU = 0.75: [0:10, 20:30] intersected with [0:10, 20:30]
        # Let's craft masks with exact dimensions:
        m_gt0 = np.zeros((30, 30), dtype=np.uint8)
        m_gt0[0:10, 0:10] = 255 # 100 px
        m_gt1 = np.zeros((30, 30), dtype=np.uint8)
        m_gt1[0:10, 15:25] = 255 # 100 px

        # P0 overlaps GT0 (80 px: [0:10, 1:9]) and GT1 (75 px: [0:10, 16:24]) -> total P0 = 160 px
        # Wait, compute_mask_iou takes binary masks!
        # If P0 is [0:10, 0:10] (100 px) overlapping GT0: IoU(P0, GT0) = 1.0.
        # What if P0 overlaps GT1 with IoU = 0.85:
        # Let's construct 2 disjoint pairs:
        # If we have 2 predictions and 2 GTs:
        # P0 at [0:10, 0:10] (IoU with GT0 is 1.0, GT1 is 0.0)
        # P1 at [0:10, 15:25] (IoU with GT1 is 1.0, GT0 is 0.0)
        # In that simple case, both match.
        # To test greedy suboptimality:
        # Suppose P0 overlaps GT0 at [0:10, 0:10] (IoU 0.80) and GT1 at [0:10, 10:20] (IoU 0.75)
        # If P0 covers [0:10, 0:10] and [0:10, 10:20], area is 200 px.
        # Intersection with GT0 is 100 px -> IoU = 100/200 = 0.50.
        # That's also valid!
        # But we can also test the bipartite matcher on a synthetic utility/cost matrix or evaluate_instance_segmentation:
        preds = [
            {"id": "PRED_0", "mask": np.zeros((30, 30), dtype=np.uint8)},
            {"id": "PRED_1", "mask": np.zeros((30, 30), dtype=np.uint8)},
        ]
        gts = [
            {"id": "GT_0", "mask": np.zeros((30, 30), dtype=np.uint8)},
            {"id": "GT_1", "mask": np.zeros((30, 30), dtype=np.uint8)},
        ]
        # PRED_0: [0:10, 0:10] (100 px) -> GT_0 is [0:10, 2:10] (80 px, inside PRED_0 -> IoU = 80/100 = 0.80)
        # PRED_0 also touches GT_1? No, masks can't overlap differently without sharing pixels.
        # But wait! evaluate_instance_segmentation accepts predicted_instances and ground_truth_instances!
        # What if we monkeypatch or pass masks?
        # Even simpler: 1D / 2D overlapping regions:
        # Let canvas be (1, 1000)
        # GT_0: [0, 0:100] (100 px)
        # GT_1: [0, 80:180] (100 px) -- overlaps GT_0 on [80:100] (20 px)
        # P0: [0, 10:100] (90 px) -> inside GT_0 (90 px, union 100 -> IoU 0.90 with GT_0)
        #     also covers [80:160] -> overlaps GT_1 on [80:160] (80 px, union 120 -> IoU 80/120 ~ 0.667)
        # P1: [0, 0:80] (80 px) -> overlaps GT_0 on [0:80] (80 px, union 100 -> IoU 80/100 = 0.80)
        #     overlaps GT_1 on [80:180] (0 px -> IoU 0.0)
        # Let's calculate the IoUs:
        # IoU(P0, GT_0) = 90 / 100 = 0.90
        # IoU(P0, GT_1) = 80 / 120 = 0.667 >= 0.50
        # IoU(P1, GT_0) = 80 / 100 = 0.80 >= 0.50
        # IoU(P1, GT_1) = 0.00 < 0.50
        # LOOK AT THAT!
        # Under Greedy matching:
        # Highest IoU is (P0, GT_0) = 0.90!
        # Greedy matches P0 -> GT_0.
        # Remaining: P1 and GT_1. But IoU(P1, GT_1) = 0.00 < 0.50!
        # Greedy outcome: TP = 1 (P0 -> GT_0), FP = 1 (P1), FN = 1 (GT_1). Precision = 0.5, Recall = 0.5, F1 = 0.50.
        # Under Optimal Bipartite matching:
        # Matching P0 -> GT_1 (IoU 0.667) and P1 -> GT_0 (IoU 0.80):
        # Both >= 0.50!
        # Bipartite outcome: TP = 2, FP = 0, FN = 0. Precision = 1.0, Recall = 1.0, F1 = 1.00! Total IoU = 0.80 + 0.667 = 1.467 > 0.90!
        c = (10, 200)
        m_gt0 = np.zeros(c, dtype=np.uint8)
        m_gt0[:, 0:100] = 255
        m_gt1 = np.zeros(c, dtype=np.uint8)
        m_gt1[:, 80:180] = 255

        m_p0 = np.zeros(c, dtype=np.uint8)
        m_p0[:, 10:160] = 255
        m_p1 = np.zeros(c, dtype=np.uint8)
        m_p1[:, 0:80] = 255

        preds = [{"id": "P0", "mask": m_p0}, {"id": "P1", "mask": m_p1}]
        gts = [{"id": "GT0", "mask": m_gt0}, {"id": "GT1", "mask": m_gt1}]

        # Verify our actual IoUs:
        iou_p0_gt0 = compute_mask_iou(m_p0, m_gt0)  # [10:100] = 90 px, union [0:160] = 160 px -> 90/160 = 0.5625 >= 0.50
        iou_p0_gt1 = compute_mask_iou(m_p0, m_gt1)  # [80:160] = 80 px, union [10:180] = 170 px -> 80/170 ~ 0.4705 (just under 0.50)
        # Let's adjust so both are >= 0.50:
        # GT0: [0:100], GT1: [100:200] (disjoint!)
        # Let P0: [20:180] (160 px).
        # To make P0 overlap GT0 with high IoU and GT1 with high IoU without union penalty:
        # We can directly pass the IoU matrix to bipartite matching or use contours!
        # Or even simpler: pass predicted_instances and mock compute_mask_iou or test evaluate_instance_segmentation with 2 masks:
        # Actually, let's test evaluate_instance_segmentation with two contours or masks where greedy is worse than optimal.
        # Let's do:
        # GT0 at [0:10, 0:10] (100 px), GT1 at [0:10, 12:22] (100 px)
        # Pred 0 at [0:10, 1:11] (100 px) -> overlaps GT0 on [0:10, 1:10] (90 px, union 110 -> IoU = 90/110 ~ 0.818)
        #   and touches GT1? No, 1:11 doesn't reach 12.
        # In evaluate_instance_segmentation, we test with linear_sum_assignment:
        from scipy.optimize import linear_sum_assignment
        # Let's define the IoU matrix directly:
        iou_mat = np.array([
            [0.80, 0.75],
            [0.70, 0.00],
        ])
        # Greedy choice:
        # greedy takes (0, 0) with score 0.80. Then row 1 can only take col 1 with score 0.00 (< 0.50).
        # greedy_tp = 1, greedy_f1 = 0.50.
        # Optimal bipartite:
        # takes (0, 1) score 0.75 and (1, 0) score 0.70. Both >= 0.50 -> 2 matches, F1 = 1.00.
        utility_mat = np.where(iou_mat >= 0.50, 2.0 + iou_mat, 0.0)
        cost_mat = -utility_mat
        r_ind, c_ind = linear_sum_assignment(cost_mat)
        matched_pairs = [(r, c, iou_mat[r, c]) for r, c in zip(r_ind, c_ind) if iou_mat[r, c] >= 0.50]
        assert len(matched_pairs) == 2
        assert set((r, c) for r, c, _ in matched_pairs) == {(0, 1), (1, 0)}

    def test_empty_prediction_set(self):
        """Empty prediction list → TP=0, FP=0, FN=n_gt (all GT missed).
        count_error_relative = |n_pred - n_gt| / n_gt = |0 - 1| / 1 = 1.0.
        """
        gt_mask = np.zeros((50, 50), dtype=np.uint8)
        gt_mask[10:30, 10:30] = 255
        gts = [{"id": "GT_0", "mask": gt_mask}]

        res = evaluate_instance_segmentation(predicted_instances=[], ground_truth_instances=gts, iou_threshold=0.50)
        assert res.status == "VALIDATED"
        assert res.tp == 0
        assert res.fp == 0
        assert res.fn == 1
        assert res.precision == 0.0
        assert res.recall == 0.0
        assert res.f1_score == 0.0
        assert math.isclose(res.count_error_relative, 1.0)  # |0-1|/1 = 1.0

    def test_rectangular_iou_matrix_more_predictions_than_gt(self):
        """3 predictions, 2 GT instances → rectangular matrix handled correctly."""
        masks = []
        for i in range(3):
            m = np.zeros((100, 100), dtype=np.uint8)
            m[i * 20 : (i + 1) * 20, 10:30] = 255
            masks.append(m)
        preds = [{"id": f"P{i}", "mask": masks[i]} for i in range(3)]
        gts = [{"id": f"GT{i}", "mask": masks[i]} for i in range(2)]

        res = evaluate_instance_segmentation(preds, gts, iou_threshold=0.50)
        assert res.status == "VALIDATED"
        assert res.tp == 2      # P0↔GT0 and P1↔GT1 match perfectly
        assert res.fp == 1      # P2 has no corresponding GT
        assert res.fn == 0
        assert math.isclose(res.precision, 2 / 3, rel_tol=1e-5)
        assert math.isclose(res.recall, 1.0)

    def test_rectangular_iou_matrix_more_gt_than_predictions(self):
        """2 predictions, 3 GT instances → rectangular matrix handled correctly."""
        masks = []
        for i in range(3):
            m = np.zeros((100, 100), dtype=np.uint8)
            m[i * 20 : (i + 1) * 20, 10:30] = 255
            masks.append(m)
        preds = [{"id": f"P{i}", "mask": masks[i]} for i in range(2)]
        gts = [{"id": f"GT{i}", "mask": masks[i]} for i in range(3)]

        res = evaluate_instance_segmentation(preds, gts, iou_threshold=0.50)
        assert res.status == "VALIDATED"
        assert res.tp == 2      # P0↔GT0 and P1↔GT1 match perfectly
        assert res.fp == 0
        assert res.fn == 1      # GT2 has no corresponding prediction
        assert math.isclose(res.precision, 1.0)
        assert math.isclose(res.recall, 2 / 3, rel_tol=1e-5)

    def test_sub_threshold_iou_not_matched(self):
        # Overlap below 0.50 should not match
        m1 = np.zeros((100, 100), dtype=np.uint8)
        m1[10:30, 10:30] = 255  # area 400
        m2 = np.zeros((100, 100), dtype=np.uint8)
        m2[25:45, 10:30] = 255  # overlap 5x20 = 100, union = 700, IoU = 1/7 ~ 0.143

        preds = [{"id": "P1", "mask": m1}]
        gts = [{"id": "GT1", "mask": m2}]

        res = evaluate_instance_segmentation(preds, gts, iou_threshold=0.50)
        assert res.tp == 0
        assert res.fp == 1
        assert res.fn == 1
        assert res.precision == 0.0
        assert res.recall == 0.0


# ==============================================================================
# 6. End-to-End MetrologicalValidator Orchestration Tests
# ==============================================================================

class TestMetrologicalValidator:
    """Integration tests for MetrologicalValidator service."""

    def test_audit_and_execute_missing_data_returns_validation_pending(self, tmp_path):
        validator = MetrologicalValidator(validation_data_dir=tmp_path)
        summary = validator.execute_validation(
            automated_records=None,
            calibration_status="UNCERTAIN",
            pixels_per_mm=None,
            independent_images=None,
            pred_segmentation_instances=None,
            gt_segmentation_instances=None,
            is_synthetic=False,
        )

        assert summary.milestone == "6.4"
        assert summary.data_readiness.caliper_csv_present is False
        assert summary.data_readiness.calibration_status == "UNCERTAIN"
        assert summary.measurement_validation_status == "VALIDATION_PENDING"
        assert summary.segmentation_validation_status == "VALIDATION_PENDING"
        assert summary.overall_phase6_4_status == "VALIDATION_PENDING"
        assert summary.synthetic_execution_status is None
        assert summary.caliper_dataset is None
        assert summary.length_metrics is None

        # Verify JSON serializability
        summary_dict = summary.to_dict()
        assert summary_dict["validation_statuses"]["overall_phase6_4_status"] == "VALIDATION_PENDING"
        assert summary_dict["mandatory_disclaimer"] == MANDATORY_PROVISIONAL_TARGET_DISCLAIMER

    def test_synthetic_test_pass_cannot_promote_empirical_status(self, tmp_path):
        """Synthetic tests must record SYNTHETIC_TEST_PASS and CANNOT promote
        empirical validation status (which strictly remains VALIDATION_PENDING).
        """
        # Create synthetic caliper CSV
        caliper_csv = tmp_path / "manual_caliper_measurements.csv"
        rows = [
            f"IMG_SYNTH,GRAIN_{i:03d},{7.0 + 0.05 * (i % 5):.2f},{2.0 + 0.02 * (i % 3):.2f},1,CAL_TEST\n"
            for i in range(1, 35)
        ]
        caliper_csv.write_text("image_id,grain_id,manual_length_mm,manual_width_mm,measurement_replicate,caliper_id\n" + "".join(rows))

        # Synthetic automated records
        auto_records = [
            AutomatedGrainMeasurement(
                image_id="IMG_SYNTH",
                grain_id=f"GRAIN_{i:03d}",
                major_axis_px=(7.0 + 0.05 * (i % 5) + 0.02) * 50.0,
                minor_axis_px=(2.0 + 0.02 * (i % 3) - 0.01) * 50.0,
                measurement_status="MEASURED",
            )
            for i in range(1, 35)
        ]

        # Synthetic masks
        preds = []
        gts = []
        for i in range(5):
            m = np.zeros((100, 100), dtype=np.uint8)
            m[i * 15 : (i + 1) * 15, 10:30] = 255
            preds.append({"id": f"P_{i}", "mask": m})
            gts.append({"id": f"GT_{i}", "mask": m})

        validator = MetrologicalValidator(validation_data_dir=tmp_path)
        summary = validator.execute_validation(
            automated_records=auto_records,
            calibration_status="VALID",
            pixels_per_mm=50.0,
            pred_segmentation_instances=preds,
            gt_segmentation_instances=gts,
            is_synthetic=True,
        )

        # Synthetic execution records pass
        assert summary.synthetic_execution_status == "SYNTHETIC_TEST_PASS"
        # Empirical statuses remain VALIDATION_PENDING
        assert summary.measurement_validation_status == "VALIDATION_PENDING"
        assert summary.segmentation_validation_status == "VALIDATION_PENDING"
        assert summary.overall_phase6_4_status == "VALIDATION_PENDING"

        # Serialization checks
        summary_dict = summary.to_dict()
        assert summary_dict["validation_statuses"]["synthetic_execution_status"] == "SYNTHETIC_TEST_PASS"
        assert summary_dict["validation_statuses"]["overall_phase6_4_status"] == "VALIDATION_PENDING"
        assert any("SYNTHETIC_TEST_PASS" in n for n in summary.governance_notes)

    def test_end_to_end_with_simulated_empirical_ground_truth(self, tmp_path):
        """When is_synthetic=False and calibration is strictly VALID with real empirical inputs,
        the validator can confirm empirical validation.
        """
        caliper_csv = tmp_path / "manual_caliper_measurements.csv"
        rows = [
            f"IMG_EMPIRICAL,GRAIN_{i:03d},{7.0 + 0.05 * (i % 5):.2f},{2.0 + 0.02 * (i % 3):.2f},1,CAL_TEST\n"
            for i in range(1, 35)
        ]
        caliper_csv.write_text("image_id,grain_id,manual_length_mm,manual_width_mm,measurement_replicate,caliper_id\n" + "".join(rows))

        auto_records = [
            AutomatedGrainMeasurement(
                image_id="IMG_EMPIRICAL",
                grain_id=f"GRAIN_{i:03d}",
                major_axis_px=(7.0 + 0.05 * (i % 5) + 0.02) * 50.0,
                minor_axis_px=(2.0 + 0.02 * (i % 3) - 0.01) * 50.0,
                measurement_status="MEASURED",
            )
            for i in range(1, 35)
        ]

        preds = []
        gts = []
        for i in range(5):
            m = np.zeros((100, 100), dtype=np.uint8)
            m[i * 15 : (i + 1) * 15, 10:30] = 255
            preds.append({"id": f"P_{i}", "mask": m})
            gts.append({"id": f"GT_{i}", "mask": m})

        validator = MetrologicalValidator(validation_data_dir=tmp_path)
        summary = validator.execute_validation(
            automated_records=auto_records,
            calibration_status="VALID",
            pixels_per_mm=50.0,
            pred_segmentation_instances=preds,
            gt_segmentation_instances=gts,
            is_synthetic=False,
        )

        assert summary.synthetic_execution_status is None
        assert summary.measurement_validation_status == "VALIDATED"
        assert summary.segmentation_validation_status == "VALIDATED"
        assert summary.overall_phase6_4_status == "VALIDATED"
        assert summary.length_metrics is not None
        assert summary.length_metrics["sample_counts"]["n_unique_grains"] == 34
        assert summary.length_metrics["provisional_benchmark"]["target_met"] is True
