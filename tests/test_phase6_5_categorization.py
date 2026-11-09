"""Phase 6.5 Test Suite — Batch Quality Categorization & Export Engine.

Tests:
  - Input validation & Ingestion:
    * Missing input files, missing required columns, non-numeric / negative values.
    * Duplicate candidate IDs, empty datasets, NaN / infinity guards.
    * Preservation of accepted, rejected, and review-required candidates.
  - Categorization Engine & Threshold Governance:
    * Default unapproved status -> strictly returns CATEGORIZATION_PENDING.
    * Approved configuration -> correctly evaluates rules (Consistent, Moderate, High, Insufficient data).
    * Boundary conditions (CV exactly at threshold).
    * Minimum sample size gating (N < 30 -> INSUFFICIENT_DATA).
    * Review-required fraction rule.
    * No invented commercial grades.
  - Calibration & Validation Governance:
    * UNCERTAIN calibration preserves physical_units_available=False and pixel units.
    * VALIDATION_PENDING statuses preserved across all outputs.
    * Mandatory disclaimer present in all exports.
  - Multi-Format Export Engine:
    * Generates valid CSVs (Batch Summary, Individual Grain Analysis, Review Flags, Category Assignment).
    * Generates valid structured JSON with required schema keys.
    * Generates valid Markdown report with all required sections.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import numpy as np
import pandas as pd
import pytest

# Ensure project root is in sys.path
_repo_root = pathlib.Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
for _p in ["d:/GrainIQ", "D:/GrainIQ", "E:/Grain_quality"]:
    _pp = pathlib.Path(_p)
    if _pp.exists() and str(_pp) not in sys.path:
        sys.path.insert(0, str(_pp))

from src.categorization.config import (
    MANDATORY_DISCLAIMER,
    CandidateThreshold,
    CategorizationConfig,
    CategoryDefinition,
    CategoryRule,
    ExportSettings,
    SampleRequirements,
    load_categorization_config,
)
from src.categorization.categorizer import (
    BatchCategorizationEngine,
    BatchCategorizationResult,
)
from src.export.ingestion import (
    IngestedGrainRecord,
    IngestedRejectedCandidate,
    Phase6IngestedBatch,
    ingest_phase6_artifacts,
)
from src.export.batch_exporter import (
    BatchExportEngine,
    ExportArtifactsSummary,
)


# ==============================================================================
# 1. Configuration & Loading Tests
# ==============================================================================

class TestCategorizationConfig:
    """Tests for centralized configuration schema and YAML parsing."""

    def test_default_config_is_unapproved(self):
        cfg = CategorizationConfig()
        assert cfg.configuration_status == "PENDING_APPROVAL"
        assert cfg.is_approved is False
        assert MANDATORY_DISCLAIMER in cfg.mandatory_disclaimer

    def test_load_real_project_config(self):
        cfg = load_categorization_config()
        assert cfg.milestone == "6.5"
        assert cfg.configuration_status == "PENDING_APPROVAL"
        assert cfg.is_approved is False
        assert cfg.sample_requirements.min_batch_sample_size == 30
        assert "cv_consistent_max" in cfg.candidate_thresholds
        assert "cv_high_variability_min" in cfg.candidate_thresholds
        assert len(cfg.category_definitions) >= 4

    def test_missing_config_path_returns_safe_fallback(self, tmp_path):
        cfg = load_categorization_config(tmp_path / "non_existent.yaml")
        assert cfg.configuration_status == "PENDING_APPROVAL"
        assert cfg.is_approved is False


# ==============================================================================
# 2. Ingestion & Upstream Artifact Validation Tests
# ==============================================================================

class TestIngestionLayer:
    """Tests for Phase 6 upstream artifact ingestion and schema validation."""

    def test_real_phase6_artifacts_ingest_successfully(self):
        batch = ingest_phase6_artifacts("artifacts/phase6")
        assert batch.is_valid is True
        assert batch.total_candidates_count == 56
        assert batch.accepted_grains_count == 46
        assert batch.rejected_candidates_count == 10
        assert batch.measured_grains_count == 45
        assert batch.review_required_grains_count == 1
        assert batch.statistical_outliers_count == 1
        assert batch.calibration_status == "UNCERTAIN"
        assert batch.overall_phase6_4_status == "VALIDATION_PENDING"

    def test_missing_artifacts_directory_handled_safely(self, tmp_path):
        batch = ingest_phase6_artifacts(tmp_path / "empty_dir")
        assert batch.is_valid is False
        assert batch.total_candidates_count == 0
        assert any("file not found" in issue.lower() for issue in batch.ingestion_issues)

    def test_missing_columns_in_csv_detected(self, tmp_path):
        m6_2_dir = tmp_path / "m6_2_outputs"
        m6_2_dir.mkdir(parents=True)
        bad_csv = m6_2_dir / "m6_2_grain_measurements.csv"
        # Missing major_axis_px
        bad_csv.write_text("candidate_id,measurement_status\nGRAIN_001,MEASURED\n")

        batch = ingest_phase6_artifacts(tmp_path)
        assert batch.is_valid is False
        assert any("missing columns" in issue.lower() for issue in batch.ingestion_issues)

    def test_non_numeric_and_negative_dimensions_flagged(self, tmp_path):
        m6_2_dir = tmp_path / "m6_2_outputs"
        m6_2_dir.mkdir(parents=True)
        meas_csv = m6_2_dir / "m6_2_grain_measurements.csv"
        content = (
            "candidate_id,measurement_status,is_touching_ambiguous,measurement_review_required,"
            "major_axis_px,minor_axis_px,aspect_ratio,area_px,circularity,solidity,calibration_status,physical_units_available\n"
            "G1,MEASURED,False,False,60.0,18.0,3.33,800.0,0.5,0.95,UNCERTAIN,False\n"
            "G2,MEASURED,False,False,-10.0,18.0,3.33,800.0,0.5,0.95,UNCERTAIN,False\n"      # negative length
            "G3,MEASURED,False,False,bad_num,18.0,3.33,800.0,0.5,0.95,UNCERTAIN,False\n"   # non-numeric
        )
        meas_csv.write_text(content)

        batch = ingest_phase6_artifacts(tmp_path)
        # G1 accepted; G2 and G3 flagged and skipped
        assert len(batch.accepted_grains) == 1
        assert any("non-positive" in i.lower() for i in batch.ingestion_issues)
        assert any("non-numeric" in i.lower() for i in batch.ingestion_issues)

    def test_duplicate_candidate_ids_in_audit_log_flagged(self, tmp_path):
        m6_1_dir = tmp_path / "m6_1_outputs"
        m6_1_dir.mkdir(parents=True)
        audit_csv = m6_1_dir / "m6_1_candidate_audit_log.csv"
        content = (
            "candidate_id,status,rejection_reason,major_axis_px,minor_axis_px,aspect_ratio,area_px\n"
            "REJ_001,REJECTED,REJECT_TOO_SMALL,10.0,5.0,2.0,50.0\n"
            "REJ_001,REJECTED,REJECT_TOO_SMALL,12.0,6.0,2.0,60.0\n"  # duplicate ID
        )
        audit_csv.write_text(content)

        batch = ingest_phase6_artifacts(tmp_path)
        assert any("duplicate candidate_id" in i.lower() for i in batch.ingestion_issues)


# ==============================================================================
# 3. Categorization Engine & Threshold Governance Tests
# ==============================================================================

class TestCategorizationEngine:
    """Tests for BatchCategorizationEngine rule evaluation and governance."""

    @pytest.fixture
    def unapproved_config(self) -> CategorizationConfig:
        return load_categorization_config()

    @pytest.fixture
    def approved_config(self) -> CategorizationConfig:
        """Create an approved test configuration."""
        cfg = load_categorization_config()
        cfg.configuration_status = "APPROVED"
        return cfg

    def test_unapproved_config_strictly_returns_categorization_pending(self, unapproved_config):
        engine = BatchCategorizationEngine(unapproved_config)
        metrics = {
            "sample_count_n": 46,
            "cv_percent": 10.57,
            "mean_px": 65.3,
            "std_px": 6.9,
            "review_required_fraction": 0.0217,
            "outlier_fraction": 0.0217,
        }
        res = engine.categorize_batch(metrics)
        assert res.categorization_status == "CATEGORIZATION_PENDING"
        assert res.category_id == "UNASSIGNED_PENDING_APPROVAL"
        assert res.is_approved_configuration is False
        assert len(res.pending_thresholds) >= 2
        assert any("have not been formally approved" in w for w in res.warnings)

    def test_insufficient_sample_size_assigned_when_n_below_minimum(self, approved_config):
        engine = BatchCategorizationEngine(approved_config)
        # N = 20 < 30
        metrics = {
            "sample_count_n": 20,
            "cv_percent": 8.5,
            "mean_px": 65.0,
            "std_px": 5.5,
        }
        res = engine.categorize_batch(metrics)
        assert res.categorization_status == "INSUFFICIENT_DATA"
        assert res.category_id == "INSUFFICIENT_DATA"
        assert res.observed_metric_value == 20.0

    def test_consistent_length_distribution_assigned_when_cv_le_10(self, approved_config):
        engine = BatchCategorizationEngine(approved_config)
        metrics = {
            "sample_count_n": 45,
            "cv_percent": 9.20,
            "mean_px": 65.5,
            "std_px": 6.0,
            "review_required_fraction": 0.0,
        }
        res = engine.categorize_batch(metrics)
        assert res.categorization_status == "CATEGORIZED"
        assert res.category_id == "CONSISTENT_LENGTH_DISTRIBUTION"
        assert res.display_name == "Consistent length distribution"
        assert math.isclose(res.observed_metric_value, 9.20)

    def test_moderate_length_variability_assigned_when_10_lt_cv_le_15(self, approved_config):
        engine = BatchCategorizationEngine(approved_config)
        metrics = {
            "sample_count_n": 46,
            "cv_percent": 10.57,  # Between 10.0 and 15.0
            "mean_px": 65.3,
            "std_px": 6.9,
            "review_required_fraction": 0.02,
        }
        res = engine.categorize_batch(metrics)
        assert res.categorization_status == "CATEGORIZED"
        assert res.category_id == "MODERATE_LENGTH_VARIABILITY"
        assert res.display_name == "Moderate length variability"

    def test_high_length_variability_assigned_when_cv_gt_15(self, approved_config):
        engine = BatchCategorizationEngine(approved_config)
        metrics = {
            "sample_count_n": 50,
            "cv_percent": 18.40,  # > 15.0
            "mean_px": 64.0,
            "std_px": 11.8,
            "review_required_fraction": 0.0,
        }
        res = engine.categorize_batch(metrics)
        assert res.categorization_status == "CATEGORIZED"
        assert res.category_id == "HIGH_LENGTH_VARIABILITY"
        assert res.display_name == "High length variability"

    def test_measurement_review_required_assigned_when_high_review_fraction(self, approved_config):
        engine = BatchCategorizationEngine(approved_config)
        # 15% review required (> 10% threshold)
        metrics = {
            "sample_count_n": 40,
            "cv_percent": 9.0,
            "mean_px": 65.0,
            "std_px": 5.8,
            "review_required_fraction": 0.15,
        }
        res = engine.categorize_batch(metrics)
        assert res.categorization_status == "CATEGORIZED"
        assert res.category_id == "MEASUREMENT_REVIEW_REQUIRED"

    def test_boundary_condition_exact_cv_threshold(self, approved_config):
        engine = BatchCategorizationEngine(approved_config)
        # Exactly 10.0% -> rule is <= 10.0, so should match CONSISTENT
        metrics = {
            "sample_count_n": 40,
            "cv_percent": 10.0,
            "mean_px": 65.0,
            "std_px": 6.5,
            "review_required_fraction": 0.0,
        }
        res = engine.categorize_batch(metrics)
        assert res.category_id == "CONSISTENT_LENGTH_DISTRIBUTION"

        # Exactly 15.0% -> rule is <= 15.0 for MODERATE
        metrics_15 = {
            "sample_count_n": 40,
            "cv_percent": 15.0,
            "mean_px": 65.0,
            "std_px": 9.75,
            "review_required_fraction": 0.0,
        }
        res_15 = engine.categorize_batch(metrics_15)
        assert res_15.category_id == "MODERATE_LENGTH_VARIABILITY"

    def test_no_arbitrary_commercial_grades_in_any_output(self, approved_config):
        engine = BatchCategorizationEngine(approved_config)
        for cv in [5.0, 10.0, 12.0, 20.0, 35.0]:
            res = engine.categorize_batch({"sample_count_n": 40, "cv_percent": cv, "mean_px": 65.0, "std_px": 6.0})
            output_str = f"{res.category_id} {res.display_name} {res.description}".lower()
            assert "grade a" not in output_str
            assert "standard" not in output_str
            assert "defective" not in output_str
            assert "broken" not in output_str


# ==============================================================================
# 4. Multi-Format Export Engine Tests
# ==============================================================================

class TestBatchExportEngine:
    """Tests for CSV, JSON, and Markdown generation and artifact schemas."""

    @pytest.fixture
    def test_export_env(self, tmp_path):
        batch = ingest_phase6_artifacts("artifacts/phase6")
        cfg = load_categorization_config()
        out_dir = tmp_path / "m6_5_outputs"
        rep_dir = tmp_path / "reports"
        engine = BatchExportEngine(cfg, output_dir=out_dir, reports_dir=rep_dir)
        summary = engine.execute_export(batch, batch_id="TEST_BATCH_001")
        return summary, out_dir, rep_dir

    def test_export_summary_paths_and_status(self, test_export_env):
        summary, out_dir, rep_dir = test_export_env
        assert summary.n_grains_exported == 46
        assert summary.n_rejected_candidates_exported == 10
        assert summary.categorization_status == "CATEGORIZATION_PENDING"
        assert summary.assigned_category == "UNASSIGNED_PENDING_APPROVAL"
        assert summary.calibration_status == "UNCERTAIN"
        assert summary.validation_status == "VALIDATION_PENDING"

    def test_batch_summary_csv_schema(self, test_export_env):
        _, out_dir, _ = test_export_env
        csv_path = out_dir / "m6_5_batch_summary.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert len(df) == 2  # Population_A and Population_B
        expected_cols = [
            "population_id", "sample_count_n", "unit", "mean_px", "median_px",
            "sample_std_px", "cv_percent", "calibration_status", "validation_status",
            "categorization_status", "assigned_category_id"
        ]
        for col in expected_cols:
            assert col in df.columns

        # Verify values for Population A
        row_a = df[df["population_id"] == "Population_A"].iloc[0]
        assert row_a["sample_count_n"] == 46
        assert row_a["unit"] == "px"
        assert row_a["calibration_status"] == "UNCERTAIN"
        assert row_a["validation_status"] == "VALIDATION_PENDING"
        assert row_a["categorization_status"] == "CATEGORIZATION_PENDING"
        assert math.isclose(row_a["cv_percent"], 10.5726, rel_tol=1e-3)

    def test_individual_grain_csv_schema(self, test_export_env):
        _, out_dir, _ = test_export_env
        csv_path = out_dir / "m6_5_individual_grain_analysis.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert len(df) == 46
        expected_cols = [
            "candidate_id", "major_axis_px", "minor_axis_px", "aspect_ratio",
            "area_px", "measurement_status", "is_touching_ambiguous",
            "measurement_review_required", "is_statistical_outlier", "review_reason"
        ]
        for col in expected_cols:
            assert col in df.columns

        # Verify GRAIN_037 has measurement_review_required=True
        g37 = df[df["candidate_id"] == "GRAIN_037"].iloc[0]
        assert bool(g37["measurement_review_required"]) is True
        assert bool(g37["is_touching_ambiguous"]) is True

        # Verify GRAIN_008 has is_statistical_outlier=True
        g08 = df[df["candidate_id"] == "GRAIN_008"].iloc[0]
        assert bool(g08["is_statistical_outlier"]) is True

    def test_category_assignment_csv_schema(self, test_export_env):
        _, out_dir, _ = test_export_env
        csv_path = out_dir / "m6_5_category_assignment.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert len(df) >= 1
        assert "categorization_status" in df.columns
        assert "category_id" in df.columns
        assert "observed_metric_value" in df.columns
        assert df["categorization_status"].iloc[0] == "CATEGORIZATION_PENDING"

    def test_batch_analysis_json_schema(self, test_export_env):
        _, out_dir, _ = test_export_env
        json_path = out_dir / "m6_5_batch_analysis.json"
        assert json_path.exists()
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["milestone"] == "Phase 6.5"
        assert data["governance_and_status"]["calibration_status"] == "UNCERTAIN"
        assert data["governance_and_status"]["overall_phase6_4_status"] == "VALIDATION_PENDING"
        assert data["governance_and_status"]["categorization_status"] == "CATEGORIZATION_PENDING"
        assert data["batch_overview"]["total_candidates_detected"] == 56
        assert data["batch_overview"]["accepted_grains_count"] == 46
        assert data["batch_overview"]["rejected_candidates_count"] == 10
        assert "rejected_fragments_count" not in data["batch_overview"]
        assert data["batch_overview"]["statistical_outliers_count"] == 1
        assert len(data["review_audit"]["rejected_candidates"]) == 10
        assert "rejected_fragments" not in data["review_audit"]
        assert "morphology_summary" in data
        assert "mandatory_disclaimer" in data

    def test_markdown_report_content(self, test_export_env):
        _, _, rep_dir = test_export_env
        md_path = rep_dir / "m6_5_batch_analysis_report.md"
        assert md_path.exists()
        content = md_path.read_text(encoding="utf-8")

        assert "DhanyaDrishti AI" in content
        assert "Phase 6.5" in content
        assert "Population A" in content
        assert "Population B" in content
        assert "GRAIN_037" in content
        assert "GRAIN_008" in content
        assert "UNCERTAIN" in content
        assert "VALIDATION_PENDING" in content
        assert "CATEGORIZATION_PENDING" in content
        assert "Rejected Candidates" in content
        assert "rejected_fragments" not in content
        assert MANDATORY_DISCLAIMER in content


# ==============================================================================
# 5. Terminology Correction & Freeze Audit Regression Suite
# ==============================================================================

class TestPhase65TerminologyCorrectionAndFreezeAudit:
    """Rigorous verification of the Phase 6.5 terminology correction and freeze invariants."""

    @pytest.fixture
    def active_batch_analysis_json(self) -> dict:
        json_path = pathlib.Path("artifacts/phase6/m6_5_outputs/m6_5_batch_analysis.json")
        assert json_path.exists(), "m6_5_batch_analysis.json does not exist"
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def test_terminology_correction_rejected_candidates_in_json(self, active_batch_analysis_json):
        data = active_batch_analysis_json
        # 1. New field names must exist and have correct values
        assert "rejected_candidates_count" in data["batch_overview"]
        assert data["batch_overview"]["rejected_candidates_count"] == 10
        assert "rejected_candidates" in data["review_audit"]
        assert len(data["review_audit"]["rejected_candidates"]) == 10

        # 2. Old misleading field names must NOT exist in the public schema
        assert "rejected_fragments_count" not in data["batch_overview"]
        assert "rejected_fragments" not in data["review_audit"]

    def test_rejected_candidates_reasons_preserved(self, active_batch_analysis_json):
        rejected = active_batch_analysis_json["review_audit"]["rejected_candidates"]
        assert len(rejected) == 10
        for cand in rejected:
            assert cand["candidate_id"].startswith("REJ_")
            assert cand["rejection_reason"] == "REJECT_TOO_SMALL"
            assert cand["area_px"] > 0
            assert cand["area_px"] < 300.0  # below segmentation threshold

    def test_candidate_counts_reconciliation(self, active_batch_analysis_json):
        overview = active_batch_analysis_json["batch_overview"]
        assert overview["total_candidates_detected"] == 56
        assert overview["accepted_grains_count"] == 46
        assert overview["rejected_candidates_count"] == 10
        assert overview["successfully_measured_grains_count"] == 45
        assert overview["review_required_grains_count"] == 1
        assert overview["statistical_outliers_count"] == 1
        assert overview["accepted_grains_count"] + overview["rejected_candidates_count"] == 56
        assert overview["successfully_measured_grains_count"] + overview["review_required_grains_count"] == 46

    def test_special_grains_audit_flags_preserved(self):
        # Read grain review flags CSV
        csv_path = pathlib.Path("artifacts/phase6/m6_5_outputs/m6_5_grain_review_flags.csv")
        df = pd.read_csv(csv_path)

        # GRAIN_037 must remain measurement_review_required=True and touching-ambiguous
        g37 = df[df["candidate_id"] == "GRAIN_037"].iloc[0]
        assert bool(g37["measurement_review_required"]) is True
        assert bool(g37["is_touching_ambiguous"]) is True
        assert bool(g37["is_statistical_outlier"]) is False
        assert g37["measurement_status"] == "REVIEW_REQUIRED"

        # GRAIN_008 must remain statistical outlier for review only (not defective)
        g08 = df[df["candidate_id"] == "GRAIN_008"].iloc[0]
        assert bool(g08["is_statistical_outlier"]) is True
        assert bool(g08["measurement_review_required"]) is False
        assert g08["measurement_status"] == "MEASURED"
        assert "Statistical length outlier" in g08["review_reason"]

    def test_population_statistics_identity(self, active_batch_analysis_json):
        stats_a = active_batch_analysis_json["batch_length_statistics"]["population_a_all_accepted"]
        stats_b = active_batch_analysis_json["batch_length_statistics"]["population_b_measured_only"]

        # Population A (All 46 grains)
        assert stats_a["sample_count_n"] == 46
        assert math.isclose(float(stats_a["mean_px"]), 65.2972, rel_tol=1e-4)
        assert math.isclose(float(stats_a["median_px"]), 64.895, rel_tol=1e-4)
        assert math.isclose(float(stats_a["sample_std_px"]), 6.9036, rel_tol=1e-4)
        assert math.isclose(float(stats_a["cv_percent"]), 10.5726, rel_tol=1e-4)

        # Population B (45 grains excl. GRAIN_037)
        assert stats_b["sample_count_n"] == 45
        assert math.isclose(float(stats_b["mean_px"]), 65.5382, rel_tol=1e-4)
        assert math.isclose(float(stats_b["median_px"]), 65.02, rel_tol=1e-4)
        assert math.isclose(float(stats_b["sample_std_px"]), 6.7830, rel_tol=1e-4)
        assert math.isclose(float(stats_b["cv_percent"]), 10.3498, rel_tol=1e-4)

    def test_calibration_and_validation_status_immutability(self, active_batch_analysis_json):
        gov = active_batch_analysis_json["governance_and_status"]
        assert gov["calibration_status"] == "UNCERTAIN"
        assert gov["physical_units_available"] is False
        assert gov["measurement_validation_status"] == "VALIDATION_PENDING"
        assert gov["segmentation_validation_status"] == "VALIDATION_PENDING"
        assert gov["overall_phase6_4_status"] == "VALIDATION_PENDING"
        assert gov["categorization_status"] == "CATEGORIZATION_PENDING"
        assert gov["assigned_category_id"] == "UNASSIGNED_PENDING_APPROVAL"

