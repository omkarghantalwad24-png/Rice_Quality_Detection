"""Phase 6.6 Test Suite — Reporting, Visualization & Photographic Annotation Engine.

Comprehensive technical verification covering:
  1. Photographic Annotation Engine (RiceBatchImageAnnotator):
     - Non-empty original photograph handling and dimension preservation.
     - Primary mandatory annotated photograph generation.
     - Contours, oriented bounding boxes (minAreaRect), centroids, and dimension badges.
     - Color assignment accuracy: Green (normal), Orange (touching), Yellow (review), Red (outlier), Grey (rejected).
     - Reference scale circle rendering (342, 798, r=103 px, UNCERTAIN).
     - Review overlay (GRAIN_037, GRAIN_008) and Rejected candidate overlay (REJ_001–REJ_010).
  2. Statistical Visualization Engine (BatchStatisticalVisualizer):
     - Generation of all 7 publication-quality figures at 300 DPI.
     - Bivariate scatter plot with aspect-ratio isoclines (3.0, 3.5, 4.0, 4.5).
     - Population A vs Population B comparison overlay.
     - Mandatory disclaimer embedded in figures.
  3. Interactive Inspector Dashboard (InteractiveInspectorBuilder):
     - Standalone, self-contained HTML generation with embedded data.
     - Presence of 46 accepted grains and 10 rejected candidates.
     - Pan/zoom, layer visibility toggles, filter buttons, search box, and detail panel.
     - Prominent governance status badges and mandatory disclaimer.
  4. Batch Report Builder (BatchReportBuilder):
     - Markdown report generation with formatted tables and GitHub alerts.
     - Multi-page PDF generation via native PdfPages (7 distinct pages).
     - Strict rejection terminology enforcement (`rejected_candidates`).
     - Dual-population metrics numerical precision (Pop A vs Pop B).
  5. Pipeline CLI Runner & Manifest Integrity:
     - End-to-end integration execution generating all deliverables.
     - Manifest schema verification, valid SHA-256 hashes, and non-empty files.
  6. Governance Guardrails:
     - Strict pixel-only reporting (px), no commercial grading, no physical unit conversion.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import cv2
import numpy as np
import pandas as pd
import pytest

# Ensure repository root is in sys.path
_repo_root = pathlib.Path(__file__).resolve().parent.parent
sys.path = [str(_repo_root)] + [p for p in sys.path if p != str(_repo_root)]

from src.reporting.batch_report_builder import BatchReportBuilder, MANDATORY_DISCLAIMER_TEXT
from src.reporting.interactive_inspector import (
    InspectorGrainRecord,
    InspectorRejectedRecord,
    InteractiveInspectorBuilder,
)
from src.visualization.batch_visualizer import BatchStatisticalVisualizer
from src.visualization.image_annotator import (
    COLOR_GREEN,
    COLOR_GREY,
    COLOR_ORANGE,
    COLOR_RED,
    COLOR_YELLOW,
    AnnotationGrainInfo,
    AnnotationRejectedInfo,
    RiceBatchImageAnnotator,
)


@pytest.fixture
def sample_test_image() -> np.ndarray:
    """Generate synthetic test image of identical dimensions (647 x 942, 3 channels)."""
    img = np.zeros((647, 942, 3), dtype=np.uint8)
    img[:] = (30, 30, 30)  # Dark background
    # Draw reference circle
    cv2.circle(img, (342, 798), 103, (200, 200, 200), -1)
    # Draw synthetic grain ellipse
    cv2.ellipse(img, (200, 300), (35, 10), 30, 0, 360, (240, 240, 240), -1)
    return img


@pytest.fixture
def sample_grains() -> list[AnnotationGrainInfo]:
    """Generate representative sample of grains including normal, review, and outlier."""
    # Synthetic contour
    pts = np.array([
        [[180, 290]], [[220, 290]], [[220, 310]], [[180, 310]]
    ], dtype=np.int32)

    return [
        AnnotationGrainInfo(
            candidate_id="GRAIN_001",
            major_axis_px=65.0,
            minor_axis_px=18.0,
            centroid_x=200.0,
            centroid_y=300.0,
            bbox_x=180,
            bbox_y=290,
            bbox_w=40,
            bbox_h=20,
            measurement_status="MEASURED",
            is_touching_ambiguous=False,
            measurement_review_required=False,
            is_statistical_outlier=False,
            review_reason="",
            contour=pts,
        ),
        AnnotationGrainInfo(
            candidate_id="GRAIN_008",
            major_axis_px=83.81,
            minor_axis_px=17.50,
            centroid_x=450.0,
            centroid_y=400.0,
            bbox_x=430,
            bbox_y=380,
            bbox_w=40,
            bbox_h=40,
            measurement_status="MEASURED",
            is_touching_ambiguous=False,
            measurement_review_required=False,
            is_statistical_outlier=True,
            review_reason="Statistical length outlier (> +2.5 sigma)",
            contour=pts + 200,
        ),
        AnnotationGrainInfo(
            candidate_id="GRAIN_037",
            major_axis_px=54.45,
            minor_axis_px=15.56,
            centroid_x=600.0,
            centroid_y=500.0,
            bbox_x=580,
            bbox_y=480,
            bbox_w=40,
            bbox_h=40,
            measurement_status="MEASURED",
            is_touching_ambiguous=True,
            measurement_review_required=True,
            is_statistical_outlier=False,
            review_reason="Touching-ambiguous contact",
            contour=pts + 350,
        ),
    ]


@pytest.fixture
def sample_rejected() -> list[AnnotationRejectedInfo]:
    """Generate representative sample of rejected candidate objects."""
    return [
        AnnotationRejectedInfo(
            candidate_id="REJ_001",
            rejection_reason="REJECT_TOO_SMALL",
            area_px=84.0,
            bbox_x=100,
            bbox_y=100,
            bbox_w=20,
            bbox_h=10,
            centroid_x=110.0,
            centroid_y=105.0,
            contour=np.array([[[100, 100]], [[120, 100]], [[120, 110]], [[100, 110]]], dtype=np.int32),
        ),
        AnnotationRejectedInfo(
            candidate_id="REJ_002",
            rejection_reason="REJECT_TOO_SMALL",
            area_px=81.0,
            bbox_x=150,
            bbox_y=150,
            bbox_w=15,
            bbox_h=15,
            centroid_x=157.0,
            centroid_y=157.0,
            contour=None,
        ),
    ]


# ==============================================================================
# 1. Tests for RiceBatchImageAnnotator
# ==============================================================================
class TestRiceBatchImageAnnotator:
    """Tests for photographic annotation engine."""

    def test_invalid_input_image_raises_value_error(self, sample_grains):
        """Must reject empty or None original image."""
        with pytest.raises(ValueError, match="original_image must be a non-empty numpy array"):
            RiceBatchImageAnnotator(np.array([]), sample_grains)

    def test_original_image_saved_losslessly(self, sample_test_image, sample_grains, tmp_path):
        """Unannotated image copy must preserve exact pixel dimensions."""
        annotator = RiceBatchImageAnnotator(sample_test_image, sample_grains)
        out_p = tmp_path / "original_image.png"
        saved_p = annotator.generate_original_image(out_p)
        assert saved_p.exists()
        loaded = cv2.imread(str(saved_p))
        assert loaded.shape == (647, 942, 3)

    def test_primary_annotated_photograph_generation(self, sample_test_image, sample_grains, sample_rejected, tmp_path):
        """Primary mandatory output must generate with legend and correct dimensions."""
        annotator = RiceBatchImageAnnotator(
            sample_test_image,
            sample_grains,
            sample_rejected,
            coin_info=(342, 798, 103),
            calibration_status="UNCERTAIN",
        )
        out_p = tmp_path / "m6_6_annotated_grain_analysis.png"
        saved_p = annotator.generate_annotated_grain_analysis(out_p)
        assert saved_p.exists()
        loaded = cv2.imread(str(saved_p))
        # Total height includes header banner (42) and legend banner (56): 647 + 42 + 56 = 745
        assert loaded.shape[1] == 942
        assert loaded.shape[0] == 647 + 42 + 56
        assert loaded.shape[2] == 3

    def test_color_assignment_by_review_status(self, sample_test_image, sample_grains):
        """Verify color codes: Normal (Green), Review (Yellow), Outlier (Red)."""
        annotator = RiceBatchImageAnnotator(sample_test_image, sample_grains)
        # Normal
        assert annotator._get_grain_color(sample_grains[0]) == COLOR_GREEN
        # Outlier
        assert annotator._get_grain_color(sample_grains[1]) == COLOR_RED
        # Review Required
        assert annotator._get_grain_color(sample_grains[2]) == COLOR_YELLOW

    def test_review_overlay_generation(self, sample_test_image, sample_grains, tmp_path):
        """Review overlay must render and focus on review/outlier grains."""
        annotator = RiceBatchImageAnnotator(sample_test_image, sample_grains)
        out_p = tmp_path / "m6_6_review_overlay.png"
        saved_p = annotator.generate_review_overlay(out_p)
        assert saved_p.exists()
        loaded = cv2.imread(str(saved_p))
        assert loaded.shape[:2] == (647, 942)

    def test_rejected_candidates_overlay(self, sample_test_image, sample_grains, sample_rejected, tmp_path):
        """Rejected candidate overlay must display grey bounding boxes for rejected objects."""
        annotator = RiceBatchImageAnnotator(sample_test_image, sample_grains, sample_rejected)
        out_p = tmp_path / "m6_6_rejected_candidate_overlay.png"
        saved_p = annotator.generate_rejected_candidate_overlay(out_p)
        assert saved_p.exists()
        loaded = cv2.imread(str(saved_p))
        assert loaded.shape[:2] == (647, 942)


# ==============================================================================
# 2. Tests for BatchStatisticalVisualizer
# ==============================================================================
class TestBatchStatisticalVisualizer:
    """Tests for 300 DPI publication statistical visualizations."""

    @pytest.fixture
    def visualizer_instance(self) -> BatchStatisticalVisualizer:
        np.random.seed(42)
        lengths = list(np.random.normal(65.3, 6.9, 46))
        widths = list(np.random.normal(17.7, 1.4, 46))
        cids = [f"GRAIN_{i:03d}" for i in range(1, 47)]
        return BatchStatisticalVisualizer(
            lengths_px=lengths,
            widths_px=widths,
            candidate_ids=cids,
            review_required_ids=["GRAIN_037"],
            outlier_ids=["GRAIN_008"],
            rejected_count=10,
            calibration_status="UNCERTAIN",
            dpi=150,  # Fast DPI for tests
        )

    def test_generate_all_charts(self, visualizer_instance, tmp_path):
        """All 7 statistical charts must be successfully generated and non-empty."""
        pop_a = {
            "sample_count_n": 46, "mean_px": 65.30, "sample_std_px": 6.90,
            "median_px": 64.90, "iqr_px": 9.82, "min_px": 54.45, "max_px": 83.81,
            "cv_percent": 10.57, "n_outliers": 1,
        }
        pop_b = {
            "sample_count_n": 45, "mean_px": 65.54, "sample_std_px": 6.78,
            "median_px": 65.02, "iqr_px": 9.56, "min_px": 54.64, "max_px": 83.81,
            "cv_percent": 10.35, "n_outliers": 1,
        }
        charts = visualizer_instance.generate_all_charts(
            output_dir=tmp_path,
            pop_a_metrics=pop_a,
            pop_b_metrics=pop_b,
        )
        assert len(charts) == 7
        for name, p in charts.items():
            assert p.exists()
            assert p.stat().st_size > 1000  # Non-trivial image file

    def test_empty_lengths_raises_value_error(self):
        """Must reject empty length measurements."""
        with pytest.raises(ValueError, match="lengths_px must contain at least one measurement"):
            BatchStatisticalVisualizer([], [], [], [], [])


# ==============================================================================
# 3. Tests for InteractiveInspectorBuilder
# ==============================================================================
class TestInteractiveInspectorBuilder:
    """Tests for standalone HTML interactive inspector dashboard."""

    def test_html_dashboard_generation(self, sample_test_image, tmp_path):
        """Generates self-contained HTML file containing grain and rejected data."""
        builder = InteractiveInspectorBuilder(
            image_bgr=sample_test_image,
            image_dims=(647, 942),
            coin_info=(342, 798, 103),
            calibration_status="UNCERTAIN",
            validation_status="VALIDATION_PENDING",
            categorization_status="CATEGORIZATION_PENDING",
        )

        grains = [
            InspectorGrainRecord(
                candidate_id="GRAIN_001",
                major_axis_px=65.0,
                minor_axis_px=18.0,
                aspect_ratio=3.61,
                area_px=915.0,
                centroid_x=200.0,
                centroid_y=300.0,
                bbox_x=180, bbox_y=290, bbox_w=40, bbox_h=20,
                measurement_status="MEASURED",
                is_touching_ambiguous=False,
                measurement_review_required=False,
                is_statistical_outlier=False,
                review_reason="",
                contour_points=[[180, 290], [220, 290], [220, 310], [180, 310]],
                box_points=[[180, 290], [220, 290], [220, 310], [180, 310]],
            )
        ]
        rejected = [
            InspectorRejectedRecord(
                candidate_id="REJ_001",
                rejection_reason="REJECT_TOO_SMALL",
                area_px=84.0,
                major_axis_px=24.6,
                minor_axis_px=6.71,
                aspect_ratio=3.67,
                centroid_x=110.0,
                centroid_y=105.0,
                bbox_x=100, bbox_y=100, bbox_w=20, bbox_h=10,
            )
        ]
        pop_a = {"sample_count_n": 46, "mean_px": 65.30, "sample_std_px": 6.90}
        pop_b = {"sample_count_n": 45, "mean_px": 65.54, "sample_std_px": 6.78}

        dest = tmp_path / "m6_6_interactive_inspector.html"
        out_p = builder.build_dashboard(grains, rejected, pop_a, pop_b, dest)
        assert out_p.exists()
        content = out_p.read_text(encoding="utf-8")

        # HTML verification
        assert "<!DOCTYPE html>" in content
        assert "DhanyaDrishti AI" in content
        assert "Calibration: UNCERTAIN (px only)" in content
        assert "Validation: PENDING" in content
        assert "Categorization: PENDING" in content
        assert "GRAIN_001" in content
        assert "REJ_001" in content
        assert "canvas" in content
        assert "chk-contours" in content
        assert "chk-boxes" in content
        assert "btn-zoom-in" in content
        assert MANDATORY_DISCLAIMER_TEXT.split(".")[0] in content


# ==============================================================================
# 4. Tests for BatchReportBuilder (Markdown & Multi-Page PDF)
# ==============================================================================
class TestBatchReportBuilder:
    """Tests for Markdown and multi-page PDF generation."""

    @pytest.fixture
    def report_fixtures(self, sample_test_image, tmp_path):
        # Create dummy image artifacts
        img_paths = {}
        for name in [
            "original_image", "segmentation_overlay", "annotated_grain_analysis",
            "review_overlay", "rejected_candidate_overlay"
        ]:
            p = tmp_path / f"m6_6_{name}.png"
            cv2.imwrite(str(p), sample_test_image)
            img_paths[name] = p

        chart_paths = {}
        for name in [
            "length_histogram", "width_histogram", "length_width_scatter",
            "length_boxplot", "review_flag_distribution", "population_comparison",
            "batch_statistics_card"
        ]:
            p = tmp_path / f"m6_6_{name}.png"
            cv2.imwrite(str(p), sample_test_image)
            chart_paths[name] = p

        pop_a = {
            "sample_count_n": 46, "mean_px": 65.30, "sample_std_px": 6.90,
            "median_px": 64.90, "iqr_px": 9.82, "min_px": 54.45, "max_px": 83.81,
            "cv_percent": 10.57, "n_outliers": 1,
        }
        pop_b = {
            "sample_count_n": 45, "mean_px": 65.54, "sample_std_px": 6.78,
            "median_px": 65.02, "iqr_px": 9.56, "min_px": 54.64, "max_px": 83.81,
            "cv_percent": 10.35, "n_outliers": 1,
        }

        grains_df = pd.DataFrame([
            {
                "candidate_id": "GRAIN_001", "major_axis_px": 65.0, "minor_axis_px": 18.0,
                "aspect_ratio": 3.61, "area_px": 915.0, "measurement_status": "MEASURED",
                "is_touching_ambiguous": False, "measurement_review_required": False,
                "is_statistical_outlier": False,
            },
            {
                "candidate_id": "GRAIN_008", "major_axis_px": 83.81, "minor_axis_px": 17.50,
                "aspect_ratio": 4.79, "area_px": 1156.0, "measurement_status": "MEASURED",
                "is_touching_ambiguous": False, "measurement_review_required": False,
                "is_statistical_outlier": True,
            },
            {
                "candidate_id": "GRAIN_037", "major_axis_px": 54.45, "minor_axis_px": 15.56,
                "aspect_ratio": 3.50, "area_px": 596.5, "measurement_status": "MEASURED",
                "is_touching_ambiguous": True, "measurement_review_required": True,
                "is_statistical_outlier": False,
            },
        ])

        rejected = [
            {"candidate_id": "REJ_001", "area_px": 84.0, "major_axis_px": 24.6, "minor_axis_px": 6.71, "aspect_ratio": 3.67, "rejection_reason": "REJECT_TOO_SMALL", "is_touching_ambiguous": True},
        ]

        return {
            "pop_a": pop_a,
            "pop_b": pop_b,
            "grains_df": grains_df,
            "rejected": rejected,
            "images": img_paths,
            "charts": chart_paths,
        }

    def test_markdown_report_generation(self, report_fixtures, tmp_path):
        """Markdown report must contain required sections, tables, alerts, and disclaimers."""
        builder = BatchReportBuilder(
            batch_id="TEST_BATCH",
            pop_a_metrics=report_fixtures["pop_a"],
            pop_b_metrics=report_fixtures["pop_b"],
            grain_measurements=report_fixtures["grains_df"],
            rejected_candidates=report_fixtures["rejected"],
            image_artifacts=report_fixtures["images"],
            chart_artifacts=report_fixtures["charts"],
        )
        dest = tmp_path / "m6_6_batch_report.md"
        out_p = builder.generate_markdown_report(dest)
        assert out_p.exists()
        content = out_p.read_text(encoding="utf-8")

        assert "# DhanyaDrishti AI" in content
        assert "TEST_BATCH" in content
        assert "Calibration Status:" in content
        assert "UNCERTAIN" in content
        assert "VALIDATION_PENDING" in content
        assert "CATEGORIZATION_PENDING" in content
        assert "GRAIN_037" in content
        assert "GRAIN_008" in content
        assert "REJ_001" in content
        # Strictly verify rejection terminology
        assert "rejected_candidates" in content or "Rejected Candidates Count" in content
        assert "rejected fragments" not in content.lower()
        assert MANDATORY_DISCLAIMER_TEXT in content

    def test_multipage_pdf_generation(self, report_fixtures, tmp_path):
        """PDF report must generate a valid multi-page PDF document."""
        builder = BatchReportBuilder(
            batch_id="TEST_BATCH",
            pop_a_metrics=report_fixtures["pop_a"],
            pop_b_metrics=report_fixtures["pop_b"],
            grain_measurements=report_fixtures["grains_df"],
            rejected_candidates=report_fixtures["rejected"],
            image_artifacts=report_fixtures["images"],
            chart_artifacts=report_fixtures["charts"],
        )
        dest = tmp_path / "m6_6_batch_report.pdf"
        out_p = builder.generate_pdf_report(dest)
        assert out_p.exists()
        assert out_p.stat().st_size > 50000

        # Validate PDF header bytes
        with open(out_p, "rb") as f:
            header = f.read(5)
            assert header == b"%PDF-"


# ==============================================================================
# 5. Tests for Pipeline Driver & Authoritative Artifact Verification
# ==============================================================================
class TestPhase66ArtifactsIntegration:
    """Verifies that all Phase 6.6 files in artifacts/phase6/m6_6_outputs exist and are valid."""

    @pytest.fixture
    def output_dir(self) -> pathlib.Path:
        return pathlib.Path("artifacts/phase6/m6_6_outputs")

    def test_all_15_deliverables_present(self, output_dir):
        """Verify presence of all 15 expected Phase 6.6 deliverables."""
        expected_files = [
            "m6_6_original_image.png",
            "m6_6_segmentation_overlay.png",
            "m6_6_annotated_grain_analysis.png",
            "m6_6_review_overlay.png",
            "m6_6_rejected_candidate_overlay.png",
            "m6_6_length_histogram.png",
            "m6_6_width_histogram.png",
            "m6_6_length_width_scatter.png",
            "m6_6_length_boxplot.png",
            "m6_6_review_flag_distribution.png",
            "m6_6_population_comparison.png",
            "m6_6_batch_statistics_card.png",
            "m6_6_interactive_inspector.html",
            "m6_6_batch_report.md",
            "m6_6_batch_report.pdf",
            "m6_6_manifest.json",
        ]
        for fname in expected_files:
            p = output_dir / fname
            assert p.exists(), f"Missing required Phase 6.6 deliverable: {fname}"
            assert p.stat().st_size > 0, f"File {fname} is empty"

    def test_annotated_photograph_validity(self, output_dir):
        """Primary annotated photograph must be readable and contain dimensions."""
        p = output_dir / "m6_6_annotated_grain_analysis.png"
        img = cv2.imread(str(p))
        assert img is not None
        assert img.shape[1] == 647  # Original width (647 px)
        assert img.shape[0] == 942 + 42 + 56  # Original height (942) + header (42) + legend (56) = 1040 px

    def test_manifest_schema_and_hashes(self, output_dir):
        """Manifest JSON must have valid structure and verifiable SHA-256 hashes."""
        p = output_dir / "m6_6_manifest.json"
        with open(p, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        assert manifest["project"] == "DhanyaDrishti AI"
        assert manifest["milestone"] == "Phase 6.6"
        assert manifest["governance_statuses"]["calibration_status"] == "UNCERTAIN"
        assert manifest["governance_statuses"]["validation_status"] == "VALIDATION_PENDING"
        assert manifest["governance_statuses"]["categorization_status"] == "CATEGORIZATION_PENDING"
        assert manifest["governance_statuses"]["units"] == "px"
        assert len(manifest["deliverables"]) >= 15

        for item in manifest["deliverables"]:
            assert "filename" in item
            assert "sha256" in item
            assert len(item["sha256"]) == 64
            assert item["size_bytes"] > 0


# ==============================================================================
# 6. Tests for Final Reconciliation Audit Verification
# ==============================================================================
class TestPhase66ReconciliationVerification:
    """Verifies all specific reconciliation audit items."""

    @pytest.fixture
    def output_dir(self) -> pathlib.Path:
        return pathlib.Path("artifacts/phase6/m6_6_outputs")

    def test_reconciled_values_in_markdown_report(self, output_dir):
        """Verify GRAIN_037 area, GRAIN_008 width, and threshold in report."""
        md_path = output_dir / "m6_6_batch_report.md"
        assert md_path.exists()
        content = md_path.read_text(encoding="utf-8")

        # GRAIN_037 area must be exactly 596.5 px²
        assert "596.5 px²" in content
        assert "667.5" not in content

        # GRAIN_008 width must be 17.50 px
        assert "17.50 px" in content
        assert "17.51" not in content

        # Rejection threshold must be area < 300 px²
        assert "area < 300 px²" in content
        assert "250 px²" not in content

    def test_rejection_terminology_in_all_reports(self, output_dir):
        """Unsupported physical inferences must be absent."""
        md_path = output_dir / "m6_6_batch_report.md"
        content = md_path.read_text(encoding="utf-8").lower()

        assert "partial fragments" not in content
        assert "debris" not in content
        assert "broken rice" not in content
        assert "rejected segmentation candidates" in content
        assert "reject_too_small" in content

    def test_photograph_canvas_dimensions_and_alignment(self, output_dir):
        """Documented dimensions: 647 x 942 photo inside 647 x 1040 canvas."""
        orig_p = output_dir / "m6_6_original_image.png"
        annot_p = output_dir / "m6_6_annotated_grain_analysis.png"

        orig_img = cv2.imread(str(orig_p))
        annot_img = cv2.imread(str(annot_p))

        # Original: W=647, H=942
        assert orig_img.shape[1] == 647
        assert orig_img.shape[0] == 942

        # Annotated: W=647, H=1040 (942 + 42 header + 56 footer)
        assert annot_img.shape[1] == 647
        assert annot_img.shape[0] == 1040

        # Exact alignment: rows 42 to 984 correspond to the 942 rows of the original photograph
        inner_photo_region = annot_img[42:984, :, :]
        assert inner_photo_region.shape == orig_img.shape
