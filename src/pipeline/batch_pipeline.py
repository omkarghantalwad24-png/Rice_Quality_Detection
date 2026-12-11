"""Central pipeline orchestrator for the DhanyaDrishti AI project.

Integrates Phase 6.1 through Phase 6.6 modules into a unified, reproducible,
and robust batch inspection pipeline. Operates strictly in-memory using BatchContext.
"""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Set temporary cache directory for Matplotlib if running on Windows
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import cv2
import numpy as np

from src.pipeline.stage_status import StageResult, StageStatus
from src.pipeline.exceptions import (
    InputValidationError,
    PipelineError,
    StageExecutionError,
)
from src.pipeline.context import BatchContext
from src.pipeline.adapters import (
    build_categorization_metrics,
    build_ingested_batch,
    morphology_records_to_dataframe,
    records_to_annotation_info,
    records_to_inspector_data,
)
from src.segmentation.multi_grain_segmenter import MultiGrainSegmenter, SegmentationResult
from src.morphology.extractor import IndividualGrainMorphologyExtractor
from src.calibration.calibrator import StrictCalibrator
from src.statistics.batch_stats import BatchLengthStatsEngine
from src.validation.validator import MetrologicalValidator
from src.categorization.config import load_categorization_config
from src.export.batch_exporter import BatchExportEngine
from src.visualization.image_annotator import RiceBatchImageAnnotator
from src.visualization.batch_visualizer import BatchStatisticalVisualizer
from src.reporting.batch_report_builder import BatchReportBuilder
from src.reporting.interactive_inspector import InteractiveInspectorBuilder


class BatchAnalysisPipeline:
    """Unified orchestrator for rice batch morphology and consistency analysis."""

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        min_area_px: Optional[float] = None,
        max_area_px: Optional[float] = None,
    ):
        self.config_path = Path(config_path) if config_path else None
        self.min_area_px = min_area_px
        self.max_area_px = max_area_px

        # Only override the segmenter defaults when explicitly requested, so that a
        # YAML configuration remains the single source of filtering thresholds.
        seg_override: Optional[Dict[str, Any]] = None
        grain_filtering: Dict[str, Any] = {}
        if min_area_px is not None:
            grain_filtering["min_area_px"] = min_area_px
        if max_area_px is not None:
            grain_filtering["max_area_px"] = max_area_px
        if grain_filtering:
            seg_override = {"grain_filtering": grain_filtering}

        # Initialize sub-engines
        self.segmenter = MultiGrainSegmenter(
            config=seg_override,
            config_path=self.config_path,
        )
        self.morphology_extractor = IndividualGrainMorphologyExtractor()
        self.stats_engine = BatchLengthStatsEngine()
        self.validator = MetrologicalValidator()
        self.categorization_config = load_categorization_config(self.config_path)

    def run(
        self,
        image_path: Union[str, Path],
        output_dir: Union[str, Path],
        batch_id: Optional[str] = None,
        reference_diameter_mm: Optional[float] = None,
    ) -> BatchContext:
        """Execute full end-to-end analysis on a rice batch photograph.

        Args:
            image_path: Path to input rice photograph.
            output_dir: Destination directory for all batch run deliverables.
            batch_id: Optional custom batch identifier (defaults to filename-based ID).
            reference_diameter_mm: User-confirmed reference coin diameter in mm (optional).

        Returns:
            BatchContext dataclass carrying all outputs, records, and manifest.

        Raises:
            InputValidationError: If image cannot be read or is invalid.
            StageExecutionError: If a critical pipeline stage encounters an error.
        """
        img_p = Path(image_path)
        out_p = Path(output_dir)

        if not batch_id:
            batch_id = f"BATCH_{img_p.stem.upper()}"

        context = BatchContext(
            batch_id=batch_id,
            input_image_path=img_p,
            output_dir=out_p,
            reference_diameter_mm=reference_diameter_mm,
        )

        out_p.mkdir(parents=True, exist_ok=True)

        stages = [
            ("stage_1_input_validation", self._stage_1_input_validation),
            ("stage_2_segmentation", self._stage_2_segmentation),
            ("stage_3_calibration_and_morphology", self._stage_3_calibration_and_morphology),
            ("stage_4_batch_statistics", self._stage_4_batch_statistics),
            ("stage_5_validation_status", self._stage_5_validation_status),
            ("stage_6_categorization_and_exports", self._stage_6_categorization_and_exports),
            ("stage_7_visualization_and_reporting", self._stage_7_visualization_and_reporting),
        ]

        pipeline_failed = False
        critical_error_msg = ""

        for stage_name, stage_func in stages:
            t0 = time.perf_counter()
            try:
                stage_func(context)
                dur = time.perf_counter() - t0
                warnings = context.stage_results.get(stage_name, StageResult(stage_name)).warnings
                context.record_stage(
                    StageResult(
                        stage_name=stage_name,
                        status=StageStatus.COMPLETED_WITH_WARNINGS if warnings else StageStatus.COMPLETED,
                        duration_seconds=dur,
                        warnings=warnings,
                    )
                )
            except Exception as exc:
                dur = time.perf_counter() - t0
                context.record_stage(
                    StageResult(
                        stage_name=stage_name,
                        status=StageStatus.FAILED,
                        duration_seconds=dur,
                        error_message=str(exc),
                    )
                )
                pipeline_failed = True
                critical_error_msg = f"{stage_name}: {str(exc)}"
                break

        # Stage 8: Manifest Synthesis & Finalization
        self._stage_8_manifest_synthesis(context, pipeline_failed)

        if pipeline_failed:
            raise StageExecutionError(critical_error_msg, stage_name="pipeline")

        return context

    # =========================================================================
    # Stage Implementations
    # =========================================================================

    def _stage_1_input_validation(self, context: BatchContext) -> None:
        """Validate input image existence, readability, dimensions, and checksum."""
        p = context.input_image_path
        if not p.exists():
            raise InputValidationError(f"Input image not found: {p}")
        if not p.is_file():
            raise InputValidationError(f"Input image path is not a file: {p}")

        raw_bytes = p.read_bytes()
        if len(raw_bytes) == 0:
            raise InputValidationError(f"Input image file is empty (0 bytes): {p}")

        context.image_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        # Read image with OpenCV
        image = cv2.imread(str(p))
        if image is None:
            raise InputValidationError(f"OpenCV could not decode image: {p}")

        h, w, c = image.shape
        if c != 3:
            raise InputValidationError(f"Expected 3-channel BGR image, found {c} channels")
        if h < 200 or w < 200:
            raise InputValidationError(f"Image dimensions too small ({w}x{h}). Minimum required: 200x200 px")

        context.raw_image = image
        context.image_height = h
        context.image_width = w

        # Write input metadata
        input_dir = context.output_dir / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        input_meta = {
            "batch_id": context.batch_id,
            "filename": p.name,
            "sha256": context.image_sha256,
            "height_px": h,
            "width_px": w,
            "channels": c,
            "reference_diameter_mm": context.reference_diameter_mm,
        }
        with open(input_dir / "input_metadata.json", "w", encoding="utf-8") as f:
            json.dump(input_meta, f, indent=2)

    def _illumination_flattened_segmentation(
        self, image: np.ndarray, primary_result: SegmentationResult
    ) -> SegmentationResult:
        """Fallback segmentation for unevenly lit or shadowed photographs.

        When strong illumination gradients cause global Otsu thresholding to merge
        background regions into giant components (0 accepted grains), subtract a
        morphological-opening background estimate while preserving any coin
        detection from the primary pass.
        """
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ksize = max(51, int(round(min(h, w) * 0.07)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        background = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        flattened = cv2.subtract(gray, background)
        flattened_bgr = cv2.cvtColor(flattened, cv2.COLOR_GRAY2BGR)

        if primary_result.coin_detected and primary_result.coin_info is not None:
            cx, cy, radius = primary_result.coin_info
            margin = float(
                self.segmenter.config.get("calibration", {}).get(
                    "coin_mask_margin_factor", 1.15
                )
            )
            cv2.circle(
                flattened_bgr,
                (int(cx), int(cy)),
                int(round(radius * margin)),
                (0, 0, 0),
                -1,
            )

        fallback_result = self.segmenter.segment(flattened_bgr)
        coin_detected = primary_result.coin_detected or fallback_result.coin_detected
        coin_info = (
            primary_result.coin_info
            if primary_result.coin_detected
            else fallback_result.coin_info
        )
        coin_circ = (
            primary_result.coin_circularity
            if primary_result.coin_detected
            else fallback_result.coin_circularity
        )
        fallback_result.coin_detected = coin_detected
        fallback_result.coin_info = coin_info
        fallback_result.coin_circularity = coin_circ
        fallback_result.image_path = primary_result.image_path
        fallback_result.overlay_image = self.segmenter._render_overlay(
            image, fallback_result.candidates, coin_info, coin_circ
        )
        return fallback_result

    def _stage_2_segmentation(self, context: BatchContext) -> None:
        """Execute Phase 6.1 color segmentation and coin masking."""
        if context.raw_image is None:
            raise StageExecutionError("Raw image is missing from context", stage_name="segmentation")

        seg_result = self.segmenter.segment(context.raw_image)
        if len(seg_result.accepted_grains) == 0:
            fallback_result = self._illumination_flattened_segmentation(
                context.raw_image, seg_result
            )
            if len(fallback_result.accepted_grains) > 0:
                seg_result = fallback_result
                context.record_stage(
                    StageResult(
                        stage_name="stage_2_segmentation",
                        warnings=[
                            "Primary global thresholding detected 0 accepted grains due to "
                            "uneven illumination; illumination-flattened fallback succeeded."
                        ],
                    )
                )

        context.segmentation_result = seg_result
        context.accepted_candidates = seg_result.accepted_grains
        context.rejected_candidates = seg_result.rejected_candidates

        if len(context.accepted_candidates) == 0:
            raise StageExecutionError("Zero accepted grain candidates detected in image", stage_name="segmentation")

    def _stage_3_calibration_and_morphology(self, context: BatchContext) -> None:
        """Execute Phase 6.2 strict calibration and grain morphology extraction."""
        if context.raw_image is None or context.segmentation_result is None:
            raise StageExecutionError("Prerequisites missing for morphology stage", stage_name="morphology")

        coin_info = context.segmentation_result.coin_info

        # Perform strict calibration. Physical units are produced ONLY when the user
        # supplies a confirmed reference diameter; otherwise calibration remains
        # UNCERTAIN and every measurement stays in pixels.
        calibrator = StrictCalibrator(reference_diameter_mm=context.reference_diameter_mm)
        cal_res = calibrator.calibrate(
            coin_info=coin_info,
            coin_circularity=context.segmentation_result.coin_circularity,
            img_shape=(context.image_height, context.image_width),
        )
        context.calibration_result = cal_res

        # Extract morphology for each accepted grain
        records = []
        for cand in context.accepted_candidates:
            rec = self.morphology_extractor.extract_record(
                contour=cand.contour,
                candidate_id=cand.candidate_id,
                is_touching_ambiguous=cand.is_touching_ambiguous,
                calibration_result=cal_res,
            )
            records.append(rec)

        context.morphology_records = records

    def _stage_4_batch_statistics(self, context: BatchContext) -> None:
        """Execute Phase 6.3 Bessel-corrected batch length statistics for Pop A and Pop B."""
        if not context.morphology_records:
            raise StageExecutionError("Morphology records missing for statistics", stage_name="statistics")

        # Population A: All accepted grains
        stats_a = self.stats_engine.compute(context.morphology_records, include_review_grains=True)
        # Population B: Sensitivity subset (excluding grains flagged for review)
        stats_b = self.stats_engine.compute(context.morphology_records, include_review_grains=False)

        context.stats_pop_a = stats_a
        context.stats_pop_b = stats_b

    def _stage_5_validation_status(self, context: BatchContext) -> None:
        """Integrate Phase 6.4 metrological validation framework as a status reporter."""
        cal_status = (
            context.calibration_result.status.value
            if context.calibration_result
            else "UNCERTAIN"
        )
        pixels_per_mm = (
            context.calibration_result.pixels_per_mm
            if context.calibration_result
            else None
        )

        # No verified manual-caliper dataset exists yet, so empirical validation
        # must remain VALIDATION_PENDING. It is never imputed or upgraded here.
        val_report = self.validator.execute_validation(
            calibration_status=cal_status,
            pixels_per_mm=pixels_per_mm,
        )
        context.validation_report = val_report

    def _stage_6_categorization_and_exports(self, context: BatchContext) -> None:
        """Execute Phase 6.5 categorization gate and generate CSV/JSON exports."""
        if not context.stats_pop_a or not context.morphology_records:
            raise StageExecutionError("Required statistics missing for export", stage_name="export")

        export_dir = context.output_dir / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)

        # Build in-memory ingested batch
        ingested_batch = build_ingested_batch(
            morphology_records=context.morphology_records,
            rejected_candidates=context.rejected_candidates,
            stats_a=context.stats_pop_a,
            stats_b=context.stats_pop_b,
            calibration_result=context.calibration_result,
            batch_id=context.batch_id,
        )

        exporter = BatchExportEngine(
            config=self.categorization_config,
            output_dir=export_dir,
            reports_dir=export_dir,
        )

        summary = exporter.execute_export(ingested_batch, batch_id=context.batch_id)
        context.export_summary = summary

        # Extract categorization result from summary
        cat_inputs = build_categorization_metrics(
            stats_a=context.stats_pop_a,
            stats_b=context.stats_pop_b,
            calibration_result=context.calibration_result,
            morphology_records=context.morphology_records,
        )
        context.categorization_result = exporter.categorizer.categorize_batch(cat_inputs)

    def _stage_7_visualization_and_reporting(self, context: BatchContext) -> None:
        """Execute Phase 6.6 annotated image generation, statistical charts, reports, and HTML viewer."""
        if (
            context.raw_image is None
            or not context.stats_pop_a
            or not context.morphology_records
            or not context.categorization_result
        ):
            raise StageExecutionError("Prerequisites missing for visualization", stage_name="visualization")

        img_dir = context.output_dir / "images"
        chart_dir = context.output_dir / "charts"
        report_dir = context.output_dir / "reports"
        img_dir.mkdir(parents=True, exist_ok=True)
        chart_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)

        cal_status = (
            context.calibration_result.status.value
            if context.calibration_result
            else "UNCERTAIN"
        )
        val_status = (
            context.validation_report.overall_phase6_4_status
            if context.validation_report
            else "VALIDATION_PENDING"
        )
        cat_status = context.categorization_result.categorization_status

        # 1. Image Annotation
        ann_grains, ann_rejects = records_to_annotation_info(
            morphology_records=context.morphology_records,
            rejected_candidates=context.rejected_candidates,
            stats_a=context.stats_pop_a,
        )
        coin_info = (
            context.segmentation_result.coin_info
            if context.segmentation_result
            else None
        )

        annotator = RiceBatchImageAnnotator(
            original_image=context.raw_image,
            grains=ann_grains,
            rejected_candidates=ann_rejects,
            coin_info=coin_info,
            calibration_status=cal_status,
        )
        context.image_artifacts = annotator.generate_all_image_outputs(img_dir)

        # 2. Statistical Charts
        lengths = [r.major_axis_px for r in context.morphology_records]
        widths = [r.minor_axis_px for r in context.morphology_records]
        cand_ids = [r.candidate_id for r in context.morphology_records]
        rev_ids = [r.candidate_id for r in context.morphology_records if r.measurement_review_required]
        out_ids = context.stats_pop_a.outlier_candidate_ids

        visualizer = BatchStatisticalVisualizer(
            lengths_px=lengths,
            widths_px=widths,
            candidate_ids=cand_ids,
            review_required_ids=rev_ids,
            outlier_ids=out_ids,
            rejected_count=len(context.rejected_candidates),
            calibration_status=cal_status,
        )

        pop_a_metrics = {
            "sample_count_n": context.stats_pop_a.n_total_accepted,
            "mean_px": context.stats_pop_a.mean_px,
            "sample_std_px": context.stats_pop_a.std_px,
            "median_px": context.stats_pop_a.median_px,
            "iqr_px": context.stats_pop_a.iqr_px,
            "min_px": context.stats_pop_a.min_px,
            "max_px": context.stats_pop_a.max_px,
            "cv_percent": context.stats_pop_a.cv_percent,
            "n_outliers": context.stats_pop_a.n_outliers,
        }

        pop_b_metrics = {}
        if context.stats_pop_b:
            pop_b_metrics = {
                "sample_count_n": context.stats_pop_b.n_included_in_stats,
                "mean_px": context.stats_pop_b.mean_px,
                "sample_std_px": context.stats_pop_b.std_px,
                "median_px": context.stats_pop_b.median_px,
                "iqr_px": context.stats_pop_b.iqr_px,
                "min_px": context.stats_pop_b.min_px,
                "max_px": context.stats_pop_b.max_px,
                "cv_percent": context.stats_pop_b.cv_percent,
                "n_outliers": context.stats_pop_b.n_outliers,
            }

        context.chart_artifacts = visualizer.generate_all_charts(
            output_dir=chart_dir,
            pop_a_metrics=pop_a_metrics,
            pop_b_metrics=pop_b_metrics,
            categorization_status=cat_status,
        )

        # 3. Interactive Inspector HTML Dashboard
        inspector_grains, inspector_rejects = records_to_inspector_data(
            morphology_records=context.morphology_records,
            rejected_candidates=context.rejected_candidates,
            stats_a=context.stats_pop_a,
        )
        coin_diameter_px = float(coin_info[2] * 2) if coin_info else 0.0
        inspector_builder = InteractiveInspectorBuilder(
            image_bgr=context.raw_image,
            image_dims=(context.image_width, context.image_height),
            coin_info=coin_info,
            calibration_status=cal_status,
            validation_status=val_status,
            categorization_status=cat_status,
        )
        html_path = report_dir / "interactive_inspector.html"
        inspector_builder.build_dashboard(
            grains=inspector_grains,
            rejected_candidates=inspector_rejects,
            pop_a_stats=pop_a_metrics,
            pop_b_stats=pop_b_metrics,
            dest_path=html_path,
            batch_id=context.batch_id,
        )
        context.report_artifacts["interactive_inspector_html"] = html_path

        # 4. Reports (Markdown and PDF)
        grains_df = morphology_records_to_dataframe(context.morphology_records)
        rejected_dicts = [
            {
                "candidate_id": c.candidate_id,
                "area_px": c.area_px,
                "major_axis_px": 0.0,
                "minor_axis_px": 0.0,
                "aspect_ratio": 0.0,
                "rejection_reason": c.rejection_reason or "REJECT_TOO_SMALL",
                "is_touching_ambiguous": c.is_touching_ambiguous,
            }
            for c in context.rejected_candidates
        ]

        report_builder = BatchReportBuilder(
            batch_id=context.batch_id,
            pop_a_metrics=pop_a_metrics,
            pop_b_metrics=pop_b_metrics,
            grain_measurements=grains_df,
            rejected_candidates=rejected_dicts,
            image_artifacts=context.image_artifacts,
            chart_artifacts=context.chart_artifacts,
            calibration_status=cal_status,
            validation_status=val_status,
            categorization_status=cat_status,
            coin_diameter_px=coin_diameter_px,
        )

        md_path = report_dir / "batch_inspection_report.md"
        report_builder.generate_markdown_report(md_path)
        context.report_artifacts["batch_report_md"] = md_path

        pdf_path = report_dir / "batch_inspection_report.pdf"
        try:
            report_builder.generate_pdf_report(pdf_path)
            context.report_artifacts["batch_report_pdf"] = pdf_path
        except Exception as pdf_exc:
            # Non-critical reporting issue: log warning
            warn_msg = f"PDF generation warning: {str(pdf_exc)}"
            curr_warns = context.stage_results.get("stage_7_visualization_and_reporting", StageResult("stage_7_visualization_and_reporting")).warnings
            curr_warns.append(warn_msg)

    def _stage_8_manifest_synthesis(self, context: BatchContext, pipeline_failed: bool) -> None:
        """Synthesize final batch manifest JSON atomically."""
        final_status = StageStatus.FAILED if pipeline_failed else StageStatus.COMPLETED
        if not pipeline_failed:
            has_warnings = any(
                res.status == StageStatus.COMPLETED_WITH_WARNINGS
                for res in context.stage_results.values()
            )
            if has_warnings:
                final_status = StageStatus.COMPLETED_WITH_WARNINGS

        context.finalize(final_status)

        manifest_data = context.to_manifest_dict()
        manifest_path = context.output_dir / "batch_manifest.json"

        # Atomic write
        temp_path = context.output_dir / ".batch_manifest.json.tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)
        temp_path.replace(manifest_path)

