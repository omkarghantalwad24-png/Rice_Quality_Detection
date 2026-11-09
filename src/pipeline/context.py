"""Shared in-memory context for the DhanyaDrishti AI batch pipeline.

Carries all intermediate and final data objects between pipeline stages,
eliminating redundant file round-trips while preserving typed records.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from src.pipeline.stage_status import StageResult, StageStatus
from src.segmentation.multi_grain_segmenter import CandidateRecord, SegmentationResult
from src.calibration.calibrator import StrictCalibrationResult
from src.morphology.extractor import SingleGrainRecord
from src.statistics.batch_stats import BatchLengthStatistics
from src.validation.validator import Phase64ValidationSummary
from src.categorization.categorizer import BatchCategorizationResult
from src.export.batch_exporter import ExportArtifactsSummary


@dataclass
class BatchContext:
    """Carries in-memory execution state, inputs, outputs, and audit logs."""
    batch_id: str
    input_image_path: Path
    output_dir: Path
    reference_diameter_mm: Optional[float] = None

    # Input image data
    raw_image: Optional[np.ndarray] = None
    image_height: int = 0
    image_width: int = 0
    image_sha256: str = ""

    # Stage 1: Segmentation
    segmentation_result: Optional[SegmentationResult] = None
    accepted_candidates: List[CandidateRecord] = field(default_factory=list)
    rejected_candidates: List[CandidateRecord] = field(default_factory=list)

    # Stage 2: Calibration & Morphology
    calibration_result: Optional[StrictCalibrationResult] = None
    morphology_records: List[SingleGrainRecord] = field(default_factory=list)

    # Stage 3: Batch Length Statistics
    stats_pop_a: Optional[BatchLengthStatistics] = None
    stats_pop_b: Optional[BatchLengthStatistics] = None

    # Stage 4: Validation Framework
    validation_report: Optional[Phase64ValidationSummary] = None

    # Stage 5: Categorization & Exports
    categorization_result: Optional[BatchCategorizationResult] = None
    export_summary: Optional[ExportArtifactsSummary] = None

    # Stage 6: Visualization & Reporting
    image_artifacts: Dict[str, Path] = field(default_factory=dict)
    chart_artifacts: Dict[str, Path] = field(default_factory=dict)
    report_artifacts: Dict[str, Path] = field(default_factory=dict)

    # Execution telemetry
    start_time_iso: str = field(default_factory=lambda: datetime.now().isoformat())
    end_time_iso: Optional[str] = None
    stage_results: Dict[str, StageResult] = field(default_factory=dict)
    overall_status: StageStatus = StageStatus.NOT_STARTED
    total_duration_seconds: float = 0.0

    def record_stage(self, result: StageResult) -> None:
        """Record the outcome of a stage."""
        self.stage_results[result.stage_name] = result

    def finalize(self, status: StageStatus) -> None:
        """Mark pipeline execution as finished."""
        self.overall_status = status
        self.end_time_iso = datetime.now().isoformat()
        self.total_duration_seconds = sum(
            res.duration_seconds for res in self.stage_results.values()
        )

    def to_manifest_dict(self) -> Dict[str, Any]:
        """Generate complete execution manifest dictionary."""
        cal_status = (
            self.calibration_result.status.value
            if self.calibration_result
            else "NOT_EVALUATED"
        )
        phys_units = (
            self.calibration_result.physical_units_available
            if self.calibration_result
            else False
        )
        val_status = (
            self.validation_report.overall_phase6_4_status
            if self.validation_report
            else "NOT_EVALUATED"
        )
        cat_status = (
            self.categorization_result.categorization_status
            if self.categorization_result
            else "NOT_EVALUATED"
        )
        cat_id = (
            self.categorization_result.category_id
            if self.categorization_result
            else "NOT_EVALUATED"
        )

        all_artifacts = {}
        for k, p in self.image_artifacts.items():
            all_artifacts[f"image_{k}"] = str(p.relative_to(self.output_dir)) if p.is_relative_to(self.output_dir) else str(p)
        for k, p in self.chart_artifacts.items():
            all_artifacts[f"chart_{k}"] = str(p.relative_to(self.output_dir)) if p.is_relative_to(self.output_dir) else str(p)
        for k, p in self.report_artifacts.items():
            all_artifacts[f"report_{k}"] = str(p.relative_to(self.output_dir)) if p.is_relative_to(self.output_dir) else str(p)
        if self.export_summary:
            for k, p in self.export_summary.to_dict().get("generated_files", {}).items():
                p_obj = Path(p)
                all_artifacts[f"export_{k}"] = str(p_obj.relative_to(self.output_dir)) if p_obj.is_relative_to(self.output_dir) else str(p)

        all_warnings = []
        for s_res in self.stage_results.values():
            all_warnings.extend(s_res.warnings)

        all_errors = [
            f"{name}: {res.error_message}"
            for name, res in self.stage_results.items()
            if res.error_message
        ]

        pop_a_dict = self.stats_pop_a.to_dict() if self.stats_pop_a else None
        pop_b_dict = self.stats_pop_b.to_dict() if self.stats_pop_b else None

        return {
            "batch_id": self.batch_id,
            "pipeline_version": "6.7.2",
            "execution_timestamp": self.start_time_iso,
            "completion_timestamp": self.end_time_iso,
            "total_duration_seconds": round(self.total_duration_seconds, 4),
            "overall_status": self.overall_status.value,
            "input_metadata": {
                "filename": self.input_image_path.name,
                "sha256": self.image_sha256,
                "height_px": self.image_height,
                "width_px": self.image_width,
                "reference_diameter_mm": self.reference_diameter_mm,
            },
            "candidate_counts": {
                "total_candidates": len(self.accepted_candidates) + len(self.rejected_candidates),
                "accepted_grains": len(self.accepted_candidates),
                "rejected_candidates": len(self.rejected_candidates),
                "measured_grains": sum(1 for m in self.morphology_records if m.measurement_status == "MEASURED"),
                "review_required_grains": sum(1 for m in self.morphology_records if m.measurement_review_required),
                "outlier_grains": len(self.stats_pop_a.outlier_candidate_ids) if self.stats_pop_a else 0,
            },
            "governance_statuses": {
                "calibration_status": cal_status,
                "physical_units_available": phys_units,
                "empirical_validation_status": val_status,
                "categorization_status": cat_status,
                "assigned_category_id": cat_id,
                # Canonical statistics remain in pixels; the factor makes the
                # millimetre view reproducible without touching frozen exports.
                "measurement_unit": "px",
                "pixels_per_mm": (
                    float(self.calibration_result.pixels_per_mm)
                    if self.calibration_result and self.calibration_result.pixels_per_mm
                    else None
                ),
                "detected_diameter_px": (
                    float(self.calibration_result.detected_diameter_px)
                    if self.calibration_result and self.calibration_result.detected_diameter_px
                    else None
                ),
                "user_confirmed_diameter_mm": (
                    float(self.calibration_result.user_confirmed_diameter_mm)
                    if self.calibration_result
                    and self.calibration_result.user_confirmed_diameter_mm
                    else None
                ),
            },
            "population_statistics": {
                "population_a": pop_a_dict,
                "population_b": pop_b_dict,
            },
            "stage_execution": {
                name: res.to_dict() for name, res in self.stage_results.items()
            },
            "generated_artifacts": all_artifacts,
            "warnings": all_warnings,
            "errors": all_errors,
        }

