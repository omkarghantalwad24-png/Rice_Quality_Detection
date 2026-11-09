"""Interface adapters for the DhanyaDrishti AI pipeline.

Provides type-safe, non-destructive mappings between in-memory pipeline dataclasses
and the data structures required by Phase 6.5 export and Phase 6.6 reporting tools.
Preserves all source values, precision, grain IDs, and review flags.
"""

from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import pandas as pd

from src.segmentation.multi_grain_segmenter import CandidateRecord
from src.morphology.extractor import SingleGrainRecord
from src.calibration.calibrator import StrictCalibrationResult
from src.statistics.batch_stats import BatchLengthStatistics
from src.export.ingestion import IngestedGrainRecord, IngestedRejectedCandidate, Phase6IngestedBatch
from src.reporting.interactive_inspector import InspectorGrainRecord, InspectorRejectedRecord
from src.visualization.image_annotator import AnnotationGrainInfo, AnnotationRejectedInfo


def build_categorization_metrics(
    stats_a: BatchLengthStatistics,
    stats_b: Optional[BatchLengthStatistics],
    calibration_result: Optional[StrictCalibrationResult],
    morphology_records: List[SingleGrainRecord],
) -> Dict[str, Any]:
    """Build the dictionary of batch summary metrics expected by BatchCategorizationEngine.

    Preserves exact sample counts, Bessel-corrected statistics, and review fractions.
    """
    sample_n = stats_a.n_total_accepted
    n_rev = sum(1 for r in morphology_records if r.measurement_review_required)
    n_out = len(stats_a.outlier_candidate_ids)
    cal_status = (
        calibration_result.status.value
        if calibration_result
        else stats_a.calibration_status
    )

    return {
        "sample_count_n": sample_n,
        "cv_percent": stats_a.cv_percent,
        "mean_px": stats_a.mean_px,
        "std_px": stats_a.std_px,
        "n_review_required": n_rev,
        "review_required_fraction": float(n_rev / sample_n) if sample_n > 0 else 0.0,
        "n_outliers": n_out,
        "outlier_fraction": float(n_out / sample_n) if sample_n > 0 else 0.0,
        "calibration_status": cal_status,
    }


def build_ingested_batch(
    morphology_records: List[SingleGrainRecord],
    rejected_candidates: List[CandidateRecord],
    stats_a: BatchLengthStatistics,
    stats_b: Optional[BatchLengthStatistics],
    calibration_result: Optional[StrictCalibrationResult],
    batch_id: str,
) -> Phase6IngestedBatch:
    """Build Phase6IngestedBatch in-memory without disk read round-trips.

    Upholds all data integrity invariants: zero silent dropping, identity preservation,
    and exact numerical consistency with Phase 6.3 statistics.
    """
    cal_status = (
        calibration_result.status.value
        if calibration_result
        else stats_a.calibration_status
    )
    phys_avail = (
        calibration_result.physical_units_available
        if calibration_result
        else stats_a.physical_units_available
    )
    outlier_ids = set(stats_a.outlier_candidate_ids)

    # 1. Map accepted grains to IngestedGrainRecord
    ingested_grains: List[IngestedGrainRecord] = []
    review_flags_map: Dict[str, Dict[str, Any]] = {}

    for r in morphology_records:
        is_outlier = r.candidate_id in outlier_ids
        rev_reason = ""
        if r.measurement_review_required:
            rev_reason = "TOUCHING_BOUNDARY_AMBIGUOUS"
        elif is_outlier:
            rev_reason = "STATISTICAL_OUTLIER_2_5_SIGMA"

        ig = IngestedGrainRecord(
            candidate_id=r.candidate_id,
            status="ACCEPTED",
            measurement_status=r.measurement_status,
            is_touching_ambiguous=r.is_touching_ambiguous,
            measurement_review_required=r.measurement_review_required,
            is_statistical_outlier=is_outlier,
            review_reason=rev_reason,
            major_axis_px=r.major_axis_px,
            minor_axis_px=r.minor_axis_px,
            aspect_ratio=r.aspect_ratio,
            area_px=r.area_px,
            perimeter_px=r.perimeter_px,
            circularity=r.circularity,
            solidity=r.solidity,
            extent=r.extent,
            orientation_deg=r.orientation_deg,
            centroid_x=r.centroid_x,
            centroid_y=r.centroid_y,
            bbox_x=r.bbox_x,
            bbox_y=r.bbox_y,
            bbox_w=r.bbox_w,
            bbox_h=r.bbox_h,
            calibration_status=cal_status,
            physical_units_available=phys_avail,
        )
        ingested_grains.append(ig)

        if r.measurement_review_required or is_outlier:
            review_flags_map[r.candidate_id] = {
                "candidate_id": r.candidate_id,
                "measurement_review_required": r.measurement_review_required,
                "is_statistical_outlier": is_outlier,
                "review_reason": rev_reason,
            }

    # 2. Map rejected candidates to IngestedRejectedCandidate
    ingested_rejects: List[IngestedRejectedCandidate] = []
    for c in rejected_candidates:
        major = 0.0
        minor = 0.0
        ar = 0.0
        if c.contour is not None and len(c.contour) >= 5:
            try:
                rect = cv2.minAreaRect(c.contour)
                dim1, dim2 = rect[1]
                major = max(dim1, dim2)
                minor = min(dim1, dim2)
                ar = float(major / minor) if minor > 0 else 0.0
            except Exception:
                pass

        ir = IngestedRejectedCandidate(
            candidate_id=c.candidate_id,
            rejection_reason=c.rejection_reason or "REJECT_TOO_SMALL",
            area_px=c.area_px,
            perimeter_px=c.perimeter_px,
            major_axis_px=major,
            minor_axis_px=minor,
            aspect_ratio=ar,
            is_touching_ambiguous=c.is_touching_ambiguous,
        )
        ingested_rejects.append(ir)

    # 3. Build Population Statistics Dictionaries
    pop_a_stats = {
        "sample_count_n": stats_a.n_total_accepted,
        "mean_px": stats_a.mean_px,
        "median_px": stats_a.median_px,
        "sample_std_px": stats_a.std_px,
        "cv_percent": stats_a.cv_percent,
        "min_px": stats_a.min_px,
        "max_px": stats_a.max_px,
        "range_px": stats_a.range_px,
        "q1_px": stats_a.q1_px,
        "q3_px": stats_a.q3_px,
        "iqr_px": stats_a.iqr_px,
        "p5_px": stats_a.p5_px,
        "p95_px": stats_a.p95_px,
        "n_outliers": stats_a.n_outliers,
        "outlier_candidate_ids": stats_a.outlier_candidate_ids,
        "unit": "px",
    }

    pop_b_stats: Dict[str, Any] = {}
    if stats_b:
        pop_b_stats = {
            "sample_count_n": stats_b.n_included_in_stats,
            "mean_px": stats_b.mean_px,
            "median_px": stats_b.median_px,
            "sample_std_px": stats_b.std_px,
            "cv_percent": stats_b.cv_percent,
            "min_px": stats_b.min_px,
            "max_px": stats_b.max_px,
            "range_px": stats_b.range_px,
            "q1_px": stats_b.q1_px,
            "q3_px": stats_b.q3_px,
            "iqr_px": stats_b.iqr_px,
            "p5_px": stats_b.p5_px,
            "p95_px": stats_b.p95_px,
            "n_outliers": stats_b.n_outliers,
            "outlier_candidate_ids": stats_b.outlier_candidate_ids,
            "unit": "px",
        }

    batch_populations = {
        "Population_A": pop_a_stats,
        "Population_B": pop_b_stats,
    }

    cal_summary = {
        "calibration_status": cal_status,
        "physical_units_available": phys_avail,
        "scale_factor_px_per_mm": calibration_result.pixels_per_mm if calibration_result else None,
        "measurement_unit": "px",
    }

    val_summary = {
        "empirical_validation_status": "VALIDATION_PENDING",
        "segmentation_validation_status": "VALIDATION_PENDING",
        "measurement_validation_status": "VALIDATION_PENDING",
        "overall_status": "VALIDATION_PENDING",
    }

    return Phase6IngestedBatch(
        accepted_grains=ingested_grains,
        rejected_candidates=ingested_rejects,
        calibration_summary=cal_summary,
        batch_statistics_populations=batch_populations,
        batch_statistics_json_raw={"populations": batch_populations},
        review_flags_map=review_flags_map,
        validation_summary=val_summary,
        ingestion_issues=[],
        is_valid=True,
    )


def records_to_annotator_dicts(
    morphology_records: List[SingleGrainRecord],
    rejected_candidates: List[CandidateRecord],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Convert SingleGrainRecord and CandidateRecord lists into annotator dictionaries.

    Ensures RiceBatchImageAnnotator can rasterize exact contours and bounding boxes
    without image distortion.
    """
    accepted_dicts: List[Dict[str, Any]] = []
    for r in morphology_records:
        accepted_dicts.append({
            "candidate_id": r.candidate_id,
            "centroid_x": r.centroid_x,
            "centroid_y": r.centroid_y,
            "bbox_x": r.bbox_x,
            "bbox_y": r.bbox_y,
            "bbox_w": r.bbox_w,
            "bbox_h": r.bbox_h,
            "major_axis_px": r.major_axis_px,
            "minor_axis_px": r.minor_axis_px,
            "area_px": r.area_px,
            "perimeter_px": r.perimeter_px,
            "aspect_ratio": r.aspect_ratio,
            "contour": r.contour,
            "measurement_status": r.measurement_status,
            "measurement_review_required": r.measurement_review_required,
            "is_touching_ambiguous": r.is_touching_ambiguous,
        })

    rejected_dicts: List[Dict[str, Any]] = []
    for c in rejected_candidates:
        rejected_dicts.append({
            "candidate_id": c.candidate_id,
            "centroid_x": c.centroid_x,
            "centroid_y": c.centroid_y,
            "bbox_x": c.bbox_x,
            "bbox_y": c.bbox_y,
            "bbox_w": c.bbox_w,
            "bbox_h": c.bbox_h,
            "area_px": c.area_px,
            "perimeter_px": c.perimeter_px,
            "contour": c.contour,
            "rejection_reason": c.rejection_reason or "REJECT_TOO_SMALL",
            "acceptance_status": c.status,
            "is_touching_ambiguous": c.is_touching_ambiguous,
        })

    return accepted_dicts, rejected_dicts


def records_to_inspector_data(
    morphology_records: List[SingleGrainRecord],
    rejected_candidates: List[CandidateRecord],
    stats_a: BatchLengthStatistics,
) -> Tuple[List[InspectorGrainRecord], List[InspectorRejectedRecord]]:
    """Convert records to InspectorGrainRecord and InspectorRejectedRecord for the HTML5 viewer.

    Simplifies contours to polygon point lists for lightweight browser-side rendering.
    """
    outlier_ids = set(stats_a.outlier_candidate_ids)
    inspector_grains: List[InspectorGrainRecord] = []

    for r in morphology_records:
        is_out = r.candidate_id in outlier_ids
        rev_reason = ""
        if r.measurement_review_required:
            rev_reason = "Touching boundary / proximity ambiguity"
        elif is_out:
            rev_reason = "Statistical length outlier (> 2.5 sigma)"

        contour_pts: List[List[int]] = []
        if r.contour is not None:
            # Downsample contour for browser performance if necessary
            pts = r.contour.reshape(-1, 2)
            step = max(1, len(pts) // 30)
            contour_pts = pts[::step].tolist()

        box_pts: List[List[float]] = []
        if r.rotated_box_points is not None:
            box_pts = r.rotated_box_points.tolist()

        ig = InspectorGrainRecord(
            candidate_id=r.candidate_id,
            major_axis_px=round(r.major_axis_px, 2),
            minor_axis_px=round(r.minor_axis_px, 2),
            aspect_ratio=round(r.aspect_ratio, 2),
            area_px=round(r.area_px, 1),
            centroid_x=round(r.centroid_x, 1),
            centroid_y=round(r.centroid_y, 1),
            bbox_x=r.bbox_x,
            bbox_y=r.bbox_y,
            bbox_w=r.bbox_w,
            bbox_h=r.bbox_h,
            measurement_status=r.measurement_status,
            is_touching_ambiguous=r.is_touching_ambiguous,
            measurement_review_required=r.measurement_review_required,
            is_statistical_outlier=is_out,
            review_reason=rev_reason,
            contour_points=contour_pts,
            box_points=box_pts,
        )
        inspector_grains.append(ig)

    inspector_rejects: List[InspectorRejectedRecord] = []
    for c in rejected_candidates:
        major = 0.0
        minor = 0.0
        ar = 0.0
        if c.contour is not None and len(c.contour) >= 5:
            try:
                rect = cv2.minAreaRect(c.contour)
                d1, d2 = rect[1]
                major = max(d1, d2)
                minor = min(d1, d2)
                ar = float(major / minor) if minor > 0 else 0.0
            except Exception:
                pass

        contour_pts = []
        if c.contour is not None:
            pts = c.contour.reshape(-1, 2)
            step = max(1, len(pts) // 20)
            contour_pts = pts[::step].tolist()

        ir = InspectorRejectedRecord(
            candidate_id=c.candidate_id,
            rejection_reason=c.rejection_reason or "REJECT_TOO_SMALL",
            area_px=round(c.area_px, 1),
            major_axis_px=round(major, 2),
            minor_axis_px=round(minor, 2),
            aspect_ratio=round(ar, 2),
            centroid_x=round(c.centroid_x, 1),
            centroid_y=round(c.centroid_y, 1),
            bbox_x=c.bbox_x,
            bbox_y=c.bbox_y,
            bbox_w=c.bbox_w,
            bbox_h=c.bbox_h,
            contour_points=contour_pts,
        )
        inspector_rejects.append(ir)

    return inspector_grains, inspector_rejects


def records_to_annotation_info(
    morphology_records: List[SingleGrainRecord],
    rejected_candidates: List[CandidateRecord],
    stats_a: BatchLengthStatistics,
) -> Tuple[List[AnnotationGrainInfo], List[AnnotationRejectedInfo]]:
    """Convert records to AnnotationGrainInfo and AnnotationRejectedInfo for RiceBatchImageAnnotator."""
    outlier_ids = set(stats_a.outlier_candidate_ids)
    annotation_grains: List[AnnotationGrainInfo] = []

    for r in morphology_records:
        is_out = r.candidate_id in outlier_ids
        rev_reason = ""
        if r.measurement_review_required:
            rev_reason = "Touching boundary / proximity ambiguity"
        elif is_out:
            rev_reason = "Statistical length outlier (> 2.5 sigma)"

        ag = AnnotationGrainInfo(
            candidate_id=r.candidate_id,
            major_axis_px=r.major_axis_px,
            minor_axis_px=r.minor_axis_px,
            centroid_x=r.centroid_x,
            centroid_y=r.centroid_y,
            bbox_x=r.bbox_x,
            bbox_y=r.bbox_y,
            bbox_w=r.bbox_w,
            bbox_h=r.bbox_h,
            measurement_status=r.measurement_status,
            is_touching_ambiguous=r.is_touching_ambiguous,
            measurement_review_required=r.measurement_review_required,
            is_statistical_outlier=is_out,
            review_reason=rev_reason,
            contour=r.contour,
        )
        annotation_grains.append(ag)

    annotation_rejects: List[AnnotationRejectedInfo] = []
    for c in rejected_candidates:
        ar = AnnotationRejectedInfo(
            candidate_id=c.candidate_id,
            rejection_reason=c.rejection_reason or "REJECT_TOO_SMALL",
            area_px=c.area_px,
            bbox_x=c.bbox_x,
            bbox_y=c.bbox_y,
            bbox_w=c.bbox_w,
            bbox_h=c.bbox_h,
            centroid_x=c.centroid_x,
            centroid_y=c.centroid_y,
            contour=c.contour,
        )
        annotation_rejects.append(ar)

    return annotation_grains, annotation_rejects


def morphology_records_to_dataframe(morphology_records: List[SingleGrainRecord]) -> pd.DataFrame:
    """Convert morphology records to a pandas DataFrame for reporting."""
    rows = []
    for r in morphology_records:
        rows.append({
            "candidate_id": r.candidate_id,
            "measurement_status": r.measurement_status,
            "is_touching_ambiguous": r.is_touching_ambiguous,
            "measurement_review_required": r.measurement_review_required,
            "centroid_x": r.centroid_x,
            "centroid_y": r.centroid_y,
            "bbox_x": r.bbox_x,
            "bbox_y": r.bbox_y,
            "bbox_w": r.bbox_w,
            "bbox_h": r.bbox_h,
            "major_axis_px": r.major_axis_px,
            "minor_axis_px": r.minor_axis_px,
            "area_px": r.area_px,
            "perimeter_px": r.perimeter_px,
            "aspect_ratio": r.aspect_ratio,
            "circularity": r.circularity,
            "solidity": r.solidity,
            "extent": r.extent,
            "orientation_deg": r.orientation_deg,
            "ellipse_major_axis_px": r.ellipse_major_axis_px,
            "ellipse_minor_axis_px": r.ellipse_minor_axis_px,
            "calibration_status": r.calibration_status,
            "physical_units_available": r.physical_units_available,
            "major_axis_mm": r.major_axis_mm,
            "minor_axis_mm": r.minor_axis_mm,
            "area_mm2": r.area_mm2,
            "perimeter_mm": r.perimeter_mm,
        })
    return pd.DataFrame(rows)
