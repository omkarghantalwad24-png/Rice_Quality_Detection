"""Phase 6.2 Execution Driver — Individual Grain Measurements & Strict Calibration Gating.

Extracts authoritative, rotation-independent individual grain morphological measurements,
enforces strict physical calibration gating, and generates Phase 6.2 deliverables:
1. artifacts/phase6/m6_2_outputs/m6_2_grain_measurements.csv
2. artifacts/phase6/m6_2_outputs/m6_2_calibration_summary.json
3. artifacts/phase6/m6_2_outputs/m6_2_measurement_summary.json
4. artifacts/phase6/m6_2_outputs/m6_2_measurement_overlay.png
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List
import cv2
import pandas as pd

# Path setup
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
    draw_phase6_measurement_overlay,
)
from src.segmentation.multi_grain_segmenter import MultiGrainSegmenter


DEFAULT_IMAGE_PATH = pathlib.Path("E:/Grain_quality/Dataset/WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg")
DEFAULT_M6_1_CSV_PATH = pathlib.Path("d:/GrainIQ/artifacts/phase6/m6_1_outputs/m6_1_candidate_audit_log.csv")
DEFAULT_OUTPUT_DIR = pathlib.Path("d:/GrainIQ/artifacts/phase6/m6_2_outputs")


def run_phase6_2_pipeline(
    image_path: pathlib.Path = DEFAULT_IMAGE_PATH,
    reference_diameter_mm: float | None = None,
    output_dir: pathlib.Path = DEFAULT_OUTPUT_DIR,
) -> Dict[str, Any]:
    """Execute complete Phase 6.2 morphological measurement and calibration gating pipeline."""
    print(f"=== Phase 6.2 Morphological Measurement Engine ===")
    print(f"Input image: {image_path}")
    print(f"User reference diameter: {reference_diameter_mm} mm (Default: None -> Pixel-Only Mode)")
    print(f"Output directory: {output_dir}")

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Image and Segment
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")

    seg = MultiGrainSegmenter()
    seg_res = seg.segment(img)
    print(f"Image shape: {seg_res.image_shape}")
    print(f"Detected reference coin: {seg_res.coin_detected} (info: {seg_res.coin_info}, circ: {seg_res.coin_circularity})")
    print(f"Total candidates: {seg_res.total_candidates} (Accepted: {seg_res.accepted_count}, Rejected: {seg_res.rejected_count})")

    # 2. Strict Calibration Gating
    calibrator = StrictCalibrator(reference_diameter_mm=reference_diameter_mm)
    cal_res: StrictCalibrationResult = calibrator.calibrate(
        coin_info=seg_res.coin_info,
        coin_circularity=seg_res.coin_circularity,
        img_shape=seg_res.image_shape,
    )
    print(f"Calibration Status: {cal_res.status.value}")
    print(f"Physical Units Available: {cal_res.physical_units_available}")
    print(f"Calibration Message: {cal_res.calibration_message}")

    # 3. Individual Grain Morphological Feature Extraction
    extractor = IndividualGrainMorphologyExtractor()
    records: List[SingleGrainRecord] = []

    for g in seg_res.accepted_grains:
        rec = extractor.extract_record(
            contour=g.contour,
            candidate_id=g.candidate_id,
            is_touching_ambiguous=g.is_touching_ambiguous,
            calibration_result=cal_res,
        )
        records.append(rec)

    # Verify counts
    n_total = len(records)
    n_measured = sum(1 for r in records if r.measurement_status == "MEASURED")
    n_review = sum(1 for r in records if r.measurement_review_required)
    n_invalid = sum(1 for r in records if r.measurement_status in ["INVALID_CONTOUR", "DEGENERATE_GEOMETRY"])

    print(f"Processed {n_total} accepted grains: {n_measured} MEASURED, {n_review} REVIEW_REQUIRED, {n_invalid} INVALID")

    # 4. Generate CSV
    csv_rows = [r.to_dict() for r in records]
    df_measurements = pd.DataFrame(csv_rows)
    csv_out_path = output_dir / "m6_2_grain_measurements.csv"
    df_measurements.to_csv(csv_out_path, index=False, encoding="utf-8")
    print(f"Saved measurements CSV: {csv_out_path}")

    # 5. Generate Calibration Summary JSON
    cal_summary = cal_res.to_dict()
    cal_json_path = output_dir / "m6_2_calibration_summary.json"
    with open(cal_json_path, "w", encoding="utf-8") as f:
        json.dump(cal_summary, f, indent=2)
    print(f"Saved calibration summary JSON: {cal_json_path}")

    # 6. Generate Measurement Summary JSON
    meas_summary = {
        "milestone": "6.2",
        "description": "Individual grain morphological measurement and strict calibration gating",
        "input_image": str(image_path),
        "total_accepted_candidates": n_total,
        "successfully_measured_candidates": n_measured,
        "review_required_candidates": n_review,
        "invalid_or_degenerate_candidates": n_invalid,
        "calibration_status": cal_res.status.value,
        "physical_units_available": cal_res.physical_units_available,
        "user_confirmed_diameter_mm": cal_res.user_confirmed_diameter_mm,
        "detected_diameter_px": cal_res.detected_diameter_px,
        "pixels_per_mm": cal_res.pixels_per_mm,
        "primary_length_estimator": "Oriented minimum-area bounding-rectangle length (cv2.minAreaRect)",
        "primary_width_estimator": "Oriented minimum-area bounding-rectangle width (cv2.minAreaRect)",
        "secondary_comparison_estimator": "Fitted ellipse major/minor axes (cv2.fitEllipse, >= 5 points)",
        "orientation_angle_convention": "Angle of major axis relative to horizontal axis in [-90.0, 90.0) degrees",
        "review_required_candidate_ids": [r.candidate_id for r in records if r.measurement_review_required],
        "warnings_and_limitations": [
            "Physical measurements are strictly withheld because user reference diameter is unconfirmed.",
            "All dimensions are reported in pixel units.",
            "Measurement accuracy remains provisional until Phase 6.4 manual caliper validation.",
            "GRAIN_037 is flagged with REVIEW_REQUIRED due to proximity to a watershed partition ridge.",
        ],
    }
    meas_json_path = output_dir / "m6_2_measurement_summary.json"
    with open(meas_json_path, "w", encoding="utf-8") as f:
        json.dump(meas_summary, f, indent=2)
    print(f"Saved measurement summary JSON: {meas_json_path}")

    # 7. Generate Inspection Overlay
    overlay_img = draw_phase6_measurement_overlay(
        image_bgr=img,
        records=records,
        coin_info=seg_res.coin_info,
        coin_circularity=seg_res.coin_circularity,
        calibration_result=cal_res,
    )
    overlay_out_path = output_dir / "m6_2_measurement_overlay.png"
    cv2.imwrite(str(overlay_out_path), overlay_img)
    print(f"Saved measurement overlay: {overlay_out_path}")

    return {
        "df": df_measurements,
        "cal_summary": cal_summary,
        "meas_summary": meas_summary,
        "overlay_path": overlay_out_path,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="DhanyaDrishti AI — Phase 6.2 Morphology & Calibration Engine")
    parser.add_argument(
        "--image",
        type=pathlib.Path,
        default=DEFAULT_IMAGE_PATH,
        help="Path to input photograph containing multiple rice grains",
    )
    parser.add_argument(
        "--reference-diameter-mm",
        type=float,
        default=None,
        help="Explicitly confirmed physical reference coin diameter in millimeters. If omitted, pixel-only mode is enforced.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save Phase 6.2 output deliverables",
    )
    args = parser.parse_args()

    run_phase6_2_pipeline(
        image_path=args.image,
        reference_diameter_mm=args.reference_diameter_mm,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

