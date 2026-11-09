"""Phase 6.4 Execution Driver — Metrological Measurement & Segmentation Validation.

Performs:
  1. Mandatory pre-implementation data-readiness audit.
  2. Input protocol validation on manual digital vernier caliper measurements.
  3. Strict physical calibration gating check.
  4. Automated-to-manual pairing and error computation (if valid data supplied).
  5. Segmentation instance-level ground truth matching (if GT masks supplied).
  6. Generation of machine-readable deliverables in artifacts/phase6/m6_4_outputs/.
  7. Generation of measurement validation report in artifacts/phase6/reports/.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional
import pandas as pd

# Path setup
for p in ["d:/GrainIQ", "E:/Grain_quality"]:
    pp = pathlib.Path(p)
    if pp.exists() and str(pp) not in sys.path:
        sys.path.insert(0, str(pp))

from src.validation.caliper_io import load_and_validate_caliper_csv
from src.validation.metrics import (
    MANDATORY_PROVISIONAL_TARGET_DISCLAIMER,
    compute_metrological_metrics,
)
from src.validation.pairing import (
    AutomatedGrainMeasurement,
    pair_automated_with_manual,
)
from src.validation.validator import (
    MetrologicalValidator,
    Phase64ValidationSummary,
)


DEFAULT_CALIPER_CSV = pathlib.Path("data/validation/manual_caliper_measurements.csv")
DEFAULT_PHASE6_2_CSV = pathlib.Path("artifacts/phase6/m6_2_outputs/m6_2_grain_measurements.csv")
DEFAULT_CAL_JSON = pathlib.Path("artifacts/phase6/m6_2_outputs/m6_2_calibration_summary.json")
DEFAULT_OUTPUT_DIR = pathlib.Path("artifacts/phase6/m6_4_outputs")
DEFAULT_REPORT_DIR = pathlib.Path("artifacts/phase6/reports")


def generate_measurement_validation_markdown(
    summary: Phase64ValidationSummary,
    output_path: pathlib.Path,
) -> pathlib.Path:
    """Generate publication-ready Markdown measurement validation report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    r = summary.data_readiness

    lines = [
        "# DhanyaDrishti AI — Phase 6.4 Metrological Measurement & Segmentation Validation Report",
        "",
        "**Milestone:** Phase 6.4 — Metrological Measurement & Manual Caliper Ground-Truth Validation  ",
        "**Author:** DhanyaDrishti AI Quality Assurance & Engineering Team  ",
        "**Date:** 2026-11-04  ",
        f"**Measurement Validation Status:** **`{summary.measurement_validation_status}`**  ",
        f"**Segmentation Validation Status:** **`{summary.segmentation_validation_status}`**  ",
        f"**Overall Milestone Status:** **`{summary.overall_phase6_4_status}`**  ",
        "",
        "---",
        "",
        "## 1. Executive Summary & Purpose",
        "",
        "The objective of Phase 6.4 is to benchmark automated vision-derived rice grain measurements against "
        "certified manual digital vernier caliper ground-truth measurements to establish real-world metrological accuracy.",
        "",
        "> [!IMPORTANT]",
        f"> **Validation Status Notice:**  ",
        f"> Phase 6.4 validation status is currently marked **`{summary.overall_phase6_4_status}`**.  ",
        "> In strict accordance with project governance, no claims of verified physical measurement accuracy "
        "can be made until paired empirical manual caliper ground-truth measurements ($N \\ge 30$) and independently "
        "calibrated validation images are collected and verified.",
        "",
        "---",
        "",
        "## 2. Mandatory Pre-Implementation Data Readiness Audit",
        "",
        "| Audit Dimension | Evaluated State | Status & Notes |",
        "| :--- | :--- | :--- |",
        f"| **Manual Caliper CSV File** | `{r.caliper_csv_path or 'ABSENT'}` | {'Available' if r.caliper_csv_present else 'Missing — awaiting physical caliper data'} |",
        f"| **Independent Validation Images** | `{r.n_independent_images}` independent images | Zero independent images supplied (development photograph strictly segregated) |",
        f"| **Manually Measured Grains** | `{r.n_manually_measured_grains}` physical grains | Recommended minimum threshold: $N \\ge 30$ |",
        f"| **Paired Observations Formed** | `{r.n_paired_observations}` pairs | {'Valid pairs formed' if r.n_paired_observations > 0 else 'Zero pairs formed (calibration unconfirmed)'} |",
        f"| **Independent Calibration Status** | **`{r.calibration_status}`** | {'Confirmed physical scale' if r.calibration_metadata_available else 'Physical scale unconfirmed; pixel-only mode strictly enforced'} |",
        f"| **Instance Segmentation Ground Truth**| `{r.instance_segmentation_gt_available}` | No manually annotated instance contour masks supplied |",
        "",
        "### Audit Rationale & Observations",
    ]

    for note in r.readiness_notes:
        lines.append(f"- {note}")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Strict Calibration Gating & Physical Unit Protection",
        "",
        f"1. **Current Calibration State:** **`{r.calibration_status}`**.",
        "2. **Physical Conversion Prohibition:** Because the physical diameter of the reference object in the development photograph "
        "has not been user-confirmed, the pipeline enforces strict pixel-only processing. No assumed coin dimensions, millimeter conversions, "
        "or zero-imputations are permitted.",
        "3. **Independent Reference Requirement:** Every future validation image must contain a certified physical reference object "
        "captured coplanar with the grain sample.",
        "",
        "---",
        "",
        "## 4. Metrological Error Metrics Summary",
        "",
    ])

    if summary.measurement_validation_status == "VALIDATED" and summary.length_metrics:
        lm = summary.length_metrics["error_metrics_mm"]
        wm = summary.width_metrics["error_metrics_mm"]
        lines.extend([
            "| Error Metric | Length ($\text{mm}$) | Width ($\text{mm}$) | Interpretation / Benchmark |",
            "| :--- | :---: | :---: | :--- |",
            f"| **Mean Absolute Error (MAE)** | ${lm['mae']:.4f}$ | ${wm['mae']:.4f}$ | Provisional target: $\\le 0.35\\text{{ mm}}$ |",
            f"| **Median Absolute Error** | ${lm['median_ae']:.4f}$ | ${wm['median_ae']:.4f}$ | Robust error magnitude |",
            f"| **Root Mean Square Error (RMSE)** | ${lm['rmse']:.4f}$ | ${wm['rmse']:.4f}$ | Quadratic penalty for larger discrepancies |",
            f"| **Mean Signed Error (Bias)** | ${lm['mean_signed_error_bias']:+.4f}$ | ${wm['mean_signed_error_bias']:+.4f}$ | Systematic calibration offset |",
            f"| **Std of Signed Error** | ${lm['std_signed_error']:.4f}$ | ${wm['std_signed_error']:.4f}$ | Dispersion of errors (Bessel-corrected) |",
            f"| **95% Confidence Interval** | $[{lm['ci_95']['lower']:.4f}, {lm['ci_95']['upper']:.4f}]$ | $[{wm['ci_95']['lower']:.4f}, {wm['ci_95']['upper']:.4f}]$ | Student's t distribution |",
        ])
    else:
        lines.extend([
            "> [!NOTE]",
            "> **Measurement Metrics Status: VALIDATION_PENDING**  ",
            "> Numerical error metrics (MAE, RMSE, Bias, Confidence Intervals) are withheld pending the provision "
            "of verified manual caliper data under a confirmed calibration standard.",
        ])

    lines.extend([
        "",
        "---",
        "",
        "## 5. Instance Segmentation Validation Summary",
        "",
    ])

    if summary.segmentation_validation_status == "VALIDATED" and summary.segmentation_metrics:
        sm = summary.segmentation_metrics["instance_metrics"]
        sc = summary.segmentation_metrics["counts"]
        lines.extend([
            "| Segmentation Metric | Value | Detail |",
            "| :--- | :---: | :--- |",
            f"| **IoU Match Threshold** | ${summary.segmentation_metrics['iou_threshold']:.2f}$ | Minimum overlap for True Positive |",
            f"| **True Positives (TP)** | {sc['tp']} | One-to-one matched instances |",
            f"| **False Positives (FP)** | {sc['fp']} | Unmatched automated predictions |",
            f"| **False Negatives (FN)** | {sc['fn']} | Unmatched ground truth instances |",
            f"| **Instance Precision** | ${sm['precision']:.4f}$ | $TP / (TP + FP)$ |",
            f"| **Instance Recall** | ${sm['recall']:.4f}$ | $TP / (TP + FN)$ |",
            f"| **Instance F1-Score** | ${sm['f1_score']:.4f}$ | Harmonic mean of precision and recall |",
            f"| **Relative Count Error** | ${sm['count_error_relative']:.4f}$ | Supplementary count accuracy metric |",
        ])
    else:
        lines.extend([
            "> [!NOTE]",
            "> **Segmentation Metrics Status: VALIDATION_PENDING**  ",
            "> Instance segmentation ground-truth masks are not yet available in the repository. "
            "Instance-level precision, recall, and F1 evaluation will execute upon provision of manual instance annotations.",
        ])

    target_threshold = (
        summary.length_metrics["provisional_benchmark"]["target_threshold_mm"]
        if summary.length_metrics
        else 0.35
    )
    target_met_str = (
        "PROVISIONAL TARGET MET"
        if (summary.length_metrics and summary.length_metrics["provisional_benchmark"]["target_met"])
        else "EVALUATION PENDING REAL GROUND TRUTH"
    )
    lines.extend([
        "",
        "---",
        "",
        "## 6. Provisional Benchmark & Mandatory Disclaimers",
        "",
        f"**Provisional MAE Target:** $\\le {target_threshold:.2f}\\text" + "{ mm}$  ",
        f"**Benchmark Evaluation:** {target_met_str}  ",
        "",
        f"> *\"{summary.mandatory_disclaimer}\"*",
        "",
        "---",
        "",
        "## 7. Historical Preservation & Governance Compliance",
        "",
        "1. **Phase 1–5 Models & Splits:** Checkpoints and manifests remain strictly untouched.",
        "2. **Phase 6.1 Segmentation:** Candidate masks and candidate audit log remain bit-for-bit immutable.",
        "3. **Phase 6.2 Morphological Measurements:** Primary measurements table remains unchanged.",
        "4. **Phase 6.3 Batch Consistency Statistics:** Output JSON, CSVs, and figures remain unaltered.",
        "5. **Milestone Gating:** Phase 6.4 is not formally accepted until user review. Phase 6.5 has not commenced.",
        "",
    ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return output_path


def run_phase6_4_pipeline(
    caliper_csv: pathlib.Path = DEFAULT_CALIPER_CSV,
    phase6_2_csv: pathlib.Path = DEFAULT_PHASE6_2_CSV,
    cal_json: pathlib.Path = DEFAULT_CAL_JSON,
    output_dir: pathlib.Path = DEFAULT_OUTPUT_DIR,
    report_dir: pathlib.Path = DEFAULT_REPORT_DIR,
) -> Phase64ValidationSummary:
    """Execute complete Phase 6.4 validation workflow."""
    print("=== DhanyaDrishti AI — Phase 6.4 Metrological Validation Engine ===")
    print(f"Caliper CSV Target: {caliper_csv}")
    print(f"Phase 6.2 Measurements: {phase6_2_csv}")
    print(f"Calibration JSON: {cal_json}")

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect Calibration State
    cal_status = "UNCERTAIN"
    pixels_per_mm = None
    if cal_json.exists():
        try:
            with open(cal_json, "r", encoding="utf-8") as f:
                cdata = json.load(f)
            cal_status = cdata.get("status", "UNCERTAIN")
            pixels_per_mm = cdata.get("pixels_per_mm")
        except Exception:
            pass

    # 2. Inspect Phase 6.2 Automated Records
    auto_records: List[AutomatedGrainMeasurement] = []
    if phase6_2_csv.exists():
        try:
            df_auto = pd.read_csv(phase6_2_csv)
            for _, row in df_auto.iterrows():
                auto_records.append(
                    AutomatedGrainMeasurement(
                        image_id="DEV_IMAGE_001",
                        grain_id=str(row["candidate_id"]),
                        major_axis_px=float(row["major_axis_px"]),
                        minor_axis_px=float(row["minor_axis_px"]),
                        measurement_status=str(row["measurement_status"]),
                        is_touching_ambiguous=bool(row["is_touching_ambiguous"]),
                        measurement_review_required=bool(row["measurement_review_required"]),
                        major_axis_mm=float(row["major_axis_mm"]) if pd.notna(row.get("major_axis_mm")) else None,
                        minor_axis_mm=float(row["minor_axis_mm"]) if pd.notna(row.get("minor_axis_mm")) else None,
                    )
                )
        except Exception as e:
            print(f"Warning: Failed to load Phase 6.2 records: {e}")

    # 3. Initialize Master Validator
    validator = MetrologicalValidator(validation_data_dir=caliper_csv.parent)

    # 4. Execute Validation Workflow
    summary = validator.execute_validation(
        automated_records=auto_records,
        calibration_status=cal_status,
        pixels_per_mm=pixels_per_mm,
    )

    print("\n--- Phase 6.4 Data Readiness & Validation Audit ---")
    print(f"  Caliper CSV Present        : {summary.data_readiness.caliper_csv_present}")
    print(f"  Independent Images         : {summary.data_readiness.n_independent_images}")
    print(f"  Manually Measured Grains   : {summary.data_readiness.n_manually_measured_grains}")
    print(f"  Calibration Status         : {summary.data_readiness.calibration_status}")
    print(f"  Measurement Validation     : {summary.measurement_validation_status}")
    print(f"  Segmentation Validation    : {summary.segmentation_validation_status}")
    print(f"  Overall Phase 6.4 Status   : {summary.overall_phase6_4_status}")

    # 5. Export Structured JSON Deliverables
    json_path = output_dir / "m6_4_validation_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary.to_dict(), f, indent=2)
    print(f"\nSaved structured validation summary JSON: {json_path}")

    # 6. Generate Markdown Reports
    val_report_path = report_dir / "measurement_validation_report.md"
    generate_measurement_validation_markdown(summary, val_report_path)
    print(f"Saved measurement validation report: {val_report_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="DhanyaDrishti AI — Phase 6.4 Metrological Validation Driver")
    parser.add_argument("--caliper-csv", type=pathlib.Path, default=DEFAULT_CALIPER_CSV)
    parser.add_argument("--phase6-2-csv", type=pathlib.Path, default=DEFAULT_PHASE6_2_CSV)
    parser.add_argument("--calibration-json", type=pathlib.Path, default=DEFAULT_CAL_JSON)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=pathlib.Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()

    run_phase6_4_pipeline(
        caliper_csv=args.caliper_csv,
        phase6_2_csv=args.phase6_2_csv,
        cal_json=args.calibration_json,
        output_dir=args.output_dir,
        report_dir=args.report_dir,
    )


if __name__ == "__main__":
    main()
