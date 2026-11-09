"""Phase 6.3 Execution Driver — Batch Length Consistency Analysis & Distribution Visualizations.

Consumes Phase 6.2 authoritative measurements:
  artifacts/phase6/m6_2_outputs/m6_2_grain_measurements.csv
  artifacts/phase6/m6_2_outputs/m6_2_calibration_summary.json
  artifacts/phase6/m6_2_outputs/m6_2_measurement_summary.json

Enforces:
  - Bessel-corrected sample statistics (ddof=1).
  - Outliers flagged at +/-2.5 sigma (labelled as 'morphological outliers for review', never defects).
  - Strict pixel-only mode (calibration_status=UNCERTAIN, physical dimensions withheld).
  - Transparent candidate review handling (GRAIN_037 included by default with warning).

Generates Phase 6.3 deliverables in artifacts/phase6/m6_3_outputs/:
  1. m6_3_batch_statistics.json
  2. m6_3_batch_statistics.csv
  3. m6_3_grain_review_flags.csv
  4. m6_3_length_distribution.png
  5. m6_3_length_width_scatter.png
  6. m6_3_length_boxplot.png
  7. m6_3_population_comparison.png
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List
import pandas as pd

# Path setup
for p in ["d:/GrainIQ", "E:/Grain_quality"]:
    pp = pathlib.Path(p)
    if pp.exists() and str(pp) not in sys.path:
        sys.path.insert(0, str(pp))

from src.statistics.batch_stats import (
    BatchLengthStatistics,
    BatchLengthStatsEngine,
    GrainLengthRecord,
)
from src.visualization.distribution_plotter import DistributionPlotter


DEFAULT_CSV_PATH = pathlib.Path("d:/GrainIQ/artifacts/phase6/m6_2_outputs/m6_2_grain_measurements.csv")
DEFAULT_CAL_JSON_PATH = pathlib.Path("d:/GrainIQ/artifacts/phase6/m6_2_outputs/m6_2_calibration_summary.json")
DEFAULT_OUTPUT_DIR = pathlib.Path("d:/GrainIQ/artifacts/phase6/m6_3_outputs")


def load_phase6_2_records(csv_path: pathlib.Path) -> List[GrainLengthRecord]:
    """Load and validate records from Phase 6.2 measurement CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Phase 6.2 CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if len(df) == 0:
        raise ValueError(f"Phase 6.2 CSV is empty: {csv_path}")

    records: List[GrainLengthRecord] = []
    for _, row in df.iterrows():
        rec = GrainLengthRecord(
            candidate_id=str(row["candidate_id"]),
            major_axis_px=float(row["major_axis_px"]),
            minor_axis_px=float(row["minor_axis_px"]),
            aspect_ratio=float(row["aspect_ratio"]),
            area_px=float(row["area_px"]),
            circularity=float(row["circularity"]),
            solidity=float(row["solidity"]),
            measurement_status=str(row["measurement_status"]),
            is_touching_ambiguous=bool(row["is_touching_ambiguous"]),
            measurement_review_required=bool(row["measurement_review_required"]),
            calibration_status=str(row["calibration_status"]),
            physical_units_available=bool(row["physical_units_available"]),
        )
        records.append(rec)
    return records


def build_batch_statistics_dataframe(
    stats_a: BatchLengthStatistics,
    stats_b: BatchLengthStatistics,
) -> pd.DataFrame:
    """Create structured 2-row batch statistics DataFrame comparing Populations A & B."""
    lower_bound_a = stats_a.mean_px - stats_a.outlier_sigma_threshold * stats_a.std_px
    upper_bound_a = stats_a.mean_px + stats_a.outlier_sigma_threshold * stats_a.std_px

    lower_bound_b = stats_b.mean_px - stats_b.outlier_sigma_threshold * stats_b.std_px
    upper_bound_b = stats_b.mean_px + stats_b.outlier_sigma_threshold * stats_b.std_px

    rows = [
        {
            "population_id": "Population_A",
            "population_label": "Population A (All 46 accepted grains)",
            "sample_count_n": stats_a.n_included_in_stats,
            "unit": "px",
            "mean_px": round(stats_a.mean_px, 4),
            "median_px": round(stats_a.median_px, 4),
            "sample_std_px": round(stats_a.std_px, 4),
            "cv_percent": round(stats_a.cv_percent, 4),
            "min_px": round(stats_a.min_px, 4),
            "max_px": round(stats_a.max_px, 4),
            "range_px": round(stats_a.range_px, 4),
            "q1_px": round(stats_a.q1_px, 4),
            "q3_px": round(stats_a.q3_px, 4),
            "iqr_px": round(stats_a.iqr_px, 4),
            "p5_px": round(stats_a.p5_px, 4),
            "p95_px": round(stats_a.p95_px, 4),
            "outlier_threshold_sigma": stats_a.outlier_sigma_threshold,
            "outlier_lower_bound_px": round(lower_bound_a, 4),
            "outlier_upper_bound_px": round(upper_bound_a, 4),
            "n_outliers": stats_a.n_outliers,
            "outlier_candidate_ids": ";".join(stats_a.outlier_candidate_ids),
            "calibration_status": stats_a.calibration_status,
            "physical_units_available": stats_a.physical_units_available,
            "notes": "Primary sample including all Phase 6.1 accepted grains.",
        },
        {
            "population_id": "Population_B",
            "population_label": "Population B (45 grains, excl. GRAIN_037)",
            "sample_count_n": stats_b.n_included_in_stats,
            "unit": "px",
            "mean_px": round(stats_b.mean_px, 4),
            "median_px": round(stats_b.median_px, 4),
            "sample_std_px": round(stats_b.std_px, 4),
            "cv_percent": round(stats_b.cv_percent, 4),
            "min_px": round(stats_b.min_px, 4),
            "max_px": round(stats_b.max_px, 4),
            "range_px": round(stats_b.range_px, 4),
            "q1_px": round(stats_b.q1_px, 4),
            "q3_px": round(stats_b.q3_px, 4),
            "iqr_px": round(stats_b.iqr_px, 4),
            "p5_px": round(stats_b.p5_px, 4),
            "p95_px": round(stats_b.p95_px, 4),
            "outlier_threshold_sigma": stats_b.outlier_sigma_threshold,
            "outlier_lower_bound_px": round(lower_bound_b, 4),
            "outlier_upper_bound_px": round(upper_bound_b, 4),
            "n_outliers": stats_b.n_outliers,
            "outlier_candidate_ids": ";".join(stats_b.outlier_candidate_ids),
            "calibration_status": stats_b.calibration_status,
            "physical_units_available": stats_b.physical_units_available,
            "notes": "Sensitivity subset excluding touching-ambiguous GRAIN_037.",
        },
    ]
    return pd.DataFrame(rows)


def build_grain_review_flags_dataframe(
    records: List[GrainLengthRecord],
    stats: BatchLengthStatistics,
) -> pd.DataFrame:
    """Create 46-row review flags DataFrame distinguishing statistical and segmentation flags."""
    outlier_set = set(stats.outlier_candidate_ids)
    upper_bound = stats.mean_px + stats.outlier_sigma_threshold * stats.std_px

    rows = []
    for r in records:
        is_stat_outlier = r.candidate_id in outlier_set
        is_touching_amb = r.is_touching_ambiguous
        is_review_req = r.measurement_review_required

        # Formulate clear, non-defective review reason
        reasons = []
        if is_stat_outlier:
            reasons.append(
                f"Statistical length outlier (> +{stats.outlier_sigma_threshold} sigma; "
                f"{r.major_axis_px:.2f} px vs upper bound {upper_bound:.2f} px); "
                f"flagged for manual caliper review in Phase 6.4 (not classified as defective)"
            )
        if is_touching_amb:
            reasons.append(
                "Phase 6.1 touching-ambiguous segmentation contact; "
                "flagged for manual caliper verification in Phase 6.4"
            )
        if is_review_req and not is_touching_amb:
            reasons.append("Measurement review required by upstream pipeline")

        review_reason = "; ".join(reasons) if reasons else "None (within normal distribution and segmentation boundaries)"

        rows.append(
            {
                "candidate_id": r.candidate_id,
                "major_axis_px": round(r.major_axis_px, 4),
                "minor_axis_px": round(r.minor_axis_px, 4),
                "aspect_ratio": round(r.aspect_ratio, 4),
                "measurement_status": r.measurement_status,
                "is_touching_ambiguous": is_touching_amb,
                "measurement_review_required": is_review_req,
                "is_statistical_outlier": is_stat_outlier,
                "review_reason": review_reason,
            }
        )
    return pd.DataFrame(rows)


def run_phase6_3_pipeline(
    csv_path: pathlib.Path = DEFAULT_CSV_PATH,
    cal_json_path: pathlib.Path = DEFAULT_CAL_JSON_PATH,
    output_dir: pathlib.Path = DEFAULT_OUTPUT_DIR,
) -> Dict[str, Any]:
    """Execute complete Phase 6.3 batch length consistency analysis and visualization pipeline."""
    print("=== DhanyaDrishti AI — Phase 6.3 Batch Length Consistency Engine ===")
    print(f"Input CSV: {csv_path}")
    print(f"Output Directory: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Phase 6.2 Records
    records = load_phase6_2_records(csv_path)
    n_total = len(records)
    n_measured = sum(1 for r in records if r.measurement_status == "MEASURED")
    n_review = sum(1 for r in records if r.measurement_review_required)
    print(f"Loaded {n_total} records: {n_measured} MEASURED, {n_review} REVIEW_REQUIRED")

    # 2. Strict Calibration Gating Verification
    if cal_json_path.exists():
        with open(cal_json_path, "r", encoding="utf-8") as f:
            cal_meta = json.load(f)
        cal_status = cal_meta.get("status", "UNCERTAIN")
        phys_avail = cal_meta.get("physical_units_available", False)
    else:
        cal_status = records[0].calibration_status
        phys_avail = records[0].physical_units_available

    print(f"Calibration Status: {cal_status} | Physical Units Available: {phys_avail}")
    if phys_avail or cal_status == "VALID":
        print("Note: Valid calibration detected.")
    else:
        print("Enforcing strict PIXEL-ONLY mode. Physical dimensions are withheld.")

    # 3. Compute Batch Length Statistics (All 46 accepted grains, including GRAIN_037)
    engine = BatchLengthStatsEngine()
    stats_all = engine.compute(records, include_review_grains=True)

    # Also compute comparison excluding REVIEW_REQUIRED grains (Population B)
    stats_measured_only = engine.compute(records, include_review_grains=False)

    print("\n--- Batch Length Statistics Summary (N=46, Pixel Units) ---")
    print(f"  Sample Size (N)   : {stats_all.n_included_in_stats}")
    print(f"  Mean Length (mean): {stats_all.mean_px:.2f} px")
    print(f"  Median Length (M) : {stats_all.median_px:.2f} px")
    print(f"  Std Dev (s, ddof=1): {stats_all.std_px:.2f} px")
    print(f"  CV%               : {stats_all.cv_percent:.2f}%")
    print(f"  Min / Max         : [{stats_all.min_px:.2f}, {stats_all.max_px:.2f}] px")
    print(f"  Range             : {stats_all.range_px:.2f} px")
    print(f"  IQR (Q3 - Q1)     : {stats_all.iqr_px:.2f} px  [{stats_all.q1_px:.2f} to {stats_all.q3_px:.2f}]")
    print(f"  P5 / P95          : [{stats_all.p5_px:.2f}, {stats_all.p95_px:.2f}] px")
    print(f"  Outliers (>2.5s)  : {stats_all.n_outliers} -> {stats_all.outlier_candidate_ids}")

    print("\n--- Sensitivity Comparison: Excluding REVIEW_REQUIRED (N=45) ---")
    print(f"  Mean (N=45)       : {stats_measured_only.mean_px:.2f} px (diff: {stats_all.mean_px - stats_measured_only.mean_px:+.2f} px)")
    print(f"  Median (N=45)     : {stats_measured_only.median_px:.2f} px")
    print(f"  Std Dev (N=45)    : {stats_measured_only.std_px:.2f} px")
    print(f"  CV% (N=45)        : {stats_measured_only.cv_percent:.2f}%")

    # 4. Generate Structured JSON Deliverable
    json_deliverable = {
        "milestone": "6.3",
        "title": "Batch Length Consistency Analysis & Distribution Visualizations",
        "measurement_definition": {
            "primary_length_metric": "major_axis_px (minimum-area bounding rectangle length via cv2.minAreaRect)",
            "primary_width_metric": "minor_axis_px (minimum-area bounding rectangle width via cv2.minAreaRect)",
            "unit": "px",
            "calibration_status": cal_status,
            "physical_units_available": phys_avail,
            "physical_conversion_disclaimer": "Physical units are withheld because calibration is UNCERTAIN (user reference diameter unconfirmed).",
        },
        "all_accepted_grains_statistics": stats_all.to_dict(),
        "measured_only_sensitivity_statistics": stats_measured_only.to_dict(),
        "review_required_grain_audit": {
            "candidate_id": "GRAIN_037",
            "major_axis_px": 54.45,
            "minor_axis_px": 15.56,
            "aspect_ratio": 3.50,
            "is_touching_ambiguous": True,
            "measurement_review_required": True,
            "handling": "Included transparently in primary batch statistics. Genuinely measured, but flagged for visual review in Phase 6.4.",
        },
        "outlier_policy": {
            "sigma_threshold": 2.5,
            "classification_label": "morphological outlier for review",
            "commercial_quality_disclaimer": "Atypical grains are NOT classified as defective or broken. Commercial quality grading is explicitly out of scope.",
        },
        "mandatory_disclaimer": (
            "This system reports image-derived morphological measurements and within-batch consistency. "
            "It does not provide certified commercial rice grades or determine moisture, aroma, "
            "cooking quality, nutritional value or chemical safety."
        ),
    }

    json_path = output_dir / "m6_3_batch_statistics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_deliverable, f, indent=2)
    print(f"\nSaved structured batch statistics JSON: {json_path}")

    # 5. Generate Batch Statistics CSV (Population A vs Population B)
    df_batch_stats = build_batch_statistics_dataframe(stats_all, stats_measured_only)
    csv_batch_stats_path = output_dir / "m6_3_batch_statistics.csv"
    df_batch_stats.to_csv(csv_batch_stats_path, index=False)
    print(f"Saved batch statistics CSV: {csv_batch_stats_path}")

    # 6. Generate Grain Review Flags CSV (All 46 candidates)
    df_review_flags = build_grain_review_flags_dataframe(records, stats_all)
    csv_review_flags_path = output_dir / "m6_3_grain_review_flags.csv"
    df_review_flags.to_csv(csv_review_flags_path, index=False)
    print(f"Saved grain review flags CSV: {csv_review_flags_path}")

    # 7. Generate Distribution Visualizations
    plotter = DistributionPlotter()

    p_hist = plotter.plot_length_histogram(
        stats=stats_all,
        records=records,
        output_path=output_dir / "m6_3_length_distribution.png",
    )
    print(f"Saved length distribution histogram: {p_hist}")

    p_scatter = plotter.plot_length_width_scatter(
        stats=stats_all,
        records=records,
        output_path=output_dir / "m6_3_length_width_scatter.png",
    )
    print(f"Saved length vs. width scatter diagram: {p_scatter}")

    p_box = plotter.plot_length_boxplot(
        stats=stats_all,
        records=records,
        output_path=output_dir / "m6_3_length_boxplot.png",
    )
    print(f"Saved length box plot: {p_box}")

    p_comp = plotter.plot_population_comparison(
        stats_a=stats_all,
        stats_b=stats_measured_only,
        output_path=output_dir / "m6_3_population_comparison.png",
    )
    print(f"Saved population comparison plot: {p_comp}")

    print("\n=== Phase 6.3 Completed Successfully ===")
    return {
        "stats_all": stats_all,
        "stats_measured": stats_measured_only,
        "json_path": json_path,
        "batch_stats_csv_path": csv_batch_stats_path,
        "review_flags_csv_path": csv_review_flags_path,
        "hist_path": p_hist,
        "scatter_path": p_scatter,
        "box_path": p_box,
        "comparison_path": p_comp,
    }


def main():
    parser = argparse.ArgumentParser(description="DhanyaDrishti AI — Phase 6.3 Batch Length Consistency Engine")
    parser.add_argument(
        "--csv",
        type=pathlib.Path,
        default=DEFAULT_CSV_PATH,
        help="Path to Phase 6.2 grain measurements CSV",
    )
    parser.add_argument(
        "--calibration-json",
        type=pathlib.Path,
        default=DEFAULT_CAL_JSON_PATH,
        help="Path to Phase 6.2 calibration summary JSON",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save Phase 6.3 deliverables",
    )
    args = parser.parse_args()

    run_phase6_3_pipeline(
        csv_path=args.csv,
        cal_json_path=args.calibration_json,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
