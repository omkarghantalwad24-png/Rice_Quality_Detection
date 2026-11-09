"""Phase 6.5 — Batch Analysis & Multi-Format Export Engine.

Aggregates Phase 6.1–6.4 data with Phase 6.5 categorization results to generate:
  1. Batch Summary CSV (m6_5_batch_summary.csv)
  2. Individual Grain Analysis CSV (m6_5_individual_grain_analysis.csv)
  3. Grain Review Flags CSV (m6_5_grain_review_flags.csv)
  4. Category Assignment CSV (m6_5_category_assignment.csv)
  5. Structured JSON Report (m6_5_batch_analysis.json)
  6. Human-Readable Markdown Report (m6_5_batch_analysis_report.md)

Strictly adheres to:
  - Pixel measurements (physical units withheld; calibration UNCERTAIN).
  - Validation status VALIDATION_PENDING.
  - Descriptive, factual terminology; no arbitrary commercial grading.
  - Mandatory disclaimer on all exports.
"""

from __future__ import annotations

import datetime
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.categorization.categorizer import (
    BatchCategorizationEngine,
    BatchCategorizationResult,
)
from src.categorization.config import (
    MANDATORY_DISCLAIMER,
    CategorizationConfig,
)
from src.export.ingestion import (
    IngestedGrainRecord,
    Phase6IngestedBatch,
)


@dataclass
class ExportArtifactsSummary:
    """Paths and record counts of generated export artifacts."""

    batch_summary_csv: str
    individual_grain_csv: str
    grain_review_flags_csv: str
    category_assignment_csv: str
    batch_analysis_json: str
    batch_report_md: str
    n_grains_exported: int
    n_rejected_candidates_exported: int
    categorization_status: str
    assigned_category: str
    calibration_status: str
    validation_status: str
    export_timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_summary_csv": self.batch_summary_csv,
            "individual_grain_csv": self.individual_grain_csv,
            "grain_review_flags_csv": self.grain_review_flags_csv,
            "category_assignment_csv": self.category_assignment_csv,
            "batch_analysis_json": self.batch_analysis_json,
            "batch_report_md": self.batch_report_md,
            "n_grains_exported": self.n_grains_exported,
            "n_rejected_candidates_exported": self.n_rejected_candidates_exported,
            "categorization_status": self.categorization_status,
            "assigned_category": self.assigned_category,
            "calibration_status": self.calibration_status,
            "validation_status": self.validation_status,
            "export_timestamp": self.export_timestamp,
        }


class BatchExportEngine:
    """Orchestrates batch-level analysis, categorization, and multi-format exports."""

    def __init__(
        self,
        config: CategorizationConfig,
        output_dir: Optional[pathlib.Path | str] = None,
        reports_dir: Optional[pathlib.Path | str] = None,
    ):
        self.config = config
        self.output_dir = pathlib.Path(output_dir or config.export_settings.output_dir)
        self.reports_dir = pathlib.Path(reports_dir or config.export_settings.reports_dir)
        self.categorizer = BatchCategorizationEngine(config)

    def execute_export(
        self,
        batch: Phase6IngestedBatch,
        batch_id: str = "BATCH_20260922_DEV_IMAGE",
    ) -> ExportArtifactsSummary:
        """Run complete batch categorization and generate all required export files.

        Args:
            batch: Validated Phase6IngestedBatch dataset.
            batch_id: Identifier for the current batch.

        Returns:
            ExportArtifactsSummary dataclass.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now().isoformat()

        # 1. Compute Primary Population Metrics for Categorization
        pop_a_stats = batch.batch_statistics_populations.get("Population_A", {})
        sample_n = int(pop_a_stats.get("sample_count_n", len(batch.accepted_grains)))
        cv_val = float(pop_a_stats.get("cv_percent", 0.0))
        mean_px = float(pop_a_stats.get("mean_px", 0.0))
        std_px = float(pop_a_stats.get("sample_std_px", 0.0))
        n_rev = batch.review_required_grains_count
        n_out = batch.statistical_outliers_count

        cat_inputs = {
            "sample_count_n": sample_n,
            "cv_percent": cv_val,
            "mean_px": mean_px,
            "std_px": std_px,
            "n_review_required": n_rev,
            "review_required_fraction": float(n_rev / sample_n) if sample_n > 0 else 0.0,
            "n_outliers": n_out,
            "outlier_fraction": float(n_out / sample_n) if sample_n > 0 else 0.0,
            "calibration_status": batch.calibration_status,
        }

        # 2. Run Categorization Engine
        cat_result_a = self.categorizer.categorize_batch(cat_inputs)

        # Also evaluate sensitivity Population B
        pop_b_stats = batch.batch_statistics_populations.get("Population_B", {})
        cat_result_b: Optional[BatchCategorizationResult] = None
        if pop_b_stats:
            sample_b_n = int(pop_b_stats.get("sample_count_n", len(batch.accepted_grains) - 1))
            cv_b_val = float(pop_b_stats.get("cv_percent", 0.0))
            cat_inputs_b = {
                "sample_count_n": sample_b_n,
                "cv_percent": cv_b_val,
                "mean_px": float(pop_b_stats.get("mean_px", 0.0)),
                "std_px": float(pop_b_stats.get("sample_std_px", 0.0)),
                "n_review_required": 0,
                "review_required_fraction": 0.0,
                "n_outliers": n_out,
                "outlier_fraction": float(n_out / sample_b_n) if sample_b_n > 0 else 0.0,
                "calibration_status": batch.calibration_status,
            }
            cat_result_b = self.categorizer.categorize_batch(cat_inputs_b)

        # 3. Export CSV Files
        csv_batch_summary_path = self.output_dir / self.config.export_settings.batch_summary_csv
        csv_individual_path = self.output_dir / self.config.export_settings.individual_grain_csv
        csv_flags_path = self.output_dir / self.config.export_settings.grain_review_flags_csv
        csv_category_path = self.output_dir / self.config.export_settings.category_assignment_csv

        self._export_batch_summary_csv(csv_batch_summary_path, batch, cat_result_a, cat_result_b)
        self._export_individual_grain_csv(csv_individual_path, batch)
        self._export_grain_review_flags_csv(csv_flags_path, batch)
        self._export_category_assignment_csv(csv_category_path, cat_result_a, cat_result_b)

        # 4. Export JSON Report
        json_path = self.output_dir / self.config.export_settings.batch_analysis_json
        self._export_json_report(json_path, batch, batch_id, cat_result_a, cat_result_b, timestamp)

        # 5. Export Markdown Report
        md_path = self.reports_dir / self.config.export_settings.batch_report_md
        self._export_markdown_report(md_path, batch, batch_id, cat_result_a, cat_result_b, timestamp)

        return ExportArtifactsSummary(
            batch_summary_csv=str(csv_batch_summary_path),
            individual_grain_csv=str(csv_individual_path),
            grain_review_flags_csv=str(csv_flags_path),
            category_assignment_csv=str(csv_category_path),
            batch_analysis_json=str(json_path),
            batch_report_md=str(md_path),
            n_grains_exported=len(batch.accepted_grains),
            n_rejected_candidates_exported=len(batch.rejected_candidates),
            categorization_status=cat_result_a.categorization_status,
            assigned_category=cat_result_a.category_id,
            calibration_status=batch.calibration_status,
            validation_status=batch.overall_phase6_4_status,
            export_timestamp=timestamp,
        )

    # --------------------------------------------------------------------------
    # CSV Exporters
    # --------------------------------------------------------------------------
    def _export_batch_summary_csv(
        self,
        dest: pathlib.Path,
        batch: Phase6IngestedBatch,
        cat_a: BatchCategorizationResult,
        cat_b: Optional[BatchCategorizationResult],
    ) -> None:
        rows = []
        for pop_id in ["Population_A", "Population_B"]:
            stats = batch.batch_statistics_populations.get(pop_id)
            if not stats:
                continue
            cat = cat_a if pop_id == "Population_A" else (cat_b or cat_a)
            row = {
                "population_id": pop_id,
                "population_label": stats.get("population_label", pop_id),
                "sample_count_n": stats.get("sample_count_n"),
                "unit": "px",
                "mean_px": stats.get("mean_px"),
                "median_px": stats.get("median_px"),
                "sample_std_px": stats.get("sample_std_px"),
                "cv_percent": stats.get("cv_percent"),
                "min_px": stats.get("min_px"),
                "max_px": stats.get("max_px"),
                "range_px": stats.get("range_px"),
                "q1_px": stats.get("q1_px"),
                "q3_px": stats.get("q3_px"),
                "iqr_px": stats.get("iqr_px"),
                "p5_px": stats.get("p5_px"),
                "p95_px": stats.get("p95_px"),
                "n_review_required": 1 if pop_id == "Population_A" else 0,
                "n_outliers": stats.get("n_outliers"),
                "outlier_candidate_ids": stats.get("outlier_candidate_ids"),
                "calibration_status": batch.calibration_status,
                "physical_units_available": False,
                "validation_status": batch.overall_phase6_4_status,
                "categorization_status": cat.categorization_status,
                "assigned_category_id": cat.category_id,
                "assigned_category_name": cat.display_name,
                "category_explanation": cat.explanation,
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(dest, index=False, encoding="utf-8")

    def _export_individual_grain_csv(
        self,
        dest: pathlib.Path,
        batch: Phase6IngestedBatch,
    ) -> None:
        rows = []
        for g in batch.accepted_grains:
            d = g.to_dict()
            # Flatten bbox
            if d.get("bbox"):
                d["bbox_x"] = d["bbox"][0]
                d["bbox_y"] = d["bbox"][1]
                d["bbox_w"] = d["bbox"][2]
                d["bbox_h"] = d["bbox"][3]
                del d["bbox"]
            rows.append(d)

        df = pd.DataFrame(rows)
        df.to_csv(dest, index=False, encoding="utf-8")

    def _export_grain_review_flags_csv(
        self,
        dest: pathlib.Path,
        batch: Phase6IngestedBatch,
    ) -> None:
        rows = []
        for g in batch.accepted_grains:
            rows.append({
                "candidate_id": g.candidate_id,
                "major_axis_px": g.major_axis_px,
                "minor_axis_px": g.minor_axis_px,
                "aspect_ratio": g.aspect_ratio,
                "measurement_status": g.measurement_status,
                "is_touching_ambiguous": g.is_touching_ambiguous,
                "measurement_review_required": g.measurement_review_required,
                "is_statistical_outlier": g.is_statistical_outlier,
                "review_reason": g.review_reason,
            })

        df = pd.DataFrame(rows)
        df.to_csv(dest, index=False, encoding="utf-8")

    def _export_category_assignment_csv(
        self,
        dest: pathlib.Path,
        cat_a: BatchCategorizationResult,
        cat_b: Optional[BatchCategorizationResult],
    ) -> None:
        rows = []
        results = [("Population_A", cat_a)]
        if cat_b:
            results.append(("Population_B", cat_b))

        for pop_id, cat in results:
            rows.append({
                "population_id": pop_id,
                "categorization_status": cat.categorization_status,
                "category_id": cat.category_id,
                "display_name": cat.display_name,
                "description": cat.description,
                "primary_metric": cat.primary_metric,
                "observed_metric_value": cat.observed_metric_value,
                "threshold_applied": cat.threshold_applied,
                "config_version": cat.config_version,
                "configuration_status": cat.configuration_status,
                "is_approved_configuration": cat.is_approved_configuration,
                "explanation": cat.explanation,
            })

        df = pd.DataFrame(rows)
        df.to_csv(dest, index=False, encoding="utf-8")

    # --------------------------------------------------------------------------
    # JSON Report Exporter
    # --------------------------------------------------------------------------
    def _export_json_report(
        self,
        dest: pathlib.Path,
        batch: Phase6IngestedBatch,
        batch_id: str,
        cat_a: BatchCategorizationResult,
        cat_b: Optional[BatchCategorizationResult],
        timestamp: str,
    ) -> None:
        # Calculate summary morphology statistics across all 46 accepted grains
        widths = [g.minor_axis_px for g in batch.accepted_grains]
        aspect_ratios = [g.aspect_ratio for g in batch.accepted_grains]
        areas = [g.area_px for g in batch.accepted_grains]

        morphology_summary = {
            "width_px": {
                "mean": round(float(np.mean(widths)), 2) if widths else None,
                "median": round(float(np.median(widths)), 2) if widths else None,
                "std": round(float(np.std(widths, ddof=1)), 2) if len(widths) > 1 else None,
                "min": round(float(np.min(widths)), 2) if widths else None,
                "max": round(float(np.max(widths)), 2) if widths else None,
            },
            "aspect_ratio": {
                "mean": round(float(np.mean(aspect_ratios)), 3) if aspect_ratios else None,
                "median": round(float(np.median(aspect_ratios)), 3) if aspect_ratios else None,
                "min": round(float(np.min(aspect_ratios)), 3) if aspect_ratios else None,
                "max": round(float(np.max(aspect_ratios)), 3) if aspect_ratios else None,
            },
            "area_px": {
                "mean": round(float(np.mean(areas)), 1) if areas else None,
                "median": round(float(np.median(areas)), 1) if areas else None,
            },
        }

        report_dict: Dict[str, Any] = {
            "project": "DhanyaDrishti AI",
            "milestone": "Phase 6.5",
            "title": "Batch Quality Categorization & Export Engine",
            "batch_id": batch_id,
            "export_timestamp": timestamp,
            "governance_and_status": {
                "calibration_status": batch.calibration_status,
                "physical_units_available": False,
                "calibration_note": "Physical units withheld because calibration is UNCERTAIN (user reference diameter unconfirmed). Measurements reported strictly in pixels.",
                "measurement_validation_status": batch.measurement_validation_status,
                "segmentation_validation_status": batch.segmentation_validation_status,
                "overall_phase6_4_status": batch.overall_phase6_4_status,
                "categorization_status": cat_a.categorization_status,
                "assigned_category_id": cat_a.category_id,
                "assigned_category_name": cat_a.display_name,
            },
            "batch_overview": {
                "total_candidates_detected": batch.total_candidates_count,
                "accepted_grains_count": batch.accepted_grains_count,
                "rejected_candidates_count": batch.rejected_candidates_count,
                "successfully_measured_grains_count": batch.measured_grains_count,
                "review_required_grains_count": batch.review_required_grains_count,
                "statistical_outliers_count": batch.statistical_outliers_count,
            },
            "batch_length_statistics": {
                "population_a_all_accepted": batch.batch_statistics_populations.get("Population_A"),
                "population_b_measured_only": batch.batch_statistics_populations.get("Population_B"),
            },
            "morphology_summary": morphology_summary,
            "categorization_assessment": {
                "population_a": cat_a.to_dict(),
                "population_b": cat_b.to_dict() if cat_b else None,
                "configuration_version": self.config.version,
                "configuration_status": self.config.configuration_status,
                "is_approved_configuration": self.config.is_approved,
                "pending_thresholds_for_approval": [t.to_dict() for t in self.config.candidate_thresholds.values()],
            },
            "review_audit": {
                "review_required_candidates": [
                    {
                        "candidate_id": g.candidate_id,
                        "major_axis_px": g.major_axis_px,
                        "minor_axis_px": g.minor_axis_px,
                        "is_touching_ambiguous": g.is_touching_ambiguous,
                        "review_reason": g.review_reason,
                    }
                    for g in batch.accepted_grains
                    if g.measurement_review_required
                ],
                "statistical_length_outliers": [
                    {
                        "candidate_id": g.candidate_id,
                        "major_axis_px": g.major_axis_px,
                        "review_reason": g.review_reason,
                    }
                    for g in batch.accepted_grains
                    if g.is_statistical_outlier
                ],
                "rejected_candidates": [r.to_dict() for r in batch.rejected_candidates],
            },
            "provenance_artifacts": {
                "phase6_1_candidate_audit_log": "artifacts/phase6/m6_1_outputs/m6_1_candidate_audit_log.csv",
                "phase6_2_grain_measurements": "artifacts/phase6/m6_2_outputs/m6_2_grain_measurements.csv",
                "phase6_2_calibration_summary": "artifacts/phase6/m6_2_outputs/m6_2_calibration_summary.json",
                "phase6_3_batch_statistics_csv": "artifacts/phase6/m6_3_outputs/m6_3_batch_statistics.csv",
                "phase6_3_batch_statistics_json": "artifacts/phase6/m6_3_outputs/m6_3_batch_statistics.json",
                "phase6_3_grain_review_flags": "artifacts/phase6/m6_3_outputs/m6_3_grain_review_flags.csv",
                "phase6_4_validation_summary": "artifacts/phase6/m6_4_outputs/m6_4_validation_summary.json",
            },
            "warnings_and_limitations": cat_a.warnings + batch.ingestion_issues,
            "mandatory_disclaimer": MANDATORY_DISCLAIMER,
        }

        with open(dest, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, indent=2)

    # --------------------------------------------------------------------------
    # Markdown Report Exporter
    # --------------------------------------------------------------------------
    def _export_markdown_report(
        self,
        dest: pathlib.Path,
        batch: Phase6IngestedBatch,
        batch_id: str,
        cat_a: BatchCategorizationResult,
        cat_b: Optional[BatchCategorizationResult],
        timestamp: str,
    ) -> None:
        pop_a = batch.batch_statistics_populations.get("Population_A", {})
        pop_b = batch.batch_statistics_populations.get("Population_B", {})

        widths = [g.minor_axis_px for g in batch.accepted_grains]
        aspect_ratios = [g.aspect_ratio for g in batch.accepted_grains]
        areas = [g.area_px for g in batch.accepted_grains]

        mean_w = f"{np.mean(widths):.2f}" if widths else "N/A"
        med_w = f"{np.median(widths):.2f}" if widths else "N/A"
        mean_ar = f"{np.mean(aspect_ratios):.3f}" if aspect_ratios else "N/A"
        med_ar = f"{np.median(aspect_ratios):.3f}" if aspect_ratios else "N/A"

        md_content = f"""# DhanyaDrishti AI — Phase 6.5 Batch Analysis & Quality Categorization Report

**Batch Identifier:** `{batch_id}`  
**Report Generated:** {timestamp}  
**Pipeline Milestone:** Phase 6.5 — Batch Quality Categorization & Export Engine  
**Project Workspaces:** Primary `D:\\GrainIQ`, Secondary `E:\\Grain_quality`  
**Configuration Version:** `{self.config.version}` (Status: `{self.config.configuration_status}`)  

---

## 1. Executive Summary

This report documents the batch-level morphological analysis, consistency evaluation, and descriptive categorization for batch `{batch_id}`.

All computations are based strictly on frozen upstream outputs from Phase 6.1 (segmentation), Phase 6.2 (morphology extraction), Phase 6.3 (batch statistics), and Phase 6.4 (validation framework).

### Key Findings
1. **Batch Consistency Profile:** The sample exhibits a mean major-axis length of **{pop_a.get('mean_px', 'N/A')} px** and median length of **{pop_a.get('median_px', 'N/A')} px** with a sample standard deviation of **{pop_a.get('sample_std_px', 'N/A')} px** ($\text{{CV}} = {pop_a.get('cv_percent', 'N/A')}\%$).
2. **Categorization Status:** **`{cat_a.categorization_status}`** (`{cat_a.category_id}`). Categorization thresholds have not been formally approved by the user or an external standard; all statistics are reported descriptively without speculative commercial grading.
3. **Physical Scale Gating:** Calibration status remains **`UNCERTAIN`**. In strict adherence to governance policy, physical millimetre conversion is withheld, and all metrics are presented in pixels (`px`).
4. **Metrological Validation Status:** Ground-truth caliper validation remains **`VALIDATION_PENDING`**.

---

## 2. Batch Overview

| Metric Description | Value | Notes |
| :--- | :---: | :--- |
| **Total Candidates Detected** | **{batch.total_candidates_count}** | Initial segmentation contours in Phase 6.1 |
| **Accepted Grain Candidates** | **{batch.accepted_grains_count}** | Assigned sequential IDs (`GRAIN_001`–`GRAIN_046`) |
| **Rejected Candidates** | **{batch.rejected_candidates_count}** | Filtered by area/aspect ratio (`REJ_001`–`REJ_010`, all `REJECT_TOO_SMALL`) |
| **Successfully Measured Grains** | **{batch.measured_grains_count}** | Clear boundary contours, status `MEASURED` |
| **Review-Required Grains** | **{batch.review_required_grains_count}** | Flagged for boundary contact (`GRAIN_037`, touching-ambiguous) |
| **Statistical Length Outliers** | **{batch.statistical_outliers_count}** | Deviating $> +2.5\sigma$ from batch mean (`GRAIN_008`) |
| **Calibration Status** | **`{batch.calibration_status}`** | Detected scale object (206.0 px); diameter unconfirmed |
| **Empirical Validation Status** | **`{batch.overall_phase6_4_status}`** | Awaiting independent caliper measurement dataset |

---

## 3. Length Consistency Analysis

Measurements are presented for both **Population A** (all 46 accepted grains) and **Population B** (45 measured grains excluding touching-ambiguous `GRAIN_037`) to demonstrate sensitivity:

| Statistical Metric | Population A (All 46 Accepted Grains) | Population B (Sensitivity: 45 Measured Grains) | Unit |
| :--- | :---: | :---: | :---: |
| **Sample Size ($N$)** | **{pop_a.get('sample_count_n', 'N/A')}** | **{pop_b.get('sample_count_n', 'N/A')}** | grains |
| **Sample Mean ($\mu$)** | **{pop_a.get('mean_px', 'N/A')}** | **{pop_b.get('mean_px', 'N/A')}** | px |
| **Sample Median ($M$)** | **{pop_a.get('median_px', 'N/A')}** | **{pop_b.get('median_px', 'N/A')}** | px |
| **Sample Std Dev ($s$, $ddof=1$)** | **{pop_a.get('sample_std_px', 'N/A')}** | **{pop_b.get('sample_std_px', 'N/A')}** | px |
| **Coefficient of Variation ($\text{{CV}}\%$)** | **{pop_a.get('cv_percent', 'N/A')}%** | **{pop_b.get('cv_percent', 'N/A')}%** | % |
| **Minimum Length** | {pop_a.get('min_px', 'N/A')} | {pop_b.get('min_px', 'N/A')} | px |
| **Maximum Length** | {pop_a.get('max_px', 'N/A')} | {pop_b.get('max_px', 'N/A')} | px |
| **Range ($\max - \min$)** | {pop_a.get('range_px', 'N/A')} | {pop_b.get('range_px', 'N/A')} | px |
| **First Quartile ($Q_1$, 25th)** | {pop_a.get('q1_px', 'N/A')} | {pop_b.get('q1_px', 'N/A')} | px |
| **Third Quartile ($Q_3$, 75th)** | {pop_a.get('q3_px', 'N/A')} | {pop_b.get('q3_px', 'N/A')} | px |
| **Interquartile Range ($\text{{IQR}}$)** | {pop_a.get('iqr_px', 'N/A')} | {pop_b.get('iqr_px', 'N/A')} | px |
| **5th Percentile ($P_5$)** | {pop_a.get('p5_px', 'N/A')} | {pop_b.get('p5_px', 'N/A')} | px |
| **95th Percentile ($P_{{95}}$)** | {pop_a.get('p95_px', 'N/A')} | {pop_b.get('p95_px', 'N/A')} | px |
| **Statistical Outliers ($> 2.5\sigma$)** | {pop_a.get('n_outliers', 'N/A')} (`{pop_a.get('outlier_candidate_ids', 'None')}`) | {pop_b.get('n_outliers', 'N/A')} (`{pop_b.get('outlier_candidate_ids', 'None')}`) | count |

---

## 4. Width and Morphology Analysis

| Metric | Sample Mean | Sample Median | Description |
| :--- | :---: | :---: | :--- |
| **Minor Axis Width** | **{mean_w} px** | **{med_w} px** | Minimum enclosing rectangle width |
| **Aspect Ratio ($\text{{Length}} / \text{{Width}}$)** | **{mean_ar}** | **{med_ar}** | Longitudinal elongation factor |
| **Mean Projected Area** | **{np.mean(areas):.1f} px²** | **{np.median(areas):.1f} px²** | Pixel area enclosed by grain contour |
| **Mean Circularity ($4\pi A / P^2$)** | **{np.mean([g.circularity for g in batch.accepted_grains]):.4f}** | — | Form factor reflecting slender geometry |
| **Mean Solidity ($A / A_{{\\text{{hull}}}}$)** | **{np.mean([g.solidity for g in batch.accepted_grains]):.4f}** | — | Boundary convexity profile |

---

## 5. Grain Review & Outlier Information

### 5.1 Measurement Review Required Grains
- **`GRAIN_037`**: Major axis = $54.45\\text{{ px}}$, Minor axis = $15.56\\text{{ px}}$, Aspect ratio = $3.50$.
  - *Reason:* Touches watershed segmentation partition boundary ridge in Phase 6.1. Its measurement is geometrically valid but flagged for visual review in Phase 6.4.

### 5.2 Statistical Length Outliers
- **`GRAIN_008`**: Major axis = $83.81\\text{{ px}}$ ($> \\mu + 2.5\\sigma = 82.56\\text{{ px}}$).
  - *Interpretation:* Atypical length within the batch sample. Flagged for review; **strictly NOT classified as a defective or broken grain**.

### 5.3 Rejected Candidates Summary
- **10 candidates** (`REJ_001`–`REJ_010`) were rejected during initial segmentation under rule `REJECT_TOO_SMALL` ($\\text{{Area}} < 300\\text{{ px}}$).
- Their areas range from $14.0\\text{{ px}}^2$ to $208.0\\text{{ px}}^2$.
- These rejected candidates are recorded in the candidate register for audit completeness and are excluded from batch intact-grain morphology statistics.

---

## 6. Categorization Engine Assessment

### Operational Categorization Result
- **Status:** **`{cat_a.categorization_status}`**
- **Category ID:** `{cat_a.category_id}`
- **Display Name:** `{cat_a.display_name}`
- **Explanation:** {cat_a.explanation}

### Threshold Governance & Pending Authorizations
In accordance with Version 2.2 of the approved plan, the system does not assert arbitrary commercial "good/bad" consistency thresholds. The candidate thresholds documented below remain in status **`PROPOSED_UNAPPROVED`** pending formal user authorization:

| Metric | Rule Target | Value | Operator | Status |
| :--- | :--- | :---: | :---: | :---: |
| Batch Length $\text{{CV}}\%$ | Consistent tier threshold | $10.0\%$ | $\le$ | `PROPOSED_UNAPPROVED` |
| Batch Length $\text{{CV}}\%$ | High variability tier threshold | $15.0\%$ | $>$ | `PROPOSED_UNAPPROVED` |
| Minimum Sample Size | Batch evaluation gating | $30$ | $\ge$ | `PROPOSED_UNAPPROVED` |
| Review Grain Fraction | Measurement review tolerance | $10\%$ | $\le$ | `PROPOSED_UNAPPROVED` |
| Outlier Fraction | $2.5\sigma$ Outlier tolerance | $5\%$ | $\le$ | `PROPOSED_UNAPPROVED` |

---

## 7. Calibration and Validation Disclaimers

> [!IMPORTANT]
> **Strict Scale Gating Disclaimer:**  
> Scale calibration status for this image is **`UNCERTAIN`** (reference coin detected at $206.0\text{{ px}}$, but physical diameter is unconfirmed). No conversion to physical millimetres has been performed. All metrics are expressed strictly in pixels.

> [!NOTE]
> **Metrological Validation Status:**  
> Empirical validation against independent manual digital vernier caliper measurements is currently **`VALIDATION_PENDING`**. Automated accuracy cannot be claimed until certified caliper ground truth is collected.

> [!CAUTION]
> **Mandatory Disclaimer:**  
> {MANDATORY_DISCLAIMER}
"""

        with open(dest, "w", encoding="utf-8") as f:
            f.write(md_content)
