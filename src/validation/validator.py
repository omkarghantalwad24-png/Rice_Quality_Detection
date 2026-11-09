"""Master Metrological Validation Service for DhanyaDrishti AI (Phase 6.4).

Coordinates:
  - Validation data-readiness audit.
  - Manual caliper CSV loading and quality checks.
  - Independent image calibration gating.
  - Automated-to-manual pairing and error computation.
  - Segmentation instance-level ground truth matching.
  - Explicit status separation: measurement validation vs. segmentation validation.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import pandas as pd

from src.validation.caliper_io import CaliperDataset, load_and_validate_caliper_csv
from src.validation.metrics import (
    MANDATORY_PROVISIONAL_TARGET_DISCLAIMER,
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
    SegmentationInstanceMetrics,
    evaluate_instance_segmentation,
)


@dataclass
class ValidationDataReadiness:
    """Pre-implementation data readiness audit findings."""

    caliper_csv_present: bool
    caliper_csv_path: Optional[str]
    n_independent_images: int
    n_manually_measured_grains: int
    n_paired_observations: int
    calibration_metadata_available: bool
    calibration_status: str               # 'VALID', 'UNCERTAIN', 'FAILED', 'ABSENT'
    instance_segmentation_gt_available: bool
    readiness_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert readiness audit to dictionary."""
        return {
            "caliper_csv_present": self.caliper_csv_present,
            "caliper_csv_path": self.caliper_csv_path,
            "n_independent_images": self.n_independent_images,
            "n_manually_measured_grains": self.n_manually_measured_grains,
            "n_paired_observations": self.n_paired_observations,
            "calibration_metadata_available": self.calibration_metadata_available,
            "calibration_status": self.calibration_status,
            "instance_segmentation_gt_available": self.instance_segmentation_gt_available,
            "readiness_notes": self.readiness_notes,
        }


@dataclass
class Phase64ValidationSummary:
    """Master summary of Phase 6.4 metrological and segmentation validation."""

    data_readiness: ValidationDataReadiness
    measurement_validation_status: str    # 'VALIDATED' or 'VALIDATION_PENDING'
    segmentation_validation_status: str   # 'VALIDATED' or 'VALIDATION_PENDING'
    overall_phase6_4_status: str          # 'VALIDATED' or 'VALIDATION_PENDING'
    milestone: str = "6.4"
    title: str = "Metrological Measurement & Segmentation Validation"
    synthetic_execution_status: Optional[str] = None
    caliper_dataset: Optional[Dict[str, Any]] = None
    pairing_summary: Optional[Dict[str, Any]] = None
    length_metrics: Optional[Dict[str, Any]] = None
    width_metrics: Optional[Dict[str, Any]] = None
    segmentation_metrics: Optional[Dict[str, Any]] = None
    mandatory_disclaimer: str = MANDATORY_PROVISIONAL_TARGET_DISCLAIMER
    governance_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert master validation summary to JSON-safe dictionary."""
        return {
            "milestone": self.milestone,
            "title": self.title,
            "validation_statuses": {
                "measurement_validation_status": self.measurement_validation_status,
                "segmentation_validation_status": self.segmentation_validation_status,
                "overall_phase6_4_status": self.overall_phase6_4_status,
                "synthetic_execution_status": self.synthetic_execution_status,
            },
            "data_readiness_audit": self.data_readiness.to_dict(),
            "caliper_dataset": self.caliper_dataset,
            "pairing_summary": self.pairing_summary,
            "measurement_metrics": {
                "length": self.length_metrics,
                "width": self.width_metrics,
            },
            "segmentation_metrics": self.segmentation_metrics,
            "mandatory_disclaimer": self.mandatory_disclaimer,
            "governance_notes": self.governance_notes,
        }


class MetrologicalValidator:
    """Orchestrator for Phase 6.4 metrological and segmentation validation."""

    def __init__(self, validation_data_dir: pathlib.Path | str = "data/validation"):
        self.validation_data_dir = pathlib.Path(validation_data_dir)
        self.caliper_csv_path = self.validation_data_dir / "manual_caliper_measurements.csv"

    def audit_data_readiness(
        self,
        independent_images: Optional[List[pathlib.Path]] = None,
        calibration_status: str = "UNCERTAIN",
        has_gt_masks: bool = False,
    ) -> ValidationDataReadiness:
        """Inspect repository and compile the mandatory data-readiness audit."""
        csv_present = self.caliper_csv_path.exists()
        images = independent_images or []
        n_images = len(images)
        notes: List[str] = []

        if not csv_present:
            notes.append(
                f"Manual caliper measurement CSV is absent at '{self.caliper_csv_path}'. "
                "Physical ground-truth measurements have not yet been provided."
            )
            n_manual_grains = 0
            n_paired = 0
        else:
            try:
                ds = load_and_validate_caliper_csv(self.caliper_csv_path)
                n_manual_grains = ds.unique_grains
                n_paired = ds.total_records
                notes.extend(ds.validation_issues)
            except Exception as e:
                notes.append(f"Error inspecting caliper CSV: {e}")
                n_manual_grains = 0
                n_paired = 0

        if n_images == 0:
            notes.append(
                "No independent validation images are registered. Note: The WhatsApp reference photograph "
                "is a development artifact and cannot be used for independent validation."
            )

        cal_avail = (calibration_status == "VALID")
        if not cal_avail:
            notes.append(
                f"Independent calibration is '{calibration_status}'. Without confirmed user diameter, "
                "physical conversion to millimetres is withheld."
            )

        if not has_gt_masks:
            notes.append(
                "No manually annotated instance segmentation ground-truth masks are available."
            )

        return ValidationDataReadiness(
            caliper_csv_present=csv_present,
            caliper_csv_path=str(self.caliper_csv_path) if csv_present else None,
            n_independent_images=n_images,
            n_manually_measured_grains=n_manual_grains,
            n_paired_observations=n_paired,
            calibration_metadata_available=cal_avail,
            calibration_status=calibration_status,
            instance_segmentation_gt_available=has_gt_masks,
            readiness_notes=notes,
        )

    def execute_validation(
        self,
        automated_records: Optional[List[AutomatedGrainMeasurement]] = None,
        calibration_status: str = "UNCERTAIN",
        pixels_per_mm: Optional[float] = None,
        independent_images: Optional[List[pathlib.Path]] = None,
        pred_segmentation_instances: Optional[List[Dict[str, Any]]] = None,
        gt_segmentation_instances: Optional[List[Dict[str, Any]]] = None,
        is_synthetic: bool = False,
    ) -> Phase64ValidationSummary:
        """Execute complete Phase 6.4 validation workflow under strict gating.

        Args:
            automated_records: Optional list of AutomatedGrainMeasurement.
            calibration_status: Image calibration state ('VALID', 'UNCERTAIN', 'FAILED', 'ABSENT').
            pixels_per_mm: Scale factor in px/mm.
            independent_images: Optional list of registered independent validation images.
            pred_segmentation_instances: Optional list of predicted instance dicts.
            gt_segmentation_instances: Optional list of ground-truth instance dicts.
            is_synthetic: Flag indicating whether input data is synthetic test data.
                When True, execution verifies software algorithms and records
                synthetic_execution_status='SYNTHETIC_TEST_PASS', while empirical
                measurement and segmentation validation statuses strictly remain
                'VALIDATION_PENDING'.
        """
        # 1. Audit Data Readiness
        has_gt_masks = bool(gt_segmentation_instances and len(gt_segmentation_instances) > 0)
        readiness = self.audit_data_readiness(
            independent_images=independent_images,
            calibration_status=calibration_status,
            has_gt_masks=has_gt_masks,
        )

        caliper_dataset_dict = None
        pairing_dict = None
        len_metrics_dict = None
        wid_metrics_dict = None
        seg_metrics_dict = None
        measurement_status = "VALIDATION_PENDING"
        segmentation_status = "VALIDATION_PENDING"
        synthetic_status: Optional[str] = None
        gov_notes: List[str] = []

        # 2. Evaluate Manual Caliper Data & Pairing (if CSV exists)
        if readiness.caliper_csv_present and self.caliper_csv_path.exists():
            caliper_ds = load_and_validate_caliper_csv(self.caliper_csv_path)
            caliper_dataset_dict = caliper_ds.to_dict()

            if caliper_ds.is_valid and automated_records:
                pairing_res = pair_automated_with_manual(
                    automated_records=automated_records,
                    manual_df=caliper_ds.df,
                    calibration_status=calibration_status,
                    pixels_per_mm=pixels_per_mm,
                )
                pairing_dict = pairing_res.to_dict()

                if pairing_res.n_valid_pairs > 0:
                    try:
                        m_len = compute_metrological_metrics(pairing_res.pairs_length, dimension="length")
                        m_wid = compute_metrological_metrics(pairing_res.pairs_width, dimension="width")
                        len_metrics_dict = m_len.to_dict()
                        wid_metrics_dict = m_wid.to_dict()
                        if not is_synthetic:
                            measurement_status = "VALIDATED"
                    except Exception as e:
                        gov_notes.append(f"Metric calculation error: {e}")
                else:
                    gov_notes.append("No valid paired physical observations could be formed under calibration gating.")
        else:
            gov_notes.append(
                "Manual caliper dataset is absent. Physical measurement validation cannot proceed "
                "and is marked VALIDATION_PENDING."
            )

        # 3. Evaluate Segmentation Instance Performance (if GT instances exist)
        if pred_segmentation_instances:
            seg_metrics = evaluate_instance_segmentation(
                predicted_instances=pred_segmentation_instances,
                ground_truth_instances=gt_segmentation_instances,
            )
            seg_metrics_dict = seg_metrics.to_dict()
            if not is_synthetic:
                segmentation_status = seg_metrics.status
        else:
            seg_metrics_dict = {
                "status": "VALIDATION_PENDING",
                "reason": "No instance segmentation predictions or ground-truth masks supplied.",
            }

        # 4. Enforce Governance Boundary Between Synthetic Tests and Empirical Validation
        if is_synthetic:
            synthetic_success = bool(
                len_metrics_dict is not None
                and wid_metrics_dict is not None
                and seg_metrics_dict is not None
                and seg_metrics_dict.get("status") == "VALIDATED"
            )
            synthetic_status = "SYNTHETIC_TEST_PASS" if synthetic_success else "SYNTHETIC_TEST_FAIL"
            measurement_status = "VALIDATION_PENDING"
            segmentation_status = "VALIDATION_PENDING"
            overall_status = "VALIDATION_PENDING"
            gov_notes.append(
                f"Synthetic test pipeline executed with status '{synthetic_status}'. Under strict "
                "project governance, synthetic test runs cannot promote empirical milestone status; "
                "empirical measurement and segmentation validation remain strictly VALIDATION_PENDING "
                "pending verified real-world independent ground-truth data."
            )
        else:
            overall_status = (
                "VALIDATED"
                if (measurement_status == "VALIDATED" and segmentation_status == "VALIDATED")
                else "VALIDATION_PENDING"
            )

        return Phase64ValidationSummary(
            data_readiness=readiness,
            measurement_validation_status=measurement_status,
            segmentation_validation_status=segmentation_status,
            overall_phase6_4_status=overall_status,
            synthetic_execution_status=synthetic_status,
            caliper_dataset=caliper_dataset_dict,
            pairing_summary=pairing_dict,
            length_metrics=len_metrics_dict,
            width_metrics=wid_metrics_dict,
            segmentation_metrics=seg_metrics_dict,
            governance_notes=gov_notes,
        )
