"""DhanyaDrishti AI — Metrological & Segmentation Validation Package (Phase 6.4)."""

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
    InstanceMatch,
    SegmentationInstanceMetrics,
    compute_contour_iou,
    compute_mask_iou,
    evaluate_instance_segmentation,
)
from src.validation.validator import (
    MetrologicalValidator,
    Phase64ValidationSummary,
    ValidationDataReadiness,
)

__all__ = [
    "CaliperDataset",
    "load_and_validate_caliper_csv",
    "MANDATORY_PROVISIONAL_TARGET_DISCLAIMER",
    "MetrologicalMetrics",
    "PairedObservation",
    "compute_metrological_metrics",
    "AutomatedGrainMeasurement",
    "PairingResult",
    "pair_automated_with_manual",
    "InstanceMatch",
    "SegmentationInstanceMetrics",
    "compute_mask_iou",
    "compute_contour_iou",
    "evaluate_instance_segmentation",
    "MetrologicalValidator",
    "Phase64ValidationSummary",
    "ValidationDataReadiness",
]

