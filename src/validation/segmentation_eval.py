"""Instance-level segmentation evaluation engine for DhanyaDrishti AI (Phase 6.4).

Evaluates instance-level segmentation against manually annotated instance ground truth
using one-to-one bipartite matching across a configurable IoU threshold (default: 0.50).

Metrics computed:
  - True Positives (TP): Correctly segmented grains matching a unique GT grain with IoU >= threshold.
  - False Positives (FP): Predicted candidate grains with no matching GT grain or IoU < threshold.
  - False Negatives (FN): Ground truth grains missed by the automated segmenter.
  - Instance Precision: TP / (TP + FP)
  - Instance Recall: TP / (TP + FN)
  - Instance F1-Score: 2 * Precision * Recall / (Precision + Recall)
  - Supplementary Count Error: |N_pred - N_gt| / N_gt
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


DEFAULT_IOU_THRESHOLD = 0.50


@dataclass
class InstanceMatch:
    """Record of a matched or unmatched segmentation instance."""

    pred_id: Optional[str]
    gt_id: Optional[str]
    iou: float
    match_type: str                       # 'TP', 'FP', 'FN'


@dataclass
class SegmentationInstanceMetrics:
    """Instance-level segmentation evaluation results container."""

    status: str                           # 'VALIDATED' or 'VALIDATION_PENDING'
    n_predicted: int
    n_ground_truth: int
    iou_threshold: float
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1_score: float
    count_error_relative: Optional[float]
    matching_method: str = "maximum_weight_bipartite"
    matches: List[InstanceMatch] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to a JSON-safe dictionary."""
        return {
            "status": self.status,
            "matching_method": self.matching_method,
            "iou_threshold": self.iou_threshold,
            "counts": {
                "n_predicted": self.n_predicted,
                "n_ground_truth": self.n_ground_truth,
                "tp": self.tp,
                "fp": self.fp,
                "fn": self.fn,
            },
            "instance_metrics": {
                "precision": round(self.precision, 4),
                "recall": round(self.recall, 4),
                "f1_score": round(self.f1_score, 4),
                "count_error_relative": (
                    round(self.count_error_relative, 4)
                    if self.count_error_relative is not None
                    else None
                ),
            },
            "warnings": self.warnings,
        }


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Intersection-over-Union (IoU) between two binary masks."""
    bin_a = mask_a > 0
    bin_b = mask_b > 0
    intersection = np.logical_and(bin_a, bin_b).sum()
    union = np.logical_or(bin_a, bin_b).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_contour_iou(
    cnt_a: np.ndarray,
    cnt_b: np.ndarray,
    canvas_shape: Tuple[int, int] = (1080, 1920),
) -> float:
    """Compute IoU between two contours by rendering to a local or shared binary canvas."""
    # Bounding box crop optimization for fast calculation
    x1, y1, w1, h1 = cv2.boundingRect(cnt_a)
    x2, y2, w2, h2 = cv2.boundingRect(cnt_b)

    # Check for disjoint bounding boxes
    if x1 + w1 < x2 or x2 + w2 < x1 or y1 + h1 < y2 or y2 + h2 < y1:
        return 0.0

    min_x = max(0, min(x1, x2) - 5)
    min_y = max(0, min(y1, y2) - 5)
    max_x = min(canvas_shape[1], max(x1 + w1, x2 + w2) + 5)
    max_y = min(canvas_shape[0], max(y1 + h1, y2 + h2) + 5)

    crop_h = max_y - min_y
    crop_w = max_x - min_x
    if crop_h <= 0 or crop_w <= 0:
        return 0.0

    mask_a = np.zeros((crop_h, crop_w), dtype=np.uint8)
    mask_b = np.zeros((crop_h, crop_w), dtype=np.uint8)

    cnt_a_shifted = cnt_a - np.array([min_x, min_y])
    cnt_b_shifted = cnt_b - np.array([min_x, min_y])

    cv2.drawContours(mask_a, [cnt_a_shifted], -1, 255, -1)
    cv2.drawContours(mask_b, [cnt_b_shifted], -1, 255, -1)

    return compute_mask_iou(mask_a, mask_b)


def evaluate_instance_segmentation(
    predicted_instances: List[Dict[str, Any]],
    ground_truth_instances: Optional[List[Dict[str, Any]]] = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    canvas_shape: Tuple[int, int] = (1080, 1920),
) -> SegmentationInstanceMetrics:
    """Evaluate instance-level segmentation via one-to-one bipartite matching.

    Args:
        predicted_instances: List of dicts, each with 'id' and 'contour' (or 'mask').
        ground_truth_instances: List of dicts with ground-truth 'id' and 'contour' (or 'mask').
        iou_threshold: Minimum IoU required to establish a True Positive match (default: 0.50).
        canvas_shape: (H, W) of the imaging frame.

    Returns:
        SegmentationInstanceMetrics dataclass.
    """
    n_pred = len(predicted_instances)

    # If ground-truth annotations are not supplied, mark VALIDATION_PENDING
    if ground_truth_instances is None or len(ground_truth_instances) == 0:
        return SegmentationInstanceMetrics(
            status="VALIDATION_PENDING",
            n_predicted=n_pred,
            n_ground_truth=0,
            iou_threshold=iou_threshold,
            tp=0,
            fp=n_pred,
            fn=0,
            precision=0.0,
            recall=0.0,
            f1_score=0.0,
            count_error_relative=None,
            matches=[],
            warnings=[
                "Independent manually annotated instance masks are not available. "
                "Segmentation instance-level validation status is VALIDATION_PENDING."
            ],
        )

    n_gt = len(ground_truth_instances)
    warnings: List[str] = []

    # 1. Compute Pairwise IoU Matrix
    iou_matrix = np.zeros((n_pred, n_gt), dtype=np.float64)
    for i, pred in enumerate(predicted_instances):
        for j, gt in enumerate(ground_truth_instances):
            if "mask" in pred and "mask" in gt:
                iou_matrix[i, j] = compute_mask_iou(pred["mask"], gt["mask"])
            elif "contour" in pred and "contour" in gt:
                iou_matrix[i, j] = compute_contour_iou(pred["contour"], gt["contour"], canvas_shape)
            else:
                iou_matrix[i, j] = 0.0

    # 2. Maximum-Weight Bipartite Assignment with IoU Gating
    # We construct a benefit matrix where valid matches (IoU >= threshold) receive a bonus
    # (2.0 + IoU), ensuring maximum cardinality matching takes precedence, followed by maximum total IoU.
    # Pairs below threshold receive 0.0 utility.
    MATCH_CARDINALITY_BONUS = 2.0
    utility_matrix = np.where(
        iou_matrix >= iou_threshold,
        MATCH_CARDINALITY_BONUS + iou_matrix,
        0.0,
    )

    cost_matrix = -utility_matrix
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matched_preds = set()
    matched_gts = set()
    matches: List[InstanceMatch] = []

    for r, c in zip(row_ind, col_ind):
        score = float(iou_matrix[r, c])
        if score >= iou_threshold:
            matched_preds.add(r)
            matched_gts.add(c)
            matches.append(
                InstanceMatch(
                    pred_id=str(predicted_instances[r].get("id", f"PRED_{r}")),
                    gt_id=str(ground_truth_instances[c].get("id", f"GT_{c}")),
                    iou=score,
                    match_type="TP",
                )
            )

    tp = len(matches)

    # 3. False Positives (Unmatched Predictions)
    for i in range(n_pred):
        if i not in matched_preds:
            matches.append(
                InstanceMatch(
                    pred_id=str(predicted_instances[i].get("id", f"PRED_{i}")),
                    gt_id=None,
                    iou=0.0,
                    match_type="FP",
                )
            )
    fp = n_pred - tp

    # 4. False Negatives (Unmatched Ground Truth)
    for j in range(n_gt):
        if j not in matched_gts:
            matches.append(
                InstanceMatch(
                    pred_id=None,
                    gt_id=str(ground_truth_instances[j].get("id", f"GT_{j}")),
                    iou=0.0,
                    match_type="FN",
                )
            )
    fn = n_gt - tp

    # 5. Compute Rates
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    count_error = float(abs(n_pred - n_gt) / n_gt) if n_gt > 0 else None

    return SegmentationInstanceMetrics(
        status="VALIDATED",
        n_predicted=n_pred,
        n_ground_truth=n_gt,
        iou_threshold=iou_threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1_score=f1,
        count_error_relative=count_error,
        matches=matches,
        warnings=warnings,
    )
