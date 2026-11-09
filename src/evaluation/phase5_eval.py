"""DhanyaDrishti AI — Phase 5: Evaluation Utilities.

Validation-only diagnostics and evaluation helper functions for Phase 5.

This module provides:
- Validation-split metric computation (balanced accuracy, macro-F1, per-class)
- Model comparison and selection utilities
- Validation-only reporting (NO test evaluation — that is S6)
- Latency measurement harness

IMPORTANT: This module does NOT execute S6 one-shot evaluation.
Test predictions and test metrics are computed ONLY when explicitly authorized
in a separate S6 evaluation entry point.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)

CLASS_NAMES = ["Basmati", "Kolam"]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
    probabilities: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute comprehensive classification metrics.

    Args:
        y_true: True labels (integer).
        y_pred: Predicted labels (integer).
        class_names: Class name list.
        probabilities: Optional prediction probabilities (n_samples, n_classes).

    Returns:
        Dict with balanced_accuracy, macro_f1, per_class metrics, confusion matrix.
    """
    ba = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    per_class = {}
    for idx, name in enumerate(class_names):
        mask = y_true == idx
        n_support = int(mask.sum())
        if n_support > 0:
            class_preds = y_pred[mask]
            class_recall = float(np.mean(class_preds == idx))
            # Precision: of all predicted as this class, how many are correct
            pred_mask = y_pred == idx
            if pred_mask.sum() > 0:
                class_precision = float(np.mean(y_true[pred_mask] == idx))
            else:
                class_precision = 0.0
            class_f1 = (2 * class_precision * class_recall / (class_precision + class_recall)
                        if (class_precision + class_recall) > 0 else 0.0)
        else:
            class_precision = 0.0
            class_recall = 0.0
            class_f1 = 0.0
            n_support = 0

        per_class[name] = {
            "precision": round(class_precision, 6),
            "recall": round(class_recall, 6),
            "f1": round(class_f1, 6),
            "support": n_support,
        }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    result = {
        "balanced_accuracy": round(float(ba), 6),
        "macro_f1": round(float(macro_f1), 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "n_samples": int(len(y_true)),
        "class_distribution": {name: int((y_true == i).sum())
                               for i, name in enumerate(class_names)},
    }

    if probabilities is not None:
        # Average confidence for correct and incorrect predictions
        correct_mask = y_pred == y_true
        if correct_mask.any():
            correct_conf = float(np.mean(probabilities[correct_mask].max(axis=1)))
            result["avg_confidence_correct"] = round(correct_conf, 6)
        if (~correct_mask).any():
            incorrect_conf = float(np.mean(probabilities[~correct_mask].max(axis=1)))
            result["avg_confidence_incorrect"] = round(incorrect_conf, 6)

    return result


def compare_validation_results(
    results: Dict[str, Dict[str, Any]],
    metric: str = "balanced_accuracy",
) -> Dict[str, Any]:
    """Compare multiple models on a validation metric.

    Args:
        results: Dict mapping model name -> metrics dict (must contain the metric key).
        metric: Metric name to compare on.

    Returns:
        Comparison summary with ranking.
    """
    ranking = sorted(
        results.items(),
        key=lambda kv: kv[1].get(metric, 0.0),
        reverse=True,
    )

    return {
        "comparison_metric": metric,
        "ranking": [
            {
                "rank": i + 1,
                "model": name,
                metric: round(float(metrics.get(metric, 0.0)), 6),
            }
            for i, (name, metrics) in enumerate(ranking)
        ],
        "best_model": ranking[0][0] if ranking else None,
        "best_value": round(float(ranking[0][1].get(metric, 0.0)), 6) if ranking else None,
    }


def format_seed_stability_report(
    seed_results: Dict[int, Dict[str, Any]],
    metric: str = "balanced_accuracy",
    model_name: str = "model",
) -> Dict[str, Any]:
    """Summarize stability across seeds.

    Args:
        seed_results: Dict mapping seed -> result dict containing val metrics.
        metric: Metric to report stability for.
        model_name: Name of the model for reporting.

    Returns:
        Stability summary with mean, std, min, max.
    """
    values = [r.get(f"val_{metric}", r.get(metric, 0.0)) for r in seed_results.values()]

    return {
        "model": model_name,
        "metric": metric,
        "seeds": list(seed_results.keys()),
        "n_seeds": len(values),
        "mean": round(float(np.mean(values)), 6),
        "std": round(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 6),
        "min": round(float(np.min(values)), 6),
        "max": round(float(np.max(values)), 6),
        "per_seed": {
            str(seed): round(float(val), 6)
            for seed, val in zip(seed_results.keys(), values)
        },
        "note": "Three seeds are a stability check, not independent datasets.",
    }


def save_validation_report(
    report: Dict[str, Any],
    output_path: str,
) -> None:
    """Save a validation report to JSON."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Validation report saved: %s", out_path)
