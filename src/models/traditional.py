"""
DhanyaDrishti AI — Phase 4: Traditional ML Baselines
=====================================================
KNN, SVM and Random Forest classifiers trained on morphology features.

Design rules:
- Fit StandardScaler ONLY on the training split.
- Hyperparameter tuning via GridSearchCV on training data only (5-fold CV).
- Evaluate on validation split for selection; report final metrics on held-out test split.
- Never touch the test split during tuning.
- Report: balanced accuracy, macro-F1, per-class precision/recall, confusion matrix.
- Save full sklearn Pipeline (scaler + classifier) as joblib for reproducibility.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

logger = logging.getLogger(__name__)

# Canonical class order: Basmati=0, Kolam=1
CLASS_NAMES = ["Basmati", "Kolam"]


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    split: str,
    require_calibration: bool = False,
    require_accepted_segmentation: bool = False,
) -> Tuple[np.ndarray, np.ndarray, pd.Index]:
    """
    Extract (X, y, index) for a given split with optional filters.

    Args:
        df: Full morphology features dataframe.
        feature_cols: Feature column names to use.
        split: 'train', 'val', or 'test'.
        require_calibration: If True keep only calibration_status == 'valid'.
        require_accepted_segmentation: If True keep only segmentation_status == 'accepted'.

    Returns:
        X (ndarray), y (ndarray, int), row_index (pd.Index).
    """
    mask = df["split"] == split
    if require_calibration:
        mask &= df["calibration_status"] == "valid"
    if require_accepted_segmentation:
        mask &= df["segmentation_status"] == "accepted"

    subset = df[mask].copy()

    # Guard: all feature columns must be present and not NaN
    missing = [c for c in feature_cols if c not in subset.columns]
    if missing:
        raise ValueError(f"Feature columns missing from dataframe: {missing}")

    subset = subset.dropna(subset=feature_cols)

    X = subset[feature_cols].values.astype(np.float64)
    # Encode labels: Basmati=0, Kolam=1
    le = LabelEncoder()
    le.fit(CLASS_NAMES)
    y = le.transform(subset["variety_label"].values)

    return X, y, subset.index


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ModelResult:
    """Holds evaluation metrics for one trained model on one feature set."""
    model_name: str
    feature_set_name: str
    feature_cols: List[str]
    best_params: Dict[str, Any]
    val_balanced_acc: float
    val_macro_f1: float
    val_precision_per_class: Dict[str, float]
    val_recall_per_class: Dict[str, float]
    val_confusion_matrix: List[List[int]]
    test_balanced_acc: float
    test_macro_f1: float
    test_precision_per_class: Dict[str, float]
    test_recall_per_class: Dict[str, float]
    test_confusion_matrix: List[List[int]]
    train_balanced_acc: float
    n_train: int
    n_val: int
    n_test: int
    fit_time_s: float
    pipeline_path: Optional[str] = None
    notes: List[str] = field(default_factory=list)


def _compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Tuple[float, float, Dict[str, float], Dict[str, float], List[List[int]]]:
    """Compute balanced accuracy, macro-F1, per-class precision/recall, confusion matrix."""
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    precision = precision_score(
        y_true, y_pred, average=None, labels=[0, 1], zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, average=None, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    precision_dict = {cls: float(p) for cls, p in zip(CLASS_NAMES, precision)}
    recall_dict = {cls: float(r) for cls, r in zip(CLASS_NAMES, recall)}
    return bal_acc, macro_f1, precision_dict, recall_dict, cm


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class TraditionalMLPipeline:
    """
    Trains KNN, SVM and Random Forest classifiers with GridSearchCV.
    Evaluates on val split for model selection; reports final results on test split.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_sets: Dict[str, Dict],
        models_dir: Path,
        metrics_dir: Path,
        cv_folds: int = 5,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.df = df
        self.feature_sets = feature_sets
        self.models_dir = Path(models_dir)
        self.metrics_dir = Path(metrics_dir)
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.results: List[ModelResult] = []

    # ------------------------------------------------------------------
    # Model grid definitions
    # ------------------------------------------------------------------

    def _get_model_grids(self) -> Dict[str, Tuple[Any, Dict]]:
        rs = self.random_state
        return {
            "KNN": (
                KNeighborsClassifier(),
                {
                    "classifier__n_neighbors": [3, 5, 7, 11, 15],
                    "classifier__weights": ["uniform", "distance"],
                    "classifier__metric": ["euclidean", "manhattan"],
                },
            ),
            "SVM": (
                SVC(probability=True, random_state=rs),
                {
                    "classifier__C": [0.1, 1.0, 10.0, 100.0],
                    "classifier__kernel": ["rbf", "linear"],
                    "classifier__gamma": ["scale", "auto"],
                },
            ),
            "RandomForest": (
                RandomForestClassifier(class_weight="balanced", random_state=rs),
                {
                    "classifier__n_estimators": [100, 200, 300],
                    "classifier__max_depth": [None, 5, 10, 20],
                    "classifier__min_samples_split": [2, 5],
                },
            ),
        }

    # ------------------------------------------------------------------
    # Core fit method
    # ------------------------------------------------------------------

    def fit_one(
        self,
        model_name: str,
        estimator,
        param_grid: Dict,
        feature_set_name: str,
        feature_cols: List[str],
        require_calibration: bool,
        require_accepted_segmentation: bool,
    ) -> ModelResult:
        """Fit one model on one feature set; returns ModelResult."""
        logger.info(
            "Training %s on feature set '%s' (%d features)…",
            model_name,
            feature_set_name,
            len(feature_cols),
        )

        X_train, y_train, _ = load_split(
            self.df, feature_cols, "train",
            require_calibration, require_accepted_segmentation
        )
        X_val, y_val, _ = load_split(
            self.df, feature_cols, "val",
            require_calibration, require_accepted_segmentation
        )
        X_test, y_test, _ = load_split(
            self.df, feature_cols, "test",
            require_calibration, require_accepted_segmentation
        )

        logger.info(
            "  Data sizes — train: %d, val: %d, test: %d",
            len(X_train), len(X_val), len(X_test)
        )

        # Build pipeline: StandardScaler (fit on train) + classifier
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ])

        # Grid search on training data only
        t0 = time.perf_counter()
        gs = GridSearchCV(
            pipe,
            param_grid,
            cv=self.cv_folds,
            scoring="balanced_accuracy",
            n_jobs=self.n_jobs,
            refit=True,
            verbose=0,
        )
        gs.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0

        best_pipe = gs.best_estimator_

        # Evaluate
        y_train_pred = best_pipe.predict(X_train)
        y_val_pred = best_pipe.predict(X_val)
        y_test_pred = best_pipe.predict(X_test)

        train_bal_acc, _, _, _, _ = _compute_metrics(y_train, y_train_pred)
        val_bal_acc, val_f1, val_prec, val_rec, val_cm = _compute_metrics(y_val, y_val_pred)
        test_bal_acc, test_f1, test_prec, test_rec, test_cm = _compute_metrics(y_test, y_test_pred)

        # Strip "classifier__" prefix from best params for cleaner reporting
        best_params = {
            k.replace("classifier__", ""): v
            for k, v in gs.best_params_.items()
        }

        logger.info(
            "  %s/%s — val_bal_acc=%.4f, test_bal_acc=%.4f, fit_time=%.1fs",
            model_name, feature_set_name, val_bal_acc, test_bal_acc, fit_time
        )

        # Save pipeline
        pipeline_path = self.models_dir / f"{model_name}_{feature_set_name}.joblib"
        joblib.dump(best_pipe, pipeline_path)

        notes = []
        if len(X_train) < 50:
            notes.append("WARNING: Very small training set after filtering.")
        overfit_gap = train_bal_acc - test_bal_acc
        if overfit_gap > 0.10:
            notes.append(
                f"NOTE: Train-test balanced accuracy gap = {overfit_gap:.3f} — possible overfitting."
            )

        return ModelResult(
            model_name=model_name,
            feature_set_name=feature_set_name,
            feature_cols=feature_cols,
            best_params=best_params,
            val_balanced_acc=round(val_bal_acc, 6),
            val_macro_f1=round(val_f1, 6),
            val_precision_per_class={k: round(v, 6) for k, v in val_prec.items()},
            val_recall_per_class={k: round(v, 6) for k, v in val_rec.items()},
            val_confusion_matrix=val_cm,
            test_balanced_acc=round(test_bal_acc, 6),
            test_macro_f1=round(test_f1, 6),
            test_precision_per_class={k: round(v, 6) for k, v in test_prec.items()},
            test_recall_per_class={k: round(v, 6) for k, v in test_rec.items()},
            test_confusion_matrix=test_cm,
            train_balanced_acc=round(train_bal_acc, 6),
            n_train=len(X_train),
            n_val=len(X_val),
            n_test=len(X_test),
            fit_time_s=round(fit_time, 2),
            pipeline_path=str(pipeline_path),
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Run all combinations
    # ------------------------------------------------------------------

    def run_all(self) -> List[ModelResult]:
        """Train all model × feature-set combinations."""
        model_grids = self._get_model_grids()
        self.results = []

        for fs_name, fs_cfg in self.feature_sets.items():
            feature_cols = fs_cfg["columns"]
            req_cal = fs_cfg.get("require_calibration", False)
            req_acc = fs_cfg.get("require_accepted_segmentation", False)

            for model_name, (estimator, param_grid) in model_grids.items():
                try:
                    result = self.fit_one(
                        model_name=model_name,
                        estimator=estimator,
                        param_grid=param_grid,
                        feature_set_name=fs_name,
                        feature_cols=feature_cols,
                        require_calibration=req_cal,
                        require_accepted_segmentation=req_acc,
                    )
                    self.results.append(result)
                except Exception as exc:
                    logger.error(
                        "FAILED: %s/%s — %s", model_name, fs_name, exc, exc_info=True
                    )

        return self.results

    # ------------------------------------------------------------------
    # Serialise results
    # ------------------------------------------------------------------

    def save_metrics(self) -> Path:
        """Save all results as JSON."""
        out = []
        for r in self.results:
            out.append({
                "model": r.model_name,
                "feature_set": r.feature_set_name,
                "features": r.feature_cols,
                "n_features": len(r.feature_cols),
                "n_train": r.n_train,
                "n_val": r.n_val,
                "n_test": r.n_test,
                "best_params": r.best_params,
                "train_balanced_acc": r.train_balanced_acc,
                "val_balanced_acc": r.val_balanced_acc,
                "val_macro_f1": r.val_macro_f1,
                "val_precision": r.val_precision_per_class,
                "val_recall": r.val_recall_per_class,
                "val_confusion_matrix": r.val_confusion_matrix,
                "test_balanced_acc": r.test_balanced_acc,
                "test_macro_f1": r.test_macro_f1,
                "test_precision": r.test_precision_per_class,
                "test_recall": r.test_recall_per_class,
                "test_confusion_matrix": r.test_confusion_matrix,
                "fit_time_s": r.fit_time_s,
                "pipeline_path": r.pipeline_path,
                "notes": r.notes,
            })
        path = self.metrics_dir / "ml_results.json"
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        logger.info("Metrics saved => %s", path)
        return path

    def best_result(self, metric: str = "val_balanced_acc") -> Optional[ModelResult]:
        """Return best result by chosen metric."""
        if not self.results:
            return None
        return max(self.results, key=lambda r: getattr(r, metric, 0.0))
