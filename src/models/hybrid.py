"""DhanyaDrishti AI — Phase 5: Hybrid CNN + Morphology Fusion Module.

This module implements:
- F2a: Frozen CNN linear probe (logistic regression on ResNet50 embeddings)
- F3:  Hybrid fusion (embedding + morphology features)
- Split-lock verification guard
- Test-isolation guard
- Train-only scaler fitting

Design invariants:
- Test/evaluation labels are NEVER loaded during training or model selection.
- StandardScaler.fit() is called ONLY on training rows.
- Split-lock SHA-256 is verified at every training entry point.
- All hyperparameters come from configs/phase5_config.yaml (frozen before training).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES = ["Basmati", "Kolam"]
CLASS_TO_IDX = {"Basmati": 0, "Kolam": 1}

PHYSICAL_CALIBRATED_COLS = [
    "major_axis_mm", "minor_axis_mm", "area_mm2", "perimeter_mm",
    "equivalent_diameter_mm", "aspect_ratio", "circularity", "solidity",
    "oriented_extent",
]

SHAPE_ONLY_COLS = [
    "aspect_ratio", "circularity", "solidity", "extent", "oriented_extent",
]


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------
class SplitLockVerificationError(Exception):
    """Raised when split-lock hash does not match the expected value."""


class TestIsolationError(Exception):
    """Raised when training or model selection attempts to access test data."""
    __test__ = False


def verify_split_lock(
    split_lock_path: str,
    expected_source_sha256: str,
    expected_total_images: int = 1000,
) -> dict:
    """Verify the split-lock manifest matches the expected configuration.

    Args:
        split_lock_path: Path to phase5_split_lock.json.
        expected_source_sha256: Expected SHA-256 of group_assignment.csv.
        expected_total_images: Expected total image count.

    Returns:
        The loaded split-lock dict.

    Raises:
        SplitLockVerificationError: If any check fails.
    """
    lock_path = Path(split_lock_path)
    if not lock_path.is_file():
        raise SplitLockVerificationError(f"Split lock not found: {split_lock_path}")

    with open(lock_path, "r") as f:
        lock = json.load(f)

    actual_sha = lock.get("source_sha256", "")
    if actual_sha != expected_source_sha256:
        raise SplitLockVerificationError(
            f"Split-lock SHA-256 mismatch: expected {expected_source_sha256}, "
            f"got {actual_sha}"
        )

    actual_total = lock.get("total_images", 0)
    if actual_total != expected_total_images:
        raise SplitLockVerificationError(
            f"Split-lock image count mismatch: expected {expected_total_images}, "
            f"got {actual_total}"
        )

    if not lock.get("pairwise_group_disjointness", False):
        raise SplitLockVerificationError(
            "Split-lock reports non-disjoint groups across splits"
        )

    logger.info("Split-lock verification PASSED (SHA: %s, images: %d)",
                actual_sha[:16], actual_total)
    return lock


def verify_frozen_checksums(preserved_inputs: List[str], base_dir: str = ".") -> Dict[str, str]:
    """Compute SHA-256 checksums for all preserved input files.

    Returns:
        Dict mapping relative path -> SHA-256 hex digest.
    """
    checksums = {}
    base = Path(base_dir)
    for rel_path in preserved_inputs:
        fpath = base / rel_path
        if fpath.is_file():
            sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            checksums[rel_path] = sha
        else:
            checksums[rel_path] = "FILE_NOT_FOUND"
            logger.warning("Preserved input missing: %s", rel_path)
    return checksums


# ---------------------------------------------------------------------------
# Data loading (with test-isolation guard)
# ---------------------------------------------------------------------------
def load_embeddings_for_split(
    embeddings_dir: str,
    split: str,
    allowed_splits: Tuple[str, ...] = ("train", "val"),
) -> np.ndarray:
    """Load cached embeddings for a given split.

    Args:
        embeddings_dir: Directory containing resnet50_{split}_l2.npy files.
        split: One of 'train', 'val', 'test'.
        allowed_splits: Splits that may be loaded. Default excludes 'test'
                        to enforce test isolation during training.

    Raises:
        TestIsolationError: If split is not in allowed_splits.
    """
    if split not in allowed_splits:
        raise TestIsolationError(
            f"Attempted to load '{split}' embeddings during training/selection. "
            f"Allowed splits: {allowed_splits}"
        )

    emb_path = Path(embeddings_dir) / f"resnet50_{split}_l2.npy"
    if not emb_path.is_file():
        raise FileNotFoundError(f"Embedding file not found: {emb_path}")

    embeddings = np.load(str(emb_path))
    logger.info("Loaded %s embeddings: shape %s from %s", split, embeddings.shape, emb_path)
    return embeddings


def load_embedding_manifest(manifest_csv: str) -> pd.DataFrame:
    """Load the embedding manifest CSV."""
    df = pd.read_csv(manifest_csv)
    required = {"image_id", "group_id", "variety_label", "split"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Embedding manifest missing columns: {missing}")
    return df


def load_labels_for_split(
    manifest_df: pd.DataFrame,
    split: str,
    allowed_splits: Tuple[str, ...] = ("train", "val"),
) -> Tuple[np.ndarray, List[str]]:
    """Extract labels and image IDs for a split from the manifest.

    Raises:
        TestIsolationError: If split is not in allowed_splits.
    """
    if split not in allowed_splits:
        raise TestIsolationError(
            f"Attempted to load '{split}' labels during training/selection. "
            f"Allowed splits: {allowed_splits}"
        )

    subset = manifest_df[manifest_df["split"] == split].copy()
    labels = np.array([CLASS_TO_IDX[v] for v in subset["variety_label"]])
    image_ids = subset["image_id"].tolist()
    return labels, image_ids


def load_morphology_features(
    morphology_csv: str,
    manifest_df: pd.DataFrame,
    feature_cols: List[str],
    split: str,
    allowed_splits: Tuple[str, ...] = ("train", "val"),
    require_calibration: bool = False,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Load morphology features aligned with the embedding manifest.

    Returns:
        Tuple of (feature_matrix, eligible_image_ids, excluded_image_ids).

    Raises:
        TestIsolationError: If split is not in allowed_splits.
    """
    if split not in allowed_splits:
        raise TestIsolationError(
            f"Attempted to load '{split}' morphology during training/selection. "
            f"Allowed splits: {allowed_splits}"
        )

    morph_df = pd.read_csv(morphology_csv)
    split_ids = manifest_df[manifest_df["split"] == split]["image_id"].tolist()

    # Filter to this split's images
    morph_split = morph_df[morph_df["image_id"].isin(split_ids)].copy()

    if require_calibration and "calibration_status" in morph_split.columns:
        morph_split = morph_split[morph_split["calibration_status"] == "valid"]

    # Check for missing feature columns
    available_cols = [c for c in feature_cols if c in morph_split.columns]
    if len(available_cols) != len(feature_cols):
        missing = set(feature_cols) - set(available_cols)
        raise KeyError(f"Missing morphology columns: {missing}")

    # Drop rows with NaN in feature columns
    morph_valid = morph_split.dropna(subset=feature_cols)

    eligible_ids = morph_valid["image_id"].tolist()
    excluded_ids = list(set(split_ids) - set(eligible_ids))

    features = morph_valid[feature_cols].values.astype(np.float64)

    logger.info("Morphology for split '%s': %d eligible, %d excluded",
                split, len(eligible_ids), len(excluded_ids))

    return features, eligible_ids, excluded_ids


# ---------------------------------------------------------------------------
# F2a: CNN Linear Probe
# ---------------------------------------------------------------------------
def train_f2a_probe(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    val_embeddings: np.ndarray,
    val_labels: np.ndarray,
    c_grid: List[float],
    max_iter: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train F2a linear probe on frozen embeddings.

    Trains LogisticRegression for each C value, selects best on val balanced accuracy.
    On tie, lower C (simpler) wins.

    Args:
        train_embeddings: (n_train, 2048) L2-normalized.
        train_labels: (n_train,) integer labels.
        val_embeddings: (n_val, 2048) L2-normalized.
        val_labels: (n_val,) integer labels.
        c_grid: List of regularization values to try.
        max_iter: Maximum iterations for LogisticRegression.
        seed: Random seed.

    Returns:
        Dict with selected model, C, metrics, and full grid results.
    """
    grid_results = []
    best_model = None
    best_c = None
    best_val_ba = -1.0

    for c_val in sorted(c_grid):
        t0 = time.time()
        clf = LogisticRegression(
            C=c_val,
            penalty="l2",
            solver="lbfgs",
            max_iter=max_iter,
            random_state=seed,
            multi_class="auto",
        )
        clf.fit(train_embeddings, train_labels)
        train_time = time.time() - t0

        # Convergence check
        converged = clf.n_iter_[0] < max_iter

        # Train metrics
        train_preds = clf.predict(train_embeddings)
        train_ba = balanced_accuracy_score(train_labels, train_preds)
        train_f1 = f1_score(train_labels, train_preds, average="macro")

        # Val metrics
        val_preds = clf.predict(val_embeddings)
        val_ba = balanced_accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average="macro")

        result = {
            "C": c_val,
            "seed": seed,
            "converged": converged,
            "n_iter": int(clf.n_iter_[0]),
            "train_balanced_accuracy": round(float(train_ba), 6),
            "train_macro_f1": round(float(train_f1), 6),
            "val_balanced_accuracy": round(float(val_ba), 6),
            "val_macro_f1": round(float(val_f1), 6),
            "train_time_seconds": round(train_time, 3),
        }
        grid_results.append(result)

        # Selection: best val BA; tie → lower C
        if val_ba > best_val_ba or (val_ba == best_val_ba and (best_c is None or c_val < best_c)):
            best_val_ba = val_ba
            best_c = c_val
            best_model = clf

        logger.info("F2a probe C=%.2f seed=%d: val_BA=%.4f val_F1=%.4f (iter=%d, %.2fs)",
                     c_val, seed, val_ba, val_f1, clf.n_iter_[0], train_time)

    return {
        "family": "F2a",
        "model_type": "LogisticRegression",
        "selected_C": best_c,
        "seed": seed,
        "best_val_balanced_accuracy": round(float(best_val_ba), 6),
        "model": best_model,
        "grid_results": grid_results,
    }


# ---------------------------------------------------------------------------
# F3: Hybrid models
# ---------------------------------------------------------------------------
def build_hybrid_input(
    embeddings: np.ndarray,
    morphology: np.ndarray,
    embedding_ids: List[str],
    morphology_ids: List[str],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Concatenate embeddings and morphology features, aligned by image_id.

    Only includes images present in both arrays. Returns aligned data.
    """
    emb_dict = {iid: emb for iid, emb in zip(embedding_ids, embeddings)}
    morph_dict = {iid: m for iid, m in zip(morphology_ids, morphology)}

    common_ids = sorted(set(embedding_ids) & set(morphology_ids))
    if not common_ids:
        raise ValueError("No common image IDs between embeddings and morphology")

    aligned_emb = np.array([emb_dict[iid] for iid in common_ids])
    aligned_morph = np.array([morph_dict[iid] for iid in common_ids])

    # Concatenate: [2048-d embedding ; N-d morphology]
    hybrid_input = np.concatenate([aligned_emb, aligned_morph], axis=1)

    return hybrid_input, aligned_morph, common_ids


def train_hybrid_logistic(
    train_X: np.ndarray,
    train_y: np.ndarray,
    val_X: np.ndarray,
    val_y: np.ndarray,
    c_grid: List[float],
    max_iter: int = 2000,
    seed: int = 42,
    name: str = "hybrid",
) -> Dict[str, Any]:
    """Train hybrid logistic regression model.

    Same selection rules as F2a: val balanced accuracy, tie → lower C.
    """
    grid_results = []
    best_model = None
    best_c = None
    best_val_ba = -1.0

    for c_val in sorted(c_grid):
        t0 = time.time()
        clf = LogisticRegression(
            C=c_val,
            penalty="l2",
            solver="lbfgs",
            max_iter=max_iter,
            random_state=seed,
            multi_class="auto",
        )
        clf.fit(train_X, train_y)
        train_time = time.time() - t0

        converged = clf.n_iter_[0] < max_iter

        train_preds = clf.predict(train_X)
        train_ba = balanced_accuracy_score(train_y, train_preds)
        train_f1 = f1_score(train_y, train_preds, average="macro")

        val_preds = clf.predict(val_X)
        val_ba = balanced_accuracy_score(val_y, val_preds)
        val_f1 = f1_score(val_y, val_preds, average="macro")

        result = {
            "C": c_val,
            "seed": seed,
            "converged": converged,
            "n_iter": int(clf.n_iter_[0]),
            "train_balanced_accuracy": round(float(train_ba), 6),
            "train_macro_f1": round(float(train_f1), 6),
            "val_balanced_accuracy": round(float(val_ba), 6),
            "val_macro_f1": round(float(val_f1), 6),
            "train_time_seconds": round(train_time, 3),
        }
        grid_results.append(result)

        if val_ba > best_val_ba or (val_ba == best_val_ba and (best_c is None or c_val < best_c)):
            best_val_ba = val_ba
            best_c = c_val
            best_model = clf

        logger.info("F3 %s C=%.2f seed=%d: val_BA=%.4f val_F1=%.4f",
                     name, c_val, seed, val_ba, val_f1)

    return {
        "family": "F3",
        "variant": name,
        "model_type": "LogisticRegression",
        "selected_C": best_c,
        "seed": seed,
        "best_val_balanced_accuracy": round(float(best_val_ba), 6),
        "model": best_model,
        "grid_results": grid_results,
    }


def train_hybrid_mlp(
    train_X: np.ndarray,
    train_y: np.ndarray,
    val_X: np.ndarray,
    val_y: np.ndarray,
    hidden_layer_sizes_grid: List[List[int]],
    max_iter: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train exploratory MLP hybrid model.

    Selection: val balanced accuracy. Tie → smaller hidden layer.
    """
    grid_results = []
    best_model = None
    best_config = None
    best_val_ba = -1.0

    for hidden_sizes in hidden_layer_sizes_grid:
        hidden_tuple = tuple(hidden_sizes)
        t0 = time.time()
        clf = MLPClassifier(
            hidden_layer_sizes=hidden_tuple,
            activation="relu",
            solver="adam",
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            learning_rate_init=0.001,
            random_state=seed,
        )
        clf.fit(train_X, train_y)
        train_time = time.time() - t0

        train_preds = clf.predict(train_X)
        train_ba = balanced_accuracy_score(train_y, train_preds)

        val_preds = clf.predict(val_X)
        val_ba = balanced_accuracy_score(val_y, val_preds)
        val_f1 = f1_score(val_y, val_preds, average="macro")

        result = {
            "hidden_layer_sizes": list(hidden_tuple),
            "seed": seed,
            "n_iter": clf.n_iter_,
            "train_balanced_accuracy": round(float(train_ba), 6),
            "val_balanced_accuracy": round(float(val_ba), 6),
            "val_macro_f1": round(float(val_f1), 6),
            "train_time_seconds": round(train_time, 3),
        }
        grid_results.append(result)

        if val_ba > best_val_ba or (val_ba == best_val_ba and
                (best_config is None or sum(hidden_sizes) < sum(best_config))):
            best_val_ba = val_ba
            best_config = hidden_sizes
            best_model = clf

        logger.info("F3 MLP hidden=%s seed=%d: val_BA=%.4f val_F1=%.4f",
                     hidden_tuple, seed, val_ba, val_f1)

    return {
        "family": "F3",
        "variant": "hybrid_mlp",
        "model_type": "MLPClassifier",
        "selected_hidden_layer_sizes": best_config,
        "seed": seed,
        "best_val_balanced_accuracy": round(float(best_val_ba), 6),
        "model": best_model,
        "grid_results": grid_results,
        "status": "exploratory",
    }


# ---------------------------------------------------------------------------
# Scaler fitting guard
# ---------------------------------------------------------------------------
def fit_scaler_train_only(
    morphology_csv: str,
    manifest_df: pd.DataFrame,
    feature_cols: List[str],
    require_calibration: bool = False,
) -> Tuple[StandardScaler, List[str], Dict[str, Any]]:
    """Fit StandardScaler on training rows only.

    Returns:
        Tuple of (fitted_scaler, train_image_ids, fit_metadata).
    """
    morph_df = pd.read_csv(morphology_csv)
    train_ids = manifest_df[manifest_df["split"] == "train"]["image_id"].tolist()

    train_morph = morph_df[morph_df["image_id"].isin(train_ids)].copy()

    if require_calibration and "calibration_status" in train_morph.columns:
        train_morph = train_morph[train_morph["calibration_status"] == "valid"]

    train_morph = train_morph.dropna(subset=feature_cols)
    train_features = train_morph[feature_cols].values.astype(np.float64)
    train_image_ids = train_morph["image_id"].tolist()

    scaler = StandardScaler()
    scaler.fit(train_features)

    fit_metadata = {
        "fit_split": "train",
        "n_samples_fit": len(train_features),
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "require_calibration": require_calibration,
        "train_mean": scaler.mean_.tolist(),
        "train_std": scaler.scale_.tolist(),
    }

    logger.info("StandardScaler fit on %d train rows (%d features, calibration=%s)",
                len(train_features), len(feature_cols), require_calibration)

    return scaler, train_image_ids, fit_metadata


def transform_morphology_with_scaler(
    scaler: StandardScaler,
    morphology_csv: str,
    manifest_df: pd.DataFrame,
    feature_cols: List[str],
    split: str,
    require_calibration: bool = False,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Transform morphology features using a pre-fitted scaler.

    Returns:
        Tuple of (scaled_features, eligible_image_ids, excluded_image_ids).
    """
    morph_df = pd.read_csv(morphology_csv)
    split_ids = manifest_df[manifest_df["split"] == split]["image_id"].tolist()

    morph_split = morph_df[morph_df["image_id"].isin(split_ids)].copy()

    if require_calibration and "calibration_status" in morph_split.columns:
        morph_split = morph_split[morph_split["calibration_status"] == "valid"]

    morph_valid = morph_split.dropna(subset=feature_cols)

    eligible_ids = morph_valid["image_id"].tolist()
    excluded_ids = list(set(split_ids) - set(eligible_ids))

    raw_features = morph_valid[feature_cols].values.astype(np.float64)
    scaled_features = scaler.transform(raw_features)

    return scaled_features, eligible_ids, excluded_ids
