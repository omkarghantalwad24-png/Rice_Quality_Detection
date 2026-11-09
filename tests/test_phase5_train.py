"""DhanyaDrishti AI — Phase 5: Training Harness Tests.

Test gates:
T1: Split-lock verification passes with correct hash, fails with wrong hash.
T2: Test-isolation guard blocks loading test embeddings during training.
T3: Test-isolation guard blocks loading test labels during training.
T4: StandardScaler is fitted exclusively on training rows.
T5: F2a probe trains and selects C on validation correctly.
T6: Hybrid concatenation produces correct dimensions.
T7: Hybrid logistic regression trains and selects on validation.
T8: MLP exploratory trains without error.
T9: Frozen-artifact checksum computation returns valid hashes.
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.hybrid import (
    CLASS_TO_IDX,
    PHYSICAL_CALIBRATED_COLS,
    SHAPE_ONLY_COLS,
    SplitLockVerificationError,
    TestIsolationError,
    build_hybrid_input,
    fit_scaler_train_only,
    load_embeddings_for_split,
    load_labels_for_split,
    train_f2a_probe,
    train_hybrid_logistic,
    train_hybrid_mlp,
    verify_frozen_checksums,
    verify_split_lock,
)
from src.evaluation.phase5_eval import (
    compute_classification_metrics,
    compare_validation_results,
    format_seed_stability_report,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def synthetic_embeddings():
    """Create synthetic embeddings for testing."""
    rng = np.random.RandomState(42)
    n_train, n_val = 100, 30
    dim = 2048

    train_emb = rng.randn(n_train, dim).astype(np.float32)
    val_emb = rng.randn(n_val, dim).astype(np.float32)

    # L2 normalize
    train_emb /= np.linalg.norm(train_emb, axis=1, keepdims=True)
    val_emb /= np.linalg.norm(val_emb, axis=1, keepdims=True)

    # Labels: balanced
    train_labels = np.array([0] * 50 + [1] * 50)
    val_labels = np.array([0] * 15 + [1] * 15)

    return {
        "train_emb": train_emb,
        "val_emb": val_emb,
        "train_labels": train_labels,
        "val_labels": val_labels,
    }


@pytest.fixture
def synthetic_morphology():
    """Create synthetic morphology features for testing."""
    rng = np.random.RandomState(42)
    n_train, n_val = 100, 30

    train_morph = rng.randn(n_train, 9).astype(np.float64)
    val_morph = rng.randn(n_val, 9).astype(np.float64)

    train_ids = [f"IMG_{i:04d}" for i in range(n_train)]
    val_ids = [f"IMG_{i:04d}" for i in range(n_train, n_train + n_val)]

    return {
        "train_morph": train_morph,
        "val_morph": val_morph,
        "train_ids": train_ids,
        "val_ids": val_ids,
    }


@pytest.fixture
def temp_split_lock():
    """Create a temporary split-lock file for testing."""
    lock_data = {
        "version": "1.0",
        "source_sha256": "abc123",
        "total_images": 1000,
        "pairwise_group_disjointness": True,
        "split_counts": {"train": 700, "val": 150, "test": 150},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(lock_data, f)
        path = f.name
    yield path, lock_data
    os.unlink(path)


# ---------------------------------------------------------------------------
# T1: Split-lock verification
# ---------------------------------------------------------------------------
class TestSplitLockVerification:
    def test_correct_hash_passes(self, temp_split_lock):
        path, data = temp_split_lock
        result = verify_split_lock(path, expected_source_sha256="abc123")
        assert result["source_sha256"] == "abc123"
        assert result["total_images"] == 1000

    def test_wrong_hash_fails(self, temp_split_lock):
        path, _ = temp_split_lock
        with pytest.raises(SplitLockVerificationError, match="SHA-256 mismatch"):
            verify_split_lock(path, expected_source_sha256="wrong_hash")

    def test_missing_file_fails(self):
        with pytest.raises(SplitLockVerificationError, match="not found"):
            verify_split_lock("/nonexistent/file.json", expected_source_sha256="abc")

    def test_wrong_image_count_fails(self, temp_split_lock):
        path, _ = temp_split_lock
        with pytest.raises(SplitLockVerificationError, match="image count mismatch"):
            verify_split_lock(path, expected_source_sha256="abc123",
                              expected_total_images=999)


# ---------------------------------------------------------------------------
# T2: Test-isolation guard for embeddings
# ---------------------------------------------------------------------------
class TestTestIsolationEmbeddings:
    def test_train_allowed(self, tmp_path):
        emb = np.random.randn(10, 2048).astype(np.float32)
        np.save(str(tmp_path / "resnet50_train_l2.npy"), emb)
        result = load_embeddings_for_split(str(tmp_path), "train")
        assert result.shape == (10, 2048)

    def test_val_allowed(self, tmp_path):
        emb = np.random.randn(5, 2048).astype(np.float32)
        np.save(str(tmp_path / "resnet50_val_l2.npy"), emb)
        result = load_embeddings_for_split(str(tmp_path), "val")
        assert result.shape == (5, 2048)

    def test_test_blocked_by_default(self, tmp_path):
        emb = np.random.randn(5, 2048).astype(np.float32)
        np.save(str(tmp_path / "resnet50_test_l2.npy"), emb)
        with pytest.raises(TestIsolationError, match="test"):
            load_embeddings_for_split(str(tmp_path), "test")

    def test_test_allowed_when_explicitly_permitted(self, tmp_path):
        emb = np.random.randn(5, 2048).astype(np.float32)
        np.save(str(tmp_path / "resnet50_test_l2.npy"), emb)
        result = load_embeddings_for_split(
            str(tmp_path), "test", allowed_splits=("train", "val", "test")
        )
        assert result.shape == (5, 2048)


# ---------------------------------------------------------------------------
# T3: Test-isolation guard for labels
# ---------------------------------------------------------------------------
class TestTestIsolationLabels:
    def test_train_labels_allowed(self):
        manifest = pd.DataFrame({
            "image_id": ["A", "B", "C"],
            "group_id": ["G1", "G2", "G3"],
            "variety_label": ["Basmati", "Kolam", "Basmati"],
            "split": ["train", "train", "val"],
        })
        labels, ids = load_labels_for_split(manifest, "train")
        assert len(labels) == 2
        assert ids == ["A", "B"]

    def test_test_labels_blocked(self):
        manifest = pd.DataFrame({
            "image_id": ["A"],
            "group_id": ["G1"],
            "variety_label": ["Basmati"],
            "split": ["test"],
        })
        with pytest.raises(TestIsolationError, match="test"):
            load_labels_for_split(manifest, "test")


# ---------------------------------------------------------------------------
# T4: Scaler fit on training rows only
# ---------------------------------------------------------------------------
class TestScalerFitTrainOnly:
    def test_scaler_fit_on_train(self, tmp_path):
        # Create a minimal morphology CSV
        rng = np.random.RandomState(42)
        data = {
            "image_id": [f"IMG_{i:04d}" for i in range(20)],
            "variety_label": ["Basmati"] * 10 + ["Kolam"] * 10,
            "calibration_status": ["valid"] * 20,
        }
        for col in PHYSICAL_CALIBRATED_COLS:
            data[col] = rng.randn(20)

        df = pd.DataFrame(data)
        csv_path = str(tmp_path / "morph.csv")
        df.to_csv(csv_path, index=False)

        manifest = pd.DataFrame({
            "image_id": [f"IMG_{i:04d}" for i in range(20)],
            "split": ["train"] * 14 + ["val"] * 3 + ["test"] * 3,
        })

        scaler, train_ids, metadata = fit_scaler_train_only(
            csv_path, manifest, PHYSICAL_CALIBRATED_COLS, require_calibration=True
        )

        assert metadata["fit_split"] == "train"
        assert metadata["n_samples_fit"] == 14
        assert len(train_ids) == 14
        assert scaler.n_features_in_ == 9

        # Verify scaler mean matches train data only
        train_data = df[df["image_id"].isin(train_ids)][PHYSICAL_CALIBRATED_COLS].values
        np.testing.assert_array_almost_equal(scaler.mean_, train_data.mean(axis=0))


# ---------------------------------------------------------------------------
# T5: F2a probe training
# ---------------------------------------------------------------------------
class TestF2aProbe:
    def test_probe_trains_and_selects(self, synthetic_embeddings):
        data = synthetic_embeddings
        result = train_f2a_probe(
            data["train_emb"], data["train_labels"],
            data["val_emb"], data["val_labels"],
            c_grid=[0.01, 0.1, 1.0, 10.0],
            seed=42,
        )

        assert result["family"] == "F2a"
        assert result["model_type"] == "LogisticRegression"
        assert result["selected_C"] in [0.01, 0.1, 1.0, 10.0]
        assert 0.0 <= result["best_val_balanced_accuracy"] <= 1.0
        assert result["model"] is not None
        assert len(result["grid_results"]) == 4

    def test_probe_deterministic_across_runs(self, synthetic_embeddings):
        data = synthetic_embeddings
        r1 = train_f2a_probe(
            data["train_emb"], data["train_labels"],
            data["val_emb"], data["val_labels"],
            c_grid=[0.1, 1.0], seed=42,
        )
        r2 = train_f2a_probe(
            data["train_emb"], data["train_labels"],
            data["val_emb"], data["val_labels"],
            c_grid=[0.1, 1.0], seed=42,
        )
        assert r1["selected_C"] == r2["selected_C"]
        assert r1["best_val_balanced_accuracy"] == r2["best_val_balanced_accuracy"]


# ---------------------------------------------------------------------------
# T6: Hybrid concatenation
# ---------------------------------------------------------------------------
class TestHybridConcatenation:
    def test_correct_dimensions(self, synthetic_embeddings, synthetic_morphology):
        emb = synthetic_embeddings
        morph = synthetic_morphology

        # Use train data
        common_n = min(len(emb["train_emb"]), len(morph["train_ids"]))
        emb_subset = emb["train_emb"][:common_n]
        morph_subset = morph["train_morph"][:common_n]
        ids = morph["train_ids"][:common_n]

        hybrid, aligned_morph, common_ids = build_hybrid_input(
            emb_subset, morph_subset, ids, ids
        )

        assert hybrid.shape == (common_n, 2048 + 9)
        assert aligned_morph.shape == (common_n, 9)
        assert len(common_ids) == common_n

    def test_alignment_by_id(self):
        emb = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        morph = np.array([[10.0], [20.0], [30.0]])
        emb_ids = ["A", "B", "C"]
        morph_ids = ["B", "C", "A"]

        hybrid, _, common_ids = build_hybrid_input(emb, morph, emb_ids, morph_ids)

        # Common IDs sorted: A, B, C
        assert common_ids == ["A", "B", "C"]
        assert hybrid.shape == (3, 3)
        # A: emb=[1,2], morph=30 (index 2 in morph)
        np.testing.assert_array_equal(hybrid[0], [1.0, 2.0, 30.0])

    def test_partial_overlap(self):
        emb = np.array([[1.0], [2.0], [3.0]])
        morph = np.array([[10.0], [20.0]])
        emb_ids = ["A", "B", "C"]
        morph_ids = ["B", "D"]

        hybrid, _, common_ids = build_hybrid_input(emb, morph, emb_ids, morph_ids)
        assert common_ids == ["B"]
        assert hybrid.shape == (1, 2)


# ---------------------------------------------------------------------------
# T7: Hybrid logistic regression
# ---------------------------------------------------------------------------
class TestHybridLogistic:
    def test_trains_and_selects(self, synthetic_embeddings, synthetic_morphology):
        emb = synthetic_embeddings
        morph = synthetic_morphology

        # Build hybrid input
        n = 100
        train_X = np.concatenate([emb["train_emb"], morph["train_morph"]], axis=1)
        val_X_emb = emb["val_emb"]
        val_morph = morph["val_morph"]
        val_X = np.concatenate([val_X_emb, val_morph], axis=1)

        result = train_hybrid_logistic(
            train_X, emb["train_labels"],
            val_X, emb["val_labels"],
            c_grid=[0.1, 1.0],
            seed=42,
            name="test_hybrid",
        )

        assert result["family"] == "F3"
        assert result["variant"] == "test_hybrid"
        assert result["selected_C"] in [0.1, 1.0]
        assert result["model"] is not None


# ---------------------------------------------------------------------------
# T8: MLP exploratory
# ---------------------------------------------------------------------------
class TestMlpExploratory:
    def test_trains_without_error(self, synthetic_embeddings, synthetic_morphology):
        emb = synthetic_embeddings
        morph = synthetic_morphology

        train_X = np.concatenate([emb["train_emb"], morph["train_morph"]], axis=1)
        val_X = np.concatenate([emb["val_emb"], morph["val_morph"]], axis=1)

        result = train_hybrid_mlp(
            train_X, emb["train_labels"],
            val_X, emb["val_labels"],
            hidden_layer_sizes_grid=[[64], [128]],
            seed=42,
        )

        assert result["family"] == "F3"
        assert result["variant"] == "hybrid_mlp"
        assert result["status"] == "exploratory"
        assert result["model"] is not None


# ---------------------------------------------------------------------------
# T9: Frozen-artifact checksums
# ---------------------------------------------------------------------------
class TestFrozenChecksums:
    def test_computes_valid_hashes(self, tmp_path):
        # Create test files
        (tmp_path / "file1.txt").write_text("hello")
        (tmp_path / "file2.txt").write_text("world")

        checksums = verify_frozen_checksums(
            ["file1.txt", "file2.txt", "missing.txt"],
            base_dir=str(tmp_path),
        )

        assert len(checksums) == 3
        assert len(checksums["file1.txt"]) == 64  # SHA-256 hex digest
        assert checksums["missing.txt"] == "FILE_NOT_FOUND"


# ---------------------------------------------------------------------------
# Evaluation utilities
# ---------------------------------------------------------------------------
class TestEvaluationUtilities:
    def test_classification_metrics(self):
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 1, 0])

        metrics = compute_classification_metrics(y_true, y_pred)

        assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
        assert "per_class" in metrics
        assert "Basmati" in metrics["per_class"]
        assert "Kolam" in metrics["per_class"]
        assert metrics["n_samples"] == 6

    def test_compare_validation(self):
        results = {
            "model_a": {"balanced_accuracy": 0.85},
            "model_b": {"balanced_accuracy": 0.90},
            "model_c": {"balanced_accuracy": 0.88},
        }

        comparison = compare_validation_results(results)
        assert comparison["best_model"] == "model_b"
        assert comparison["ranking"][0]["model"] == "model_b"

    def test_seed_stability(self):
        seed_results = {
            42: {"val_balanced_accuracy": 0.90},
            43: {"val_balanced_accuracy": 0.88},
            44: {"val_balanced_accuracy": 0.91},
        }

        report = format_seed_stability_report(seed_results, model_name="test")
        assert report["n_seeds"] == 3
        assert report["mean"] > 0
        assert report["std"] >= 0
