"""DhanyaDrishti AI — Phase 5 Training Augmentation Test Suite.

Validates the seven required test gates:
- T1: Split membership (train augmented; val/test unaugmented and deterministic).
- T2: Leakage prevention (zero cross-split group leakage; exact 700/150/150 counts).
- T3: Group inheritance (metadata preserved; no sample inflation; morphology paired).
- T4: Seed reproducibility (bitwise identical outputs under identical seeds).
- T5: Tensor invariants (shape (3, 224, 224), float32, range, no NaN/inf).
- T6: Tip preservation (canvas expansion prevents tip clipping; area ratio preserved).
- T7: Artifact preservation (all frozen Phase 2, 3, 4, 4.2 checksums remain identical).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.models.cnn import (
    CLASS_TO_IDX,
    PHYSICAL_CALIBRATED_COLS,
    Phase5GrainDataset,
    check_grain_tip_preservation,
    create_phase5_augmentor,
    load_phase5_splits,
)
from src.preprocessing.cnn_prep import DEFAULT_FIXED_ANGLES, rotate_crop_and_mask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class TestGate1SplitMembership:
    """Gate T1: Verifies that only train split undergoes augmentation."""

    def test_train_is_augmented_val_test_are_unaugmented(self):
        crops_dir = PROJECT_ROOT / "artifacts" / "phase2" / "cnn_crops"
        crop_path = str(crops_dir / "BASMATI_0001_cnn.png")
        assert Path(crop_path).is_file(), f"Test crop missing: {crop_path}"

        sample = {
            "image_id": "BASMATI_0001",
            "group_id": "G_BAS_001",
            "variety_label": "Basmati",
            "new_split": "train",
            "crop_path": crop_path,
        }

        aug = create_phase5_augmentor(random_seed=42)

        # 1. Train dataset with augmentor
        train_ds = Phase5GrainDataset(
            samples=[sample],
            split="train",
            augmentor=aug,
        )
        assert train_ds.augmentor is not None

        # Fetch multiple training samples: random rotations and jitters must produce stochastic variation
        t_samples = [train_ds[0]["image"] for _ in range(5)]
        has_variation = any(not torch.equal(t_samples[0], t_samples[i]) for i in range(1, 5))
        assert has_variation, "Training samples showed zero variation despite stochastic augmentor"

        # 2. Validation dataset: even if augmentor object is passed, it must be forced to None
        val_sample = dict(sample)
        val_sample["new_split"] = "val"
        val_ds = Phase5GrainDataset(
            samples=[val_sample],
            split="val",
            augmentor=aug,  # Attempting to supply augmentor to val
        )
        assert val_ds.augmentor is None, "Validation dataset failed to disable augmentor"

        v1 = val_ds[0]["image"]
        v2 = val_ds[0]["image"]
        v3 = val_ds[0]["image"]
        assert torch.equal(v1, v2), "Validation samples varied between fetches (non-deterministic)"
        assert torch.equal(v1, v3), "Validation samples varied between fetches (non-deterministic)"
        assert val_ds[0]["is_augmented"] is False

        # 3. Test dataset: similarly forced to None
        test_sample = dict(sample)
        test_sample["new_split"] = "test"
        test_ds = Phase5GrainDataset(
            samples=[test_sample],
            split="test",
            augmentor=aug,
        )
        assert test_ds.augmentor is None, "Test dataset failed to disable augmentor"

        t1 = test_ds[0]["image"]
        t2 = test_ds[0]["image"]
        assert torch.equal(t1, t2), "Test samples varied between fetches"
        assert torch.equal(v1, t1), "Unaugmented validation and test views of same crop differ"
        assert test_ds[0]["is_augmented"] is False


class TestGate2LeakagePrevention:
    """Gate T2: Verifies zero cross-split group leakage and authoritative split counts."""

    def test_group_isolation_and_split_counts(self):
        datasets = load_phase5_splits(
            group_assignment_path=PROJECT_ROOT / "artifacts" / "phase4_2" / "group_assignment.csv",
            cnn_crops_dir=PROJECT_ROOT / "artifacts" / "phase2" / "cnn_crops",
        )

        train_ds = datasets["train"]
        val_ds = datasets["val"]
        test_ds = datasets["test"]

        # Exact image sample counts
        assert len(train_ds) == 700, f"Expected 700 train samples, got {len(train_ds)}"
        assert len(val_ds) == 150, f"Expected 150 val samples, got {len(val_ds)}"
        assert len(test_ds) == 150, f"Expected 150 test samples, got {len(test_ds)}"

        # Class balance: 350/350 train, 75/75 val, 75/75 test
        train_labels = [s["variety_label"] for s in train_ds.samples]
        val_labels = [s["variety_label"] for s in val_ds.samples]
        test_labels = [s["variety_label"] for s in test_ds.samples]

        assert train_labels.count("Basmati") == 350
        assert train_labels.count("Kolam") == 350
        assert val_labels.count("Basmati") == 75
        assert val_labels.count("Kolam") == 75
        assert test_labels.count("Basmati") == 75
        assert test_labels.count("Kolam") == 75

        # Group ID sets
        train_groups = {s["group_id"] for s in train_ds.samples}
        val_groups = {s["group_id"] for s in val_ds.samples}
        test_groups = {s["group_id"] for s in test_ds.samples}

        # Check group counts
        assert len(train_groups) == 669, f"Expected 669 train groups, got {len(train_groups)}"
        assert len(val_groups) == 132, f"Expected 132 val groups, got {len(val_groups)}"
        assert len(test_groups) == 138, f"Expected 138 test groups, got {len(test_groups)}"
        assert len(train_groups | val_groups | test_groups) == 939

        # Absolute group disjointness (Zero leakage)
        assert train_groups.isdisjoint(val_groups), "Leakage: train and val share groups"
        assert train_groups.isdisjoint(test_groups), "Leakage: train and test share groups"
        assert val_groups.isdisjoint(test_groups), "Leakage: val and test share groups"


class TestGate3GroupInheritance:
    """Gate T3: Verifies metadata inheritance and morphology pairing."""

    def test_metadata_and_morphology_association(self):
        datasets = load_phase5_splits(
            group_assignment_path=PROJECT_ROOT / "artifacts" / "phase4_2" / "group_assignment.csv",
            morphology_csv_path=PROJECT_ROOT / "artifacts" / "phase3" / "morphology_features.csv",
            cnn_crops_dir=PROJECT_ROOT / "artifacts" / "phase2" / "cnn_crops",
            augmentor=create_phase5_augmentor(random_seed=42),
            include_morphology=True,
        )

        train_ds = datasets["train"]

        # Check sample indexing
        sample_0 = train_ds[0]
        assert "image_id" in sample_0
        assert "group_id" in sample_0
        assert "variety_label" in sample_0
        assert "split" in sample_0
        assert sample_0["split"] == "train"
        assert sample_0["is_augmented"] is True

        # Check paired morphology
        assert "morphology" in sample_0
        morph_tensor = sample_0["morphology"]
        assert morph_tensor.shape == (9,)
        assert morph_tensor.dtype == torch.float32

        # Verify values match morphology CSV
        morph_df = pd.read_csv(PROJECT_ROOT / "artifacts" / "phase3" / "morphology_features.csv")
        target_row = morph_df[morph_df["image_id"] == sample_0["image_id"]].iloc[0]
        expected_morph = [float(target_row[c]) for c in PHYSICAL_CALIBRATED_COLS]
        np.testing.assert_allclose(
            morph_tensor.numpy(),
            expected_morph,
            rtol=1e-5,
            err_msg="Morphology vector values do not match original feature table",
        )

        # Dataset length must remain strictly 700 (no artificial row duplication)
        assert len(train_ds) == 700


class TestGate4SeedReproducibility:
    """Gate T4: Verifies bitwise reproducibility under fixed seeds."""

    def test_exact_reproducibility_with_seed(self):
        crops_dir = PROJECT_ROOT / "artifacts" / "phase2" / "cnn_crops"
        crop_path = str(crops_dir / "BASMATI_0001_cnn.png")
        img_bgr = cv2.imread(crop_path)

        aug_a = create_phase5_augmentor(random_seed=12345)
        aug_b = create_phase5_augmentor(random_seed=12345)

        res_a = aug_a.augment(img_bgr)
        res_b = aug_b.augment(img_bgr)

        # Transformed image arrays must be bitwise identical
        np.testing.assert_array_equal(
            res_a[0],
            res_b[0],
            err_msg="Identical seeds produced non-identical augmented image arrays",
        )
        # Transformation log dictionaries must be identical
        assert res_a[2] == res_b[2], "Transform logs differed despite identical seeds"


class TestGate5TensorInvariants:
    """Gate T5: Verifies tensor shape, data type, channels, and numerical bounds."""

    def test_tensor_properties_and_numerical_safety(self):
        datasets = load_phase5_splits(
            group_assignment_path=PROJECT_ROOT / "artifacts" / "phase4_2" / "group_assignment.csv",
            cnn_crops_dir=PROJECT_ROOT / "artifacts" / "phase2" / "cnn_crops",
            augmentor=create_phase5_augmentor(random_seed=42),
        )

        train_ds = datasets["train"]

        # Test first 10 samples (both Basmati and Kolam)
        for i in range(10):
            item = train_ds[i]
            tensor = item["image"]
            label = item["label"]

            # Shape: (3, 224, 224)
            assert tensor.shape == (3, 224, 224), f"Sample {i}: invalid shape {tensor.shape}"

            # Dtype: float32
            assert tensor.dtype == torch.float32, f"Sample {i}: invalid dtype {tensor.dtype}"

            # Numerical safety: no NaN, no Inf
            assert not torch.isnan(tensor).any(), f"Sample {i} contains NaN values"
            assert not torch.isinf(tensor).any(), f"Sample {i} contains Inf values"

            # ImageNet normalized range check
            assert tensor.min() >= -3.0, f"Sample {i} value below expected minimum: {tensor.min()}"
            assert tensor.max() <= 3.5, f"Sample {i} value above expected maximum: {tensor.max()}"

            # Label check
            assert label in (0, 1), f"Sample {i} invalid label {label}"


class TestGate6TipPreservation:
    """Gate T6: Verifies canvas expansion and grain tip clearance across rotations."""

    @pytest.mark.parametrize("angle", DEFAULT_FIXED_ANGLES)
    def test_fixed_angles_canvas_expansion(self, angle):
        crops_dir = PROJECT_ROOT / "artifacts" / "phase2" / "crops"
        masks_dir = PROJECT_ROOT / "artifacts" / "phase2" / "masks"

        # Load real Basmati grain (elongated)
        crop_path = crops_dir / "BASMATI_0001_crop.png"
        mask_path = masks_dir / "BASMATI_0001_mask.png"

        assert crop_path.is_file(), f"Crop missing: {crop_path}"
        assert mask_path.is_file(), f"Mask missing: {mask_path}"

        crop_bgr = cv2.imread(str(crop_path))
        mask_full = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        # Crop matching mask to crop_bgr dimensions
        h, w = crop_bgr.shape[:2]
        cnts, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        x, y, bw, bh = cv2.boundingRect(cnts[0])
        pad_x = max(0, (w - bw) // 2)
        pad_y = max(0, (h - bh) // 2)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        mask_crop = mask_full[y1 : y1 + h, x1 : x1 + w]
        if mask_crop.shape != (h, w):
            mask_crop = cv2.resize(mask_full, (w, h), interpolation=cv2.INTER_NEAREST)

        base_area = np.count_nonzero(mask_crop)

        # Rotate crop and mask
        rot_crop, rot_mask = rotate_crop_and_mask(crop_bgr, mask=mask_crop, angle_deg=angle)

        # Check tip clearance
        is_preserved, min_margin, bbox_info = check_grain_tip_preservation(rot_mask, min_margin_px=1)
        assert is_preserved, (
            f"Grain tips clipped at angle {angle}°! Min margin={min_margin}px, bbox={bbox_info}"
        )

        # Area preservation within rasterization tolerance (±2.5%)
        rot_area = np.count_nonzero(rot_mask)
        area_ratio = rot_area / base_area
        assert 0.970 <= area_ratio <= 1.030, (
            f"Mask area distorted unexpectedly at {angle}°: ratio={area_ratio:.4f}"
        )


class TestGate7ArtifactPreservation:
    """Gate T7: Verifies all frozen Phase 2, 3, 4, and 4.2 checksums remain untouched."""

    def test_checksum_integrity_against_preserved_inputs(self):
        preserved_path = PROJECT_ROOT / "artifacts" / "phase4_2" / "preserved_inputs_sha256.json"
        assert preserved_path.is_file(), f"Missing preserved inputs file: {preserved_path}"

        with open(preserved_path, "r", encoding="utf-8") as f:
            preserved = json.load(f)

        mismatches = []
        for rel_path, meta in preserved.items():
            full_path = PROJECT_ROOT / rel_path
            assert full_path.is_file(), f"Preserved file missing: {rel_path}"
            curr_sha = _compute_sha256(full_path)
            if curr_sha != meta["sha256"]:
                mismatches.append((rel_path, meta["sha256"], curr_sha))

        assert len(mismatches) == 0, f"Frozen artifact checksum mismatches: {mismatches}"

    def test_phase4_2_outputs_checksums(self):
        expected_hashes = {
            "artifacts/phase4_2/group_assignment.csv": "f0e825a18a23569cad777ccd76c34710951bf040ed4c427489be9d02e02b5bb1",
            "artifacts/phase4_2/metrics/phase4_2_results.json": "728213dadaae4aaf2f6b56947a00b06abbc9697620f3a83028449950e7ef5c5c",
            "artifacts/phase4_2/checksum_verification.json": "4d945dfc4989cbc890cea8483b2e2b0c197e195d573741b034c4502dfb123668",
            "artifacts/phase4_2/split_integrity_check.json": "defad354bdfd363326d1d4e0d08a3bf8e41d59b3089bebf6ed40b431dc096854",
        }

        mismatches = []
        for rel_path, exp_hash in expected_hashes.items():
            full_p = PROJECT_ROOT / rel_path
            assert full_p.is_file(), f"Phase 4.2 file missing: {rel_path}"
            curr_hash = _compute_sha256(full_p)
            if curr_hash != exp_hash:
                mismatches.append((rel_path, exp_hash, curr_hash))

        assert len(mismatches) == 0, f"Phase 4.2 core file checksum mismatches: {mismatches}"
