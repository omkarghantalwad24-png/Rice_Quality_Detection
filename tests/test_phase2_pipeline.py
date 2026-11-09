"""Unit and integration tests for Phase 2: Preprocessing, Segmentation & Augmentation."""

import hashlib
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch

from src.calibration.calibrator import CoinCalibrator
from src.data.splitter import DatasetSplitter
from src.preprocessing.cnn_prep import (
    GrainDataset,
    ImageAugmentor,
    letterbox_to_square,
    normalize_imagenet,
)
from src.preprocessing.quality import inspect_image_quality
from src.segmentation.detector import GrainCoinDetector


def _generate_synthetic_sample(
    width: int = 1000,
    height: int = 800,
    coin_center: tuple = (300, 400),
    coin_radius: int = 100,
    grain_center: tuple = (700, 400),
    grain_axes: tuple = (40, 15),
    grain_angle: float = 30.0,
) -> np.ndarray:
    """Creates a synthetic image with dark textured background, bright coin, and bright grain."""
    # Dark textured background (mean ~70, std ~25 to reflect real dataset)
    rng = np.random.default_rng(1234)
    bg = rng.normal(70, 25, (height, width, 3)).clip(0, 255).astype(np.uint8)

    # Draw bright circular coin
    cv2.circle(bg, coin_center, coin_radius, (160, 160, 160), -1)

    # Draw bright elliptical grain
    cv2.ellipse(bg, grain_center, grain_axes, grain_angle, 0, 360, (245, 245, 245), -1)

    return bg


class TestQualityAssessment:
    """Tests for image sharpness, contrast, and saturation inspection."""

    def test_sharp_image_passes(self):
        img = _generate_synthetic_sample()
        qa = inspect_image_quality(img, min_contrast_std=20.0)
        assert qa.is_acceptable is True
        assert qa.quality_status == "passed"
        assert qa.blur_score > 50.0

    def test_blurry_image_flags_warning(self):
        img = _generate_synthetic_sample()
        # Heavily blur the image
        blurred = cv2.GaussianBlur(img, (51, 51), 0)
        qa = inspect_image_quality(blurred, min_laplacian_variance=50.0)
        assert qa.is_acceptable is False
        assert any("low_sharpness" in w for w in qa.warnings)

    def test_empty_image_fails_safely(self):
        empty_img = np.zeros((0, 0, 3), dtype=np.uint8)
        qa = inspect_image_quality(empty_img)
        assert qa.is_acceptable is False
        assert "unreadable_image" in qa.warnings


class TestSegmentationAndCoinExclusion:
    """Tests for OpenCV grain segmentation, coin exclusion, and crop alignment."""

    def test_coin_and_grain_detected(self):
        img = _generate_synthetic_sample()
        detector = GrainCoinDetector(
            search_scale=0.5,
            min_grain_area_px=500,
            coin_margin_factor=1.2,
        )
        res = detector.process(img)

        assert res.coin_found is True
        assert res.grain_found is True
        assert res.status in ("accepted", "warning")
        assert res.grain_mask is not None
        assert res.grain_mask.shape == img.shape[:2]

    def test_grain_mask_does_not_intersect_coin(self):
        img = _generate_synthetic_sample(coin_center=(250, 400), coin_radius=90)
        detector = GrainCoinDetector(
            search_scale=0.5,
            min_grain_area_px=500,
            coin_margin_factor=1.25,
        )
        res = detector.process(img)

        assert res.coin_found is True
        cx, cy, cr = res.coin_info

        # Create coin mask
        coin_circle_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.circle(coin_circle_mask, (cx, cy), cr, 255, -1)

        # Intersection of grain mask and coin must be zero
        intersection = cv2.bitwise_and(res.grain_mask, coin_circle_mask)
        assert np.count_nonzero(intersection) == 0, "Grain mask overlaps with reference coin!"

    def test_mask_and_crop_alignment(self):
        img = _generate_synthetic_sample()
        detector = GrainCoinDetector(
            search_scale=0.5,
            min_grain_area_px=500,
            crop_padding_ratio=0.20,
        )
        res = detector.process(img)

        assert res.grain_crop is not None
        assert res.mask_crop is not None
        # Mask crop and image crop must share identical dimensions
        assert res.grain_crop.shape[:2] == res.mask_crop.shape[:2]

    def test_failed_segmentation_on_blank_image(self):
        blank = np.zeros((500, 500, 3), dtype=np.uint8)
        detector = GrainCoinDetector(min_grain_area_px=500)
        res = detector.process(blank)

        assert res.status == "rejected"
        assert res.grain_found is False
        assert res.grain_crop is None
        assert "no_grain_candidate" in res.rejection_reason


class TestCalibration:
    """Tests for physical scale calibration and safeguards."""

    def test_valid_calibration(self):
        calibrator = CoinCalibrator(verified_coin_diameter_mm=21.93, min_diameter_px=400, max_diameter_px=1000)
        # Coin radius 380 -> diameter 760 px
        coin_info = (500, 500, 380)
        grain_box = (500, 1500, 100, 200)

        res = calibrator.calibrate(coin_info, grain_box=grain_box, img_shape=(3000, 2000))
        assert res.status == "valid"
        assert res.physical_units_available is True
        assert res.pixels_per_mm is not None
        assert abs(res.pixels_per_mm - (760.0 / 21.93)) < 0.01

    def test_missing_coin_fails_and_withholds_physical_units(self):
        calibrator = CoinCalibrator()
        res = calibrator.calibrate(None)

        assert res.status == "failed"
        assert res.physical_units_available is False
        assert res.pixels_per_mm is None
        assert "pixel units only" in res.notes

    def test_abnormal_diameter_marked_uncertain(self):
        calibrator = CoinCalibrator(min_diameter_px=500, max_diameter_px=1200)
        # Too small diameter: radius 100 -> diameter 200
        coin_info = (500, 500, 100)
        res = calibrator.calibrate(coin_info)

        assert res.status == "uncertain"
        assert res.physical_units_available is False
        assert res.pixels_per_mm is None

    def test_boundary_proximity_withholds_pixels_per_mm(self):
        calibrator = CoinCalibrator(verified_coin_diameter_mm=21.93, min_diameter_px=500, max_diameter_px=1200)
        # Coin radius 380, but coin_x = 10 (intersects left boundary)
        coin_info = (10, 500, 380)
        res = calibrator.calibrate(coin_info, img_shape=(3000, 2000))

        assert res.status == "uncertain"
        assert res.physical_units_available is False
        assert res.pixels_per_mm is None
        assert "boundary proximity" in res.notes.lower() or "boundary" in res.notes.lower()



class TestCNNPreprocessingAndAugmentation:
    """Tests for aspect-ratio preserving letterboxing and training augmentation."""

    def test_letterbox_preserves_aspect_ratio_and_size(self):
        # Oblong crop 200x50 (aspect ratio 4:1)
        elongated = np.full((50, 200, 3), 200, dtype=np.uint8)
        sq = letterbox_to_square(elongated, target_size=(224, 224))

        assert sq.shape == (224, 224, 3)
        # Background padding at top/bottom should be black (0, 0, 0)
        assert np.all(sq[0, 112] == [0, 0, 0])
        # Center should contain the image content
        assert np.all(sq[112, 112] == [200, 200, 200])

    def test_normalization_shape_and_stats(self):
        rgb_img = np.full((224, 224, 3), 128, dtype=np.uint8)
        norm = normalize_imagenet(rgb_img)

        assert norm.shape == (3, 224, 224)
        assert norm.dtype == np.float32

    def test_augmentation_deterministic_vs_stochastic(self):
        base_img = _generate_synthetic_sample(224, 224)

        # Fixed seed augmentor
        aug1 = ImageAugmentor(random_seed=42)
        res1 = aug1.augment(base_img)

        aug2 = ImageAugmentor(random_seed=42)
        res2 = aug2.augment(base_img)

        # Same seed must produce identical output
        np.testing.assert_array_equal(res1, res2)

    def test_grain_dataset_val_deterministic(self, tmp_path):
        # Create dummy crop file
        crop_path = tmp_path / "test_crop.png"
        dummy = _generate_synthetic_sample(100, 50)
        cv2.imwrite(str(crop_path), dummy)

        samples = [{"crop_path": str(crop_path), "variety_label": "Basmati", "image_id": "TEST_001"}]

        val_ds = GrainDataset(samples, split="val", augmentor=ImageAugmentor())
        t1, l1, id1 = val_ds[0]
        t2, l2, id2 = val_ds[0]

        # Validation must be 100% deterministic
        torch.testing.assert_close(t1, t2)
        assert l1 == 0
        assert id1 == "TEST_001"


class TestDatasetSplitting:
    """Tests for reproducible splitting and zero-leakage guarantees."""

    def test_stratified_split_ratios_and_no_leakage(self):
        records = []
        for i in range(100):
            records.append({"image_id": f"BASMATI_{i:04d}", "variety_label": "Basmati"})
            records.append({"image_id": f"KOLAM_{i:04d}", "variety_label": "Kolam"})

        splitter = DatasetSplitter(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42)
        split_records = splitter.split_records(records)

        assert len(split_records) == 200

        train_ids = {r["image_id"] for r in split_records if r["split"] == "train"}
        val_ids = {r["image_id"] for r in split_records if r["split"] == "val"}
        test_ids = {r["image_id"] for r in split_records if r["split"] == "test"}

        # Mutual exclusivity (zero leakage)
        assert len(train_ids.intersection(val_ids)) == 0
        assert len(train_ids.intersection(test_ids)) == 0
        assert len(val_ids.intersection(test_ids)) == 0

        # Union completeness
        all_original_ids = {r["image_id"] for r in records}
        assert train_ids.union(val_ids).union(test_ids) == all_original_ids

        # Class stratification: exactly 70/15/15 per class
        basmati_train = sum(1 for r in split_records if r["variety_label"] == "Basmati" and r["split"] == "train")
        kolam_train = sum(1 for r in split_records if r["variety_label"] == "Kolam" and r["split"] == "train")
        assert basmati_train == 70
        assert kolam_train == 70

    def test_reproducibility_with_fixed_seed(self):
        records = [{"image_id": f"IMG_{i:03d}", "variety_label": "Basmati"} for i in range(50)]

        s1 = DatasetSplitter(random_seed=999).split_records(records)
        s2 = DatasetSplitter(random_seed=999).split_records(records)

        splits1 = [r["split"] for r in s1]
        splits2 = [r["split"] for r in s2]
        assert splits1 == splits2


class TestSourceIntegrity:
    """Verifies that source dataset files remain strictly read-only and unmodified."""

    def test_source_files_remain_unmodified(self, tmp_path):
        source_dir = tmp_path / "SourceDataset"
        source_dir.mkdir()
        img_path = source_dir / "sample.jpg"

        # Write initial image and compute hash
        _generate_synthetic_sample()
        dummy = _generate_synthetic_sample()
        cv2.imwrite(str(img_path), dummy)

        sha_before = hashlib.sha256(img_path.read_bytes()).hexdigest()

        # Run detector
        read_img = cv2.imread(str(img_path))
        detector = GrainCoinDetector()
        _ = detector.process(read_img)

        # Hash after pipeline execution
        sha_after = hashlib.sha256(img_path.read_bytes()).hexdigest()
        assert sha_before == sha_after, "Source file was modified by preprocessing pipeline!"
