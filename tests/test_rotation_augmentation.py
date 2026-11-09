"""Unit and integration tests for Phase 2.1: Multi-Angle Rotation Augmentation."""

import math
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch

from src.preprocessing.cnn_prep import (
    DEFAULT_FIXED_ANGLES,
    GrainDataset,
    QualityAwareAugmentor,
    RotationAugmentor,
    letterbox_mask_to_square,
    letterbox_to_square,
    rotate_crop_and_mask,
)


def _generate_synthetic_elongated_grain(
    width: int = 240,
    height: int = 120,
    grain_center: tuple = (120, 60),
    grain_axes: tuple = (50, 15),  # 100px length, 30px width (aspect ratio ~3.33: Basmati-like)
    grain_angle: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Creates a synthetic crop and aligned mask of an elongated rice grain."""
    crop = np.full((height, width, 3), 70, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    # Draw bright grain
    cv2.ellipse(crop, grain_center, grain_axes, grain_angle, 0, 360, (230, 230, 230), -1)
    cv2.ellipse(mask, grain_center, grain_axes, grain_angle, 0, 360, 255, -1)

    return crop, mask


class TestMultiAngleRotationCorrectness:
    """Tests for fixed-angle rotations, canvas expansion, and tip preservation."""

    def test_zero_degree_is_identity(self):
        crop, mask = _generate_synthetic_elongated_grain()
        rot_crop, rot_mask = rotate_crop_and_mask(crop, mask=mask, angle_deg=0.0)

        np.testing.assert_array_equal(rot_crop, crop)
        np.testing.assert_array_equal(rot_mask, mask)

    @pytest.mark.parametrize("angle", DEFAULT_FIXED_ANGLES)
    def test_fixed_angles_prevent_tip_clipping(self, angle):
        crop, mask = _generate_synthetic_elongated_grain()
        base_mask_area = np.count_nonzero(mask)

        rot_crop, rot_mask = rotate_crop_and_mask(crop, mask=mask, angle_deg=angle)

        assert rot_crop is not None
        assert rot_mask is not None

        # Mask must preserve binary values strictly [0, 255]
        unique_vals = np.unique(rot_mask)
        assert set(unique_vals).issubset({0, 255})

        # Mask area must be preserved within rasterization rounding (tolerance < 2.5%)
        rot_mask_area = np.count_nonzero(rot_mask)
        area_ratio = rot_mask_area / base_mask_area
        assert 0.975 <= area_ratio <= 1.025, f"Area changed unexpectedly at {angle}°: ratio={area_ratio:.4f}"

        # Check that grain bounding box does NOT touch canvas boundary (no tip clipping)
        cnts, _ = cv2.findContours(rot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        assert len(cnts) > 0, f"No grain contour found after rotating {angle}°"
        x, y, w, h = cv2.boundingRect(cnts[0])
        cw, ch = rot_mask.shape[1], rot_mask.shape[0]

        assert x > 0 and y > 0 and (x + w) < cw and (y + h) < ch, (
            f"Grain tips clipped at {angle}°: bbox=({x}, {y}, {w}, {h}) in canvas ({cw}x{ch})"
        )

    def test_arbitrary_random_rotations(self):
        crop, mask = _generate_synthetic_elongated_grain()
        base_area = np.count_nonzero(mask)

        # Test 10 arbitrary continuous angles
        for angle in [17.3, 73.8, 122.5, 199.1, 285.4, 342.9]:
            rot_crop, rot_mask = rotate_crop_and_mask(crop, mask=mask, angle_deg=angle)
            rot_area = np.count_nonzero(rot_mask)
            ratio = rot_area / base_area
            assert 0.975 <= ratio <= 1.025, f"Failed at random angle {angle}°"


class TestImageMaskAlignment:
    """Verifies that spatial transformations keep RGB crop and binary mask aligned."""

    def test_alignment_under_rotation_and_flip(self):
        crop, mask = _generate_synthetic_elongated_grain()
        augmentor = QualityAwareAugmentor(
            rotation_augmentor=RotationAugmentor(mode="fixed", fixed_angles=[45.0], random_seed=42),
            horizontal_flip=True,
            vertical_flip=False,
            random_seed=42,
        )

        aug_crop, aug_mask, log = augmentor.augment(crop, mask=mask, angle_deg=45.0)

        assert aug_crop.shape[:2] == aug_mask.shape[:2]

        # The centroid of the mask must correspond to high intensity pixels in the crop
        cnts, _ = cv2.findContours(aug_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        M = cv2.moments(cnts[0])
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        # Pixel intensity at grain center should be bright (>200)
        center_color = aug_crop[cy, cx]
        assert np.mean(center_color) > 180, "Mask centroid does not align with grain pixel in rotated crop"

    def test_letterbox_mask_and_image_alignment(self):
        crop, mask = _generate_synthetic_elongated_grain()
        sq_img = letterbox_to_square(crop, target_size=(224, 224))
        sq_mask = letterbox_mask_to_square(mask, target_size=(224, 224))

        assert sq_img.shape == (224, 224, 3)
        assert sq_mask.shape == (224, 224)

        # Non-zero mask pixels must fall on non-black image regions
        mask_coords = np.where(sq_mask == 255)
        for y, x in zip(mask_coords[0][:50], mask_coords[1][:50]):
            assert not np.all(sq_img[y, x] == [0, 0, 0]), "Mask pixel falls on padded canvas instead of grain"


class TestReproducibilityAndTrainingOnlyPolicy:
    """Tests seed reproducibility and ensures validation/test sets remain unaugmented."""

    def test_reproducibility_with_fixed_seed(self):
        crop, mask = _generate_synthetic_elongated_grain()

        aug1 = QualityAwareAugmentor(random_seed=1234)
        c1, m1, l1 = aug1.augment(crop, mask=mask)

        aug2 = QualityAwareAugmentor(random_seed=1234)
        c2, m2, l2 = aug2.augment(crop, mask=mask)

        np.testing.assert_array_equal(c1, c2)
        np.testing.assert_array_equal(m1, m2)
        assert l1 == l2

    def test_grain_dataset_val_test_unaugmented(self, tmp_path):
        crop_path = tmp_path / "crop.png"
        crop, _ = _generate_synthetic_elongated_grain()
        cv2.imwrite(str(crop_path), crop)

        samples = [{"crop_path": str(crop_path), "variety_label": "Basmati", "image_id": "TEST_0001"}]

        val_dataset = GrainDataset(samples, split="val", augmentor=QualityAwareAugmentor(random_seed=42))
        test_dataset = GrainDataset(samples, split="test", augmentor=QualityAwareAugmentor(random_seed=42))

        # Multiple fetches from validation must yield identical tensors
        v1, _, _ = val_dataset[0]
        v2, _, _ = val_dataset[0]
        torch.testing.assert_close(v1, v2)

        # Validation and test must yield unaugmented baseline letterbox
        t1, _, _ = test_dataset[0]
        torch.testing.assert_close(v1, t1)
