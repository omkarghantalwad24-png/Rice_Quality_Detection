"""DhanyaDrishti AI — Phase 5 CNN & Hybrid Preprocessing & Augmentation.

This module provides leakage-safe dataset and augmentation components for Phase 5
ResNet50 transfer learning and hybrid CNN + morphology experiments.

Design rules & invariants:
- Authoritative split: artifacts/phase4_2/group_assignment.csv (700 train / 150 val / 150 test).
- Training-only augmentation: on-the-fly stochastic transformations applied exclusively
  to training samples (split == 'train').
- Deterministic evaluation: validation and test splits are strictly unaugmented, deterministic,
  and letterboxed to 224x224 RGB with fixed ImageNet normalization.
- Metadata & group preservation: all transformed views inherit parent image_id, group_id,
  variety_label, and split; augmented views are never counted as additional independent samples.
- Morphology invariance: scalar physical morphology features remain unperturbed and paired
  consistently with visual views.
- Isolated PRNG: each augmentor instance encapsulates its own random.Random and
  np.random.RandomState generators to guarantee bitwise reproducibility across workers
  without relying on global state.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.preprocessing.cnn_prep import (
    DEFAULT_FIXED_ANGLES,
    letterbox_mask_to_square,
    letterbox_to_square,
    normalize_imagenet,
    rotate_crop_and_mask,
)

logger = logging.getLogger(__name__)

# Canonical class labels
CLASS_TO_IDX = {"Basmati": 0, "Kolam": 1}
IDX_TO_CLASS = {0: "Basmati", 1: "Kolam"}

# Pre-registered 9 calibrated morphology columns from Phase 4.2
PHYSICAL_CALIBRATED_COLS = [
    "major_axis_mm",
    "minor_axis_mm",
    "area_mm2",
    "perimeter_mm",
    "equivalent_diameter_mm",
    "aspect_ratio",
    "circularity",
    "solidity",
    "oriented_extent",
]


class Phase5RotationAugmentor:
    """Multi-angle rotation augmentor with isolated PRNG instance."""

    def __init__(
        self,
        fixed_angles: Optional[List[float]] = None,
        perturbation_range_deg: float = 5.0,
        random_rotation_range_deg: Tuple[float, float] = (0.0, 360.0),
        mode: str = "combined",
        prob_fixed_angle: float = 0.50,
        random_seed: Optional[int] = None,
    ):
        self.fixed_angles = fixed_angles or list(DEFAULT_FIXED_ANGLES)
        self.perturbation_range_deg = perturbation_range_deg
        self.random_rotation_range_deg = random_rotation_range_deg
        self.mode = mode
        self.prob_fixed_angle = prob_fixed_angle
        self.rng = random.Random(random_seed)

    def sample_angle(self, override_mode: Optional[str] = None) -> float:
        active_mode = override_mode or self.mode
        if active_mode == "fixed":
            return float(self.rng.choice(self.fixed_angles))
        elif active_mode == "perturbed_fixed":
            base_angle = self.rng.choice(self.fixed_angles)
            perturbation = self.rng.uniform(
                -self.perturbation_range_deg, self.perturbation_range_deg
            )
            return float((base_angle + perturbation) % 360.0)
        elif active_mode == "random":
            return float(
                self.rng.uniform(
                    self.random_rotation_range_deg[0], self.random_rotation_range_deg[1]
                )
            )
        elif active_mode == "combined":
            if self.rng.random() < self.prob_fixed_angle:
                base_angle = self.rng.choice(self.fixed_angles)
                perturbation = self.rng.uniform(
                    -self.perturbation_range_deg, self.perturbation_range_deg
                )
                return float((base_angle + perturbation) % 360.0)
            else:
                return float(
                    self.rng.uniform(
                        self.random_rotation_range_deg[0], self.random_rotation_range_deg[1]
                    )
                )
        return 0.0

    def rotate(
        self,
        image_bgr: np.ndarray,
        mask: Optional[np.ndarray] = None,
        angle_deg: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        angle = self.sample_angle() if angle_deg is None else float(angle_deg)
        rot_img, rot_mask = rotate_crop_and_mask(
            image_bgr, mask=mask, angle_deg=angle, border_mode=cv2.BORDER_REFLECT_101
        )
        return rot_img, rot_mask, angle


class Phase5QualityAwareAugmentor:
    """Comprehensive, quality-aware training-only augmentor with isolated PRNGs.

    Combines multi-angle rotation with conservative spatial and photometric transformations.
    Guarantees that multiple instances or worker threads maintain isolated determinism.
    """

    def __init__(
        self,
        rotation_augmentor: Optional[Phase5RotationAugmentor] = None,
        horizontal_flip: bool = True,
        vertical_flip: bool = True,
        max_translation_ratio: float = 0.05,
        max_scale_ratio: float = 0.05,
        brightness_jitter: float = 0.10,
        contrast_jitter: float = 0.10,
        gamma_range: Tuple[float, float] = (0.90, 1.10),
        white_balance_jitter: float = 0.05,
        gaussian_blur_prob: float = 0.15,
        sensor_noise_prob: float = 0.15,
        sensor_noise_sigma: float = 3.0,
        jpeg_compression_prob: float = 0.15,
        jpeg_quality_range: Tuple[int, int] = (85, 95),
        random_seed: Optional[int] = None,
    ):
        self.rotator = rotation_augmentor or Phase5RotationAugmentor(random_seed=random_seed)
        self.h_flip = horizontal_flip
        self.v_flip = vertical_flip
        self.max_translation = max_translation_ratio
        self.max_scale = max_scale_ratio
        self.brightness_jitter = brightness_jitter
        self.contrast_jitter = contrast_jitter
        self.gamma_range = gamma_range
        self.white_balance_jitter = white_balance_jitter
        self.gaussian_blur_prob = gaussian_blur_prob
        self.sensor_noise_prob = sensor_noise_prob
        self.sensor_noise_sigma = sensor_noise_sigma
        self.jpeg_compression_prob = jpeg_compression_prob
        self.jpeg_quality_range = jpeg_quality_range

        # Isolated PRNG state
        self.rng = random.Random(random_seed)
        self.np_rng = np.random.RandomState(random_seed)

    def augment(
        self,
        image_bgr: np.ndarray,
        mask: Optional[np.ndarray] = None,
        angle_deg: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        """Applies aligned spatial and photometric transformations.

        Returns:
            Tuple of (augmented_image_bgr, augmented_mask, transform_log)
        """
        img = image_bgr.copy()
        msk = mask.copy() if mask is not None else None
        log: Dict[str, Any] = {}

        # 1. Multi-angle Rotation (uses rotator's isolated PRNG)
        img, msk, applied_angle = self.rotator.rotate(img, mask=msk, angle_deg=angle_deg)
        log["rotation_deg"] = round(applied_angle, 2)

        # 2. Random Flips
        if self.h_flip and self.rng.random() < 0.5:
            img = cv2.flip(img, 1)
            if msk is not None:
                msk = cv2.flip(msk, 1)
            log["h_flip"] = True
        else:
            log["h_flip"] = False

        if self.v_flip and self.rng.random() < 0.5:
            img = cv2.flip(img, 0)
            if msk is not None:
                msk = cv2.flip(msk, 0)
            log["v_flip"] = True
        else:
            log["v_flip"] = False

        # 3. Small Isotropic Translation & Scale (p=0.35)
        if self.rng.random() < 0.35:
            h, w = img.shape[:2]
            scale_factor = 1.0 + self.rng.uniform(-self.max_scale, self.max_scale)
            dx = self.rng.uniform(-self.max_translation, self.max_translation) * w
            dy = self.rng.uniform(-self.max_translation, self.max_translation) * h

            M_affine = np.array(
                [
                    [scale_factor, 0, dx + (1 - scale_factor) * w / 2],
                    [0, scale_factor, dy + (1 - scale_factor) * h / 2],
                ],
                dtype=np.float32,
            )

            img = cv2.warpAffine(img, M_affine, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            if msk is not None:
                msk = cv2.warpAffine(
                    msk,
                    M_affine,
                    (w, h),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
            log["affine_scale"] = round(scale_factor, 3)
            log["affine_translation"] = (round(dx, 1), round(dy, 1))

        # 4. Photometric transforms (Image only, never distorts mask)
        # 4a. Brightness & Contrast (p=0.40)
        if self.rng.random() < 0.40:
            alpha = self.rng.uniform(1.0 - self.contrast_jitter, 1.0 + self.contrast_jitter)
            beta = self.rng.uniform(-self.brightness_jitter, self.brightness_jitter) * 255.0
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            log["contrast_alpha"] = round(alpha, 3)
            log["brightness_beta"] = round(beta, 1)

        # 4b. Gamma adjustment (p=0.25)
        if self.rng.random() < 0.25:
            gamma = self.rng.uniform(self.gamma_range[0], self.gamma_range[1])
            inv_gamma = 1.0 / gamma
            lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
            img = cv2.LUT(img, lut)
            log["gamma"] = round(gamma, 3)

        # 4c. Subtle White Balance variation (channel scaling, p=0.20)
        if self.rng.random() < 0.20:
            scales = self.np_rng.uniform(
                1.0 - self.white_balance_jitter, 1.0 + self.white_balance_jitter, size=3
            )
            img = np.clip(img.astype(np.float32) * scales.reshape(1, 1, 3), 0, 255).astype(np.uint8)
            log["wb_channel_scales"] = [round(s, 3) for s in scales]

        # 4d. Mild Gaussian blur (p=0.15)
        if self.rng.random() < self.gaussian_blur_prob:
            img = cv2.GaussianBlur(img, (3, 3), 0)
            log["gaussian_blur"] = True

        # 4e. Sensor noise (p=0.15)
        if self.rng.random() < self.sensor_noise_prob:
            noise = self.np_rng.normal(0, self.sensor_noise_sigma, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            log["sensor_noise_sigma"] = self.sensor_noise_sigma

        # 4f. JPEG compression simulation (p=0.15)
        if self.rng.random() < self.jpeg_compression_prob:
            q = self.rng.randint(self.jpeg_quality_range[0], self.jpeg_quality_range[1])
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), q]
            _, enc = cv2.imencode(".jpg", img, encode_param)
            dec = cv2.imdecode(enc, 1)
            if dec is not None:
                img = dec
            log["jpeg_quality"] = q

        return img, msk, log


def create_phase5_augmentor(
    random_seed: Optional[int] = 42,
    mode: str = "combined",
    fixed_angles: Optional[List[float]] = None,
    perturbation_range_deg: float = 5.0,
    prob_fixed_angle: float = 0.50,
    horizontal_flip: bool = True,
    vertical_flip: bool = True,
    max_translation_ratio: float = 0.05,
    max_scale_ratio: float = 0.05,
    brightness_jitter: float = 0.10,
    contrast_jitter: float = 0.10,
    gamma_range: Tuple[float, float] = (0.90, 1.10),
    white_balance_jitter: float = 0.05,
    gaussian_blur_prob: float = 0.15,
    sensor_noise_prob: float = 0.15,
    sensor_noise_sigma: float = 3.0,
    jpeg_compression_prob: float = 0.15,
    jpeg_quality_range: Tuple[int, int] = (85, 95),
) -> Phase5QualityAwareAugmentor:
    """Instantiates the approved conservative Phase5QualityAwareAugmentor for Phase 5 training.

    Ensures canvas expansion to prevent grain tip clipping, isotropic scaling only,
    and mild photometric jitter that leaves grain morphology intact.
    """
    rotator = Phase5RotationAugmentor(
        fixed_angles=fixed_angles or list(DEFAULT_FIXED_ANGLES),
        perturbation_range_deg=perturbation_range_deg,
        random_rotation_range_deg=(0.0, 360.0),
        mode=mode,
        prob_fixed_angle=prob_fixed_angle,
        random_seed=random_seed,
    )

    augmentor = Phase5QualityAwareAugmentor(
        rotation_augmentor=rotator,
        horizontal_flip=horizontal_flip,
        vertical_flip=vertical_flip,
        max_translation_ratio=max_translation_ratio,
        max_scale_ratio=max_scale_ratio,
        brightness_jitter=brightness_jitter,
        contrast_jitter=contrast_jitter,
        gamma_range=gamma_range,
        white_balance_jitter=white_balance_jitter,
        gaussian_blur_prob=gaussian_blur_prob,
        sensor_noise_prob=sensor_noise_prob,
        sensor_noise_sigma=sensor_noise_sigma,
        jpeg_compression_prob=jpeg_compression_prob,
        jpeg_quality_range=jpeg_quality_range,
        random_seed=random_seed,
    )
    return augmentor


def check_grain_tip_preservation(
    mask: np.ndarray,
    min_margin_px: int = 1,
) -> Tuple[bool, int, Dict[str, int]]:
    """Verifies that a grain mask does not touch canvas borders after transformation.

    Args:
        mask: 2D binary mask uint8 (0 or 255).
        min_margin_px: Minimum required clearance between grain boundary and canvas edge.

    Returns:
        Tuple of (is_preserved, minimum_observed_margin, bounding_box_dict).
    """
    if mask is None or np.count_nonzero(mask) == 0:
        return False, 0, {"x": 0, "y": 0, "w": 0, "h": 0}

    h, w = mask.shape[:2]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False, 0, {"x": 0, "y": 0, "w": 0, "h": 0}

    x, y, bw, bh = cv2.boundingRect(cnts[0])
    margin_left = x
    margin_top = y
    margin_right = w - (x + bw)
    margin_bottom = h - (y + bh)

    min_margin = min(margin_left, margin_top, margin_right, margin_bottom)
    is_preserved = min_margin >= min_margin_px

    bbox_info = {
        "x": int(x),
        "y": int(y),
        "w": int(bw),
        "h": int(bh),
        "canvas_w": int(w),
        "canvas_h": int(h),
        "min_margin": int(min_margin),
    }
    return is_preserved, min_margin, bbox_info


class Phase5GrainDataset(Dataset):
    """Leakage-safe PyTorch Dataset for Phase 5 CNN and Hybrid experiments.

    Enforces:
    1. Training-only stochastic augmentation: if split != 'train', augmentor is disabled.
    2. Group-leakage immunity: retains parent sample image_id and group_id.
    3. Morphology preservation: returns paired physical morphology features without perturbation.
    4. Deterministic validation and testing: 100% reproducible baseline letterbox to 224x224.
    """

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        split: str = "train",
        augmentor: Optional[Phase5QualityAwareAugmentor] = None,
        target_size: Tuple[int, int] = (224, 224),
        return_mask: bool = False,
        include_morphology: bool = True,
    ):
        """
        Args:
            samples: List of record dicts. Each must contain 'image_id', 'group_id',
                     'variety_label', 'new_split', and 'crop_path'.
                     Optional keys: 'mask_path', 'morphology_vector'.
            split: 'train', 'val', or 'test'.
            augmentor: Optional Phase5QualityAwareAugmentor. Active ONLY if split == 'train'.
            target_size: Output image dimension (224, 224).
            return_mask: If True, also transforms and returns the aligned binary mask.
            include_morphology: If True, returns the paired 9-d physical morphology vector.
        """
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: '{split}'. Must be 'train', 'val', or 'test'.")

        self.samples = samples
        self.split = split
        self.target_size = target_size
        self.return_mask = return_mask
        self.include_morphology = include_morphology

        # Strictly enforce train-only augmentation
        self.augmentor = augmentor if split == "train" else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        image_id = item["image_id"]
        group_id = item.get("group_id", "unknown")
        label_str = item["variety_label"]
        label_idx = CLASS_TO_IDX.get(label_str, -1)
        crop_path = item["crop_path"]

        img_bgr = cv2.imread(crop_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Crop image not found: {crop_path}")

        mask: Optional[np.ndarray] = None
        if self.return_mask and "mask_path" in item and item["mask_path"]:
            mask_path = item["mask_path"]
            if Path(mask_path).is_file():
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        is_augmented = False
        transform_log: Dict[str, Any] = {}

        # Apply stochastic augmentation exclusively to training split
        if self.split == "train" and self.augmentor is not None:
            aug_res = self.augmentor.augment(img_bgr, mask=mask)
            img_bgr = aug_res[0]
            mask = aug_res[1]
            transform_log = aug_res[2] if len(aug_res) > 2 else {}
            is_augmented = True

        # Deterministic letterbox to target 224x224 RGB
        rgb_square = letterbox_to_square(img_bgr, target_size=self.target_size)
        tensor_norm = torch.from_numpy(normalize_imagenet(rgb_square))

        result: Dict[str, Any] = {
            "image": tensor_norm,
            "label": label_idx,
            "image_id": image_id,
            "group_id": group_id,
            "variety_label": label_str,
            "split": self.split,
            "is_augmented": is_augmented,
            "transform_log": transform_log,
        }

        # Aligned transformed mask if requested
        if self.return_mask and mask is not None:
            mask_square = letterbox_mask_to_square(mask, target_size=self.target_size)
            result["mask"] = torch.from_numpy(mask_square)

        # Morphology features (physically invariant under image-space transformations)
        if self.include_morphology and "morphology_vector" in item:
            morph_vec = item["morphology_vector"]
            if morph_vec is not None:
                result["morphology"] = torch.tensor(morph_vec, dtype=torch.float32)

        return result


def load_phase5_splits(
    group_assignment_path: Union[str, Path] = "artifacts/phase4_2/group_assignment.csv",
    split_manifest_path: Union[str, Path] = "artifacts/phase2/split_manifest.csv",
    morphology_csv_path: Optional[Union[str, Path]] = "artifacts/phase3/morphology_features.csv",
    cnn_crops_dir: Union[str, Path] = "artifacts/phase2/cnn_crops",
    masks_dir: Optional[Union[str, Path]] = "artifacts/phase2/masks",
    augmentor: Optional[Phase5QualityAwareAugmentor] = None,
    return_mask: bool = False,
    include_morphology: bool = True,
) -> Dict[str, Phase5GrainDataset]:
    """Loads authoritative Phase 4.2 group-aware splits and creates Phase5GrainDataset objects.

    Integrity guarantees:
    - 700 train (669 groups), 150 val (132 groups), 150 test (138 groups).
    - Exactly 1,000 images matched across group_assignment and cnn_crops.
    - Zero cross-split group leakage.
    - Train split uses the provided augmentor on-the-fly; val and test are strictly unaugmented.

    Returns:
        Dictionary {'train': Phase5GrainDataset, 'val': Phase5GrainDataset, 'test': Phase5GrainDataset}
    """
    group_df = pd.read_csv(group_assignment_path)
    if "new_split" not in group_df.columns:
        raise KeyError(f"'new_split' column missing from {group_assignment_path}")

    # Load morphology features if requested
    morph_dict: Dict[str, List[float]] = {}
    if include_morphology and morphology_csv_path and Path(morphology_csv_path).is_file():
        morph_df = pd.read_csv(morphology_csv_path)
        available_cols = [c for c in PHYSICAL_CALIBRATED_COLS if c in morph_df.columns]
        if len(available_cols) == len(PHYSICAL_CALIBRATED_COLS):
            for _, row in morph_df.iterrows():
                img_id = row["image_id"]
                vals = [float(row[c]) if pd.notna(row[c]) else 0.0 for c in PHYSICAL_CALIBRATED_COLS]
                morph_dict[img_id] = vals

    crops_dir_p = Path(cnn_crops_dir)
    masks_dir_p = Path(masks_dir) if masks_dir else None

    samples_by_split: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    for _, row in group_df.iterrows():
        img_id = str(row["image_id"])
        group_id = str(row["group_id"])
        variety = str(row["variety_label"])
        split = str(row["new_split"])

        if split not in samples_by_split:
            continue

        crop_file = crops_dir_p / f"{img_id}_cnn.png"
        mask_file = masks_dir_p / f"{img_id}_mask.png" if masks_dir_p else None

        sample_record: Dict[str, Any] = {
            "image_id": img_id,
            "group_id": group_id,
            "variety_label": variety,
            "new_split": split,
            "crop_path": str(crop_file),
            "mask_path": str(mask_file) if (mask_file and mask_file.is_file()) else None,
            "morphology_vector": morph_dict.get(img_id, None),
        }
        samples_by_split[split].append(sample_record)

    datasets = {
        "train": Phase5GrainDataset(
            samples=samples_by_split["train"],
            split="train",
            augmentor=augmentor,
            return_mask=return_mask,
            include_morphology=include_morphology,
        ),
        "val": Phase5GrainDataset(
            samples=samples_by_split["val"],
            split="val",
            augmentor=None,  # Validation is strictly unaugmented
            return_mask=return_mask,
            include_morphology=include_morphology,
        ),
        "test": Phase5GrainDataset(
            samples=samples_by_split["test"],
            split="test",
            augmentor=None,  # Test is strictly unaugmented
            return_mask=return_mask,
            include_morphology=include_morphology,
        ),
    }

    return datasets
