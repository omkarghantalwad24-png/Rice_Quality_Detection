"""CNN input preprocessing, aspect-ratio preserving letterbox, and multi-angle rotation augmentation.

Prepares 224x224 crops for ImageNet-pretrained ResNet50.
Enforces deterministic validation/test preprocessing and quality-aware,
multi-angle rotation training-only augmentation.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_FIXED_ANGLES = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]


def rotate_crop_and_mask(
    image_bgr: np.ndarray,
    mask: Optional[np.ndarray] = None,
    angle_deg: float = 0.0,
    border_mode: int = cv2.BORDER_REFLECT_101,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Rotates image and optional mask around center with expanded canvas to prevent tip clipping.

    Args:
        image_bgr: BGR crop array.
        mask: Optional binary mask array (uint8).
        angle_deg: Rotation angle in degrees (counter-clockwise).
        border_mode: Border mode for image background (default reflect to avoid black corners).

    Returns:
        Tuple of (rotated_image_bgr, rotated_mask).
    """
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr, mask

    # 0 degree rotation is identity (original)
    if abs(angle_deg % 360.0) < 1e-4:
        return image_bgr.copy(), mask.copy() if mask is not None else None

    h, w = image_bgr.shape[:2]
    rangle = np.deg2rad(angle_deg)
    cos_a = abs(np.cos(rangle))
    sin_a = abs(np.sin(rangle))

    # Expanded dimensions ensuring full grain bounding rectangle is preserved
    new_w = int(np.ceil(w * cos_a + h * sin_a))
    new_h = int(np.ceil(h * cos_a + w * sin_a))

    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    # Adjust translation for the new canvas center
    M[0, 2] += (new_w / 2.0) - cx
    M[1, 2] += (new_h / 2.0) - cy

    # Warp image with linear interpolation
    rot_img = cv2.warpAffine(
        image_bgr,
        M,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
    )

    rot_mask = None
    if mask is not None:
        # Warp mask with nearest-neighbour interpolation and zero padding
        rot_mask = cv2.warpAffine(
            mask,
            M,
            (new_w, new_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    return rot_img, rot_mask


def letterbox_to_square(
    image_bgr: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    pad_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Pads an image to a square preserving aspect ratio and resizes to target_size.

    Returns:
        RGB image of shape (target_size[0], target_size[1], 3) as uint8.
    """
    if image_bgr is None or image_bgr.size == 0:
        return np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)

    h, w = image_bgr.shape[:2]
    max_side = max(h, w)

    # Create square canvas
    square = np.full((max_side, max_side, 3), pad_color, dtype=np.uint8)
    top = (max_side - h) // 2
    left = (max_side - w) // 2
    square[top : top + h, left : left + w] = image_bgr

    # Resize to target 224x224
    resized = cv2.resize(square, target_size, interpolation=cv2.INTER_LINEAR)
    # Convert BGR to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb


def letterbox_mask_to_square(
    mask: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Pads a binary mask to square preserving aspect ratio and resizes to target_size.

    Returns:
        Binary mask of shape (target_size[0], target_size[1]) as uint8 with nearest-neighbour.
    """
    if mask is None or mask.size == 0:
        return np.zeros(target_size, dtype=np.uint8)

    h, w = mask.shape[:2]
    max_side = max(h, w)

    square = np.zeros((max_side, max_side), dtype=np.uint8)
    top = (max_side - h) // 2
    left = (max_side - w) // 2
    square[top : top + h, left : left + w] = mask

    resized_mask = cv2.resize(square, target_size, interpolation=cv2.INTER_NEAREST)
    return resized_mask


def normalize_imagenet(rgb_image: np.ndarray) -> np.ndarray:
    """Normalizes an RGB uint8 image using ImageNet mean and std.

    Returns:
        Float32 array of shape (3, H, W).
    """
    img_float = rgb_image.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    normalized = (img_float - mean) / std
    return np.transpose(normalized, (2, 0, 1))


class RotationAugmentor:
    """Configurable multi-angle rotation augmentor."""

    def __init__(
        self,
        fixed_angles: Optional[List[float]] = None,
        perturbation_range_deg: float = 5.0,
        random_rotation_range_deg: Tuple[float, float] = (0.0, 360.0),
        mode: str = "combined",  # 'fixed', 'random', 'perturbed_fixed', 'combined'
        prob_fixed_angle: float = 0.50,
        random_seed: Optional[int] = None,
    ):
        self.fixed_angles = fixed_angles or list(DEFAULT_FIXED_ANGLES)
        self.perturbation_range_deg = perturbation_range_deg
        self.random_rotation_range_deg = random_rotation_range_deg
        self.mode = mode
        self.prob_fixed_angle = prob_fixed_angle
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)

    def sample_angle(self, override_mode: Optional[str] = None) -> float:
        """Samples an angle according to the selected mode."""
        active_mode = override_mode or self.mode

        if active_mode == "fixed":
            return float(random.choice(self.fixed_angles))

        elif active_mode == "perturbed_fixed":
            base_angle = random.choice(self.fixed_angles)
            perturbation = random.uniform(
                -self.perturbation_range_deg, self.perturbation_range_deg
            )
            return float((base_angle + perturbation) % 360.0)

        elif active_mode == "random":
            return float(
                random.uniform(
                    self.random_rotation_range_deg[0], self.random_rotation_range_deg[1]
                )
            )

        elif active_mode == "combined":
            if random.random() < self.prob_fixed_angle:
                # Perturbed fixed angle
                base_angle = random.choice(self.fixed_angles)
                perturbation = random.uniform(
                    -self.perturbation_range_deg, self.perturbation_range_deg
                )
                return float((base_angle + perturbation) % 360.0)
            else:
                # Full 0-360 random angle
                return float(
                    random.uniform(
                        self.random_rotation_range_deg[0], self.random_rotation_range_deg[1]
                    )
                )

        # Fallback
        return 0.0

    def rotate(
        self,
        image_bgr: np.ndarray,
        mask: Optional[np.ndarray] = None,
        angle_deg: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        """Applies rotation around center with canvas expansion."""
        angle = self.sample_angle() if angle_deg is None else float(angle_deg)
        rot_img, rot_mask = rotate_crop_and_mask(
            image_bgr, mask=mask, angle_deg=angle, border_mode=cv2.BORDER_REFLECT_101
        )
        return rot_img, rot_mask, angle


class QualityAwareAugmentor:
    """Comprehensive, quality-aware training-only augmentor.

    Combines multi-angle rotation with conservative spatial and photometric transformations.
    Applies transformations probabilistically to avoid over-distorting morphology cues.
    """

    def __init__(
        self,
        rotation_augmentor: Optional[RotationAugmentor] = None,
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
        self.rotator = rotation_augmentor or RotationAugmentor(random_seed=random_seed)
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

        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)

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

        # 1. Multi-angle Rotation
        img, msk, applied_angle = self.rotator.rotate(img, mask=msk, angle_deg=angle_deg)
        log["rotation_deg"] = round(applied_angle, 2)

        # 2. Random Flips (aligned image and mask)
        if self.h_flip and random.random() < 0.5:
            img = cv2.flip(img, 1)
            if msk is not None:
                msk = cv2.flip(msk, 1)
            log["h_flip"] = True
        else:
            log["h_flip"] = False

        if self.v_flip and random.random() < 0.5:
            img = cv2.flip(img, 0)
            if msk is not None:
                msk = cv2.flip(msk, 0)
            log["v_flip"] = True
        else:
            log["v_flip"] = False

        # 3. Small Translation & Scale (probabilistic, p=0.35)
        if random.random() < 0.35:
            h, w = img.shape[:2]
            scale_factor = 1.0 + random.uniform(-self.max_scale, self.max_scale)
            dx = random.uniform(-self.max_translation, self.max_translation) * w
            dy = random.uniform(-self.max_translation, self.max_translation) * h

            M_affine = np.array([
                [scale_factor, 0, dx + (1 - scale_factor) * w / 2],
                [0, scale_factor, dy + (1 - scale_factor) * h / 2],
            ], dtype=np.float32)

            img = cv2.warpAffine(img, M_affine, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            if msk is not None:
                msk = cv2.warpAffine(msk, M_affine, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            log["affine_scale"] = round(scale_factor, 3)
            log["affine_translation"] = (round(dx, 1), round(dy, 1))

        # 4. Photometric transforms (Image only, never distorts mask)
        # 4a. Brightness & Contrast (p=0.40)
        if random.random() < 0.40:
            alpha = random.uniform(1.0 - self.contrast_jitter, 1.0 + self.contrast_jitter)
            beta = random.uniform(-self.brightness_jitter, self.brightness_jitter) * 255.0
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            log["contrast_alpha"] = round(alpha, 3)
            log["brightness_beta"] = round(beta, 1)

        # 4b. Gamma adjustment (p=0.25)
        if random.random() < 0.25:
            gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
            inv_gamma = 1.0 / gamma
            lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
            img = cv2.LUT(img, lut)
            log["gamma"] = round(gamma, 3)

        # 4c. Subtle White Balance variation (channel scaling, p=0.20)
        if random.random() < 0.20:
            scales = np.random.uniform(1.0 - self.white_balance_jitter, 1.0 + self.white_balance_jitter, size=3)
            img = np.clip(img.astype(np.float32) * scales.reshape(1, 1, 3), 0, 255).astype(np.uint8)
            log["wb_channel_scales"] = [round(s, 3) for s in scales]

        # 4d. Mild Gaussian blur (p=0.15)
        if random.random() < self.gaussian_blur_prob:
            img = cv2.GaussianBlur(img, (3, 3), 0)
            log["gaussian_blur"] = True

        # 4e. Sensor noise (p=0.15)
        if random.random() < self.sensor_noise_prob:
            noise = np.random.normal(0, self.sensor_noise_sigma, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            log["sensor_noise_sigma"] = self.sensor_noise_sigma

        # 4f. JPEG compression simulation (p=0.15)
        if random.random() < self.jpeg_compression_prob:
            q = random.randint(self.jpeg_quality_range[0], self.jpeg_quality_range[1])
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), q]
            _, enc = cv2.imencode(".jpg", img, encode_param)
            dec = cv2.imdecode(enc, 1)
            if dec is not None:
                img = dec
            log["jpeg_quality"] = q

        return img, msk, log


class GrainDataset(Dataset):
    """PyTorch Dataset loading preprocessed grain crops with multi-angle rotation awareness."""

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        split: str = "train",
        augmentor: Optional[QualityAwareAugmentor] = None,
        target_size: Tuple[int, int] = (224, 224),
    ):
        """
        Args:
            samples: List of record dictionaries containing 'crop_path' and 'variety_label'.
            split: 'train', 'val', or 'test'.
            augmentor: Optional QualityAwareAugmentor. Only active when split == 'train'.
            target_size: Output image dimension (224, 224).
        """
        self.samples = samples
        self.split = split
        self.target_size = target_size
        self.augmentor = augmentor if split == "train" else None
        self.label_to_idx = {"Basmati": 0, "Kolam": 1}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        item = self.samples[idx]
        crop_path = item["crop_path"]
        label_str = item["variety_label"]
        image_id = item["image_id"]

        img_bgr = cv2.imread(crop_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Grain crop not found: {crop_path}")

        # Training-only augmentation
        if self.augmentor is not None:
            res = self.augmentor.augment(img_bgr)
            img_bgr = res[0] if isinstance(res, tuple) else res

        # Deterministic aspect-ratio preserving letterbox to 224x224
        rgb_square = letterbox_to_square(img_bgr, target_size=self.target_size)
        tensor_norm = torch.from_numpy(normalize_imagenet(rgb_square))
        label_idx = self.label_to_idx.get(label_str, -1)
        return tensor_norm, label_idx, image_id


class ImageAugmentor(QualityAwareAugmentor):
    """Backward compatibility wrapper for Phase 2 test suite."""

    def augment(self, image_bgr: np.ndarray, mask: Optional[np.ndarray] = None):
        res = super().augment(image_bgr, mask=mask)
        if mask is None:
            return res[0]
        return res
