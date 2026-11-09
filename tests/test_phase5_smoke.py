"""Phase 5 Stage 2 PyTest Smoke Test Suite.

Automated regression smoke tests for:
- Smoke 1: Environment and Imports
- Smoke 2: Pretrained Weight Loading & Architecture
- Smoke 3: Crop Preprocessing & Letterbox Idempotency
- Smoke 4: Forward Pass & Feature Embedding Extraction
- Smoke 5: Hybrid Fusion Interface
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet50_Weights, resnet50

from src.preprocessing.cnn_prep import letterbox_to_square, normalize_imagenet

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestPhase5Stage2Smoke:
    """Automated Stage 2 Smoke Tests."""

    def test_smoke_1_imports_and_environment(self):
        assert torch.__version__ == "2.9.0+cpu"
        assert torchvision.__version__ == "0.24.0+cpu"
        assert torch.cuda.is_available() is False

    def test_smoke_2_weight_loading_and_architecture(self):
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.eval()

        param_count = sum(p.numel() for p in model.parameters())
        assert param_count == 25557032
        assert not model.training

    def test_smoke_3_crop_preprocessing_and_letterbox_idempotency(self):
        sample_crop_path = PROJECT_ROOT / "artifacts" / "phase2" / "cnn_crops" / "BASMATI_0001_cnn.png"
        assert sample_crop_path.is_file()

        img_bgr = cv2.imread(str(sample_crop_path))
        assert img_bgr is not None
        assert img_bgr.shape == (224, 224, 3)

        rgb_direct = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        rgb_letter = letterbox_to_square(img_bgr, target_size=(224, 224))
        max_diff = int(np.max(np.abs(rgb_direct.astype(int) - rgb_letter.astype(int))))
        assert max_diff == 0

        tensor_norm = torch.from_numpy(normalize_imagenet(rgb_letter)).unsqueeze(0)
        assert tensor_norm.shape == (1, 3, 224, 224)
        assert tensor_norm.dtype == torch.float32

    def test_smoke_4_forward_pass_and_feature_embeddings(self):
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.eval()
        model.fc = nn.Identity()

        sample_crop_path = PROJECT_ROOT / "artifacts" / "phase2" / "cnn_crops" / "BASMATI_0001_cnn.png"
        img_bgr = cv2.imread(str(sample_crop_path))
        rgb_letter = letterbox_to_square(img_bgr, target_size=(224, 224))
        tensor_norm = torch.from_numpy(normalize_imagenet(rgb_letter)).unsqueeze(0)

        with torch.no_grad():
            emb_1 = model(tensor_norm)

        assert emb_1.shape == (1, 2048)
        assert not torch.isnan(emb_1).any()
        assert not torch.isinf(emb_1).any()

        batch_4 = torch.cat([tensor_norm] * 4, dim=0)
        with torch.no_grad():
            emb_4 = model(batch_4)
        assert emb_4.shape == (4, 2048)

    def test_smoke_5_hybrid_fusion_interface(self):
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.eval()
        model.fc = nn.Identity()

        dummy_img = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            emb = model(dummy_img)

        emb_norm = F.normalize(emb, p=2, dim=1)
        assert abs(torch.norm(emb_norm, p=2, dim=1).item() - 1.0) < 1e-5

        morph_features = torch.randn(1, 9)
        fused = torch.cat([emb_norm, morph_features], dim=1)
        assert fused.shape == (1, 2057)

        head = nn.Linear(2057, 2)
        logits = head(fused)
        assert logits.shape == (1, 2)
        probs = F.softmax(logits, dim=1)
        assert probs.shape == (1, 2)
        assert abs(probs.sum().item() - 1.0) < 1e-5
