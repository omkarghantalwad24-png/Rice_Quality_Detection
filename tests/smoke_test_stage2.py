"""Phase 5 Stage 2 Smoke Tests.

Validates:
- Smoke Test 1: Imports and Environment
- Smoke Test 2: Pretrained Weight Loading & Architecture
- Smoke Test 3: Crop Preprocessing & Letterbox Idempotency
- Smoke Test 4: Forward Pass & Feature Embedding Extraction
- Smoke Test 5: Hybrid Fusion Dimension Check
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet50_Weights, resnet50

from src.preprocessing.cnn_prep import letterbox_to_square, normalize_imagenet


def run_smoke_tests():
    print("=================================================================")
    print("         DhanyaDrishti AI — Phase 5 Stage 2 Smoke Tests          ")
    print("=================================================================")
    
    results = {}

    # -----------------------------------------------------------------
    # Smoke Test 1: Imports and Environment
    # -----------------------------------------------------------------
    print("\n[Smoke Test 1] Verifying Imports and Environment...")
    t0 = time.time()
    try:
        py_ver = sys.version.split()[0]
        torch_ver = torch.__version__
        tv_ver = torchvision.__version__
        cuda_avail = torch.cuda.is_available()

        print(f"  Python version: {py_ver}")
        print(f"  PyTorch version: {torch_ver}")
        print(f"  Torchvision version: {tv_ver}")
        print(f"  CUDA Available: {cuda_avail}")

        assert torch_ver == "2.9.0+cpu", f"Unexpected torch version: {torch_ver}"
        assert tv_ver == "0.24.0+cpu", f"Unexpected torchvision version: {tv_ver}"
        assert cuda_avail is False, "Expected CPU-only environment but CUDA was available"
        
        results["Smoke Test 1 (Imports & Environment)"] = ("PASSED", f"torch={torch_ver}, torchvision={tv_ver}, cpu-only")
        print("  => Smoke Test 1: PASSED")
    except Exception as e:
        results["Smoke Test 1 (Imports & Environment)"] = ("FAILED", str(e))
        print(f"  => Smoke Test 1: FAILED ({e})")

    # -----------------------------------------------------------------
    # Smoke Test 2: Weight Loading and Architecture
    # -----------------------------------------------------------------
    print("\n[Smoke Test 2] Instantiating ResNet50 with IMAGENET1K_V2 weights...")
    t0 = time.time()
    try:
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.eval()

        param_count = sum(p.numel() for p in model.parameters())
        print(f"  Weight enum: {weights}")
        print(f"  Total parameters: {param_count:,}")
        
        expected_params = 25557032
        assert param_count == expected_params, f"Parameter count mismatch: {param_count} != {expected_params}"
        assert not model.training, "Model should be in eval() mode"

        results["Smoke Test 2 (Weight Loading & Architecture)"] = ("PASSED", f"params={param_count:,}, eval_mode=True")
        print("  => Smoke Test 2: PASSED")
    except Exception as e:
        results["Smoke Test 2 (Weight Loading & Architecture)"] = ("FAILED", str(e))
        print(f"  => Smoke Test 2: FAILED ({e})")

    # -----------------------------------------------------------------
    # Smoke Test 3: Crop Preprocessing & Letterbox Idempotency
    # -----------------------------------------------------------------
    print("\n[Smoke Test 3] Checking Crop Preprocessing & Letterbox Idempotency...")
    try:
        sample_crop_path = PROJECT_ROOT / "artifacts" / "phase2" / "cnn_crops" / "BASMATI_0001_cnn.png"
        assert sample_crop_path.is_file(), f"Sample crop missing: {sample_crop_path}"

        img_bgr = cv2.imread(str(sample_crop_path))
        assert img_bgr is not None, "Failed to decode crop image"
        print(f"  Loaded crop: {sample_crop_path.name}, shape={img_bgr.shape}, dtype={img_bgr.dtype}")
        assert img_bgr.shape == (224, 224, 3), f"Unexpected raw crop shape: {img_bgr.shape}"

        # Idempotency check: letterbox_to_square on 224x224 must yield exact bitwise RGB
        rgb_direct = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        rgb_letter = letterbox_to_square(img_bgr, target_size=(224, 224))
        max_diff = int(np.max(np.abs(rgb_direct.astype(int) - rgb_letter.astype(int))))
        print(f"  Letterbox idempotency max pixel diff: {max_diff}")
        assert max_diff == 0, f"Letterbox modified an already-square 224x224 crop (max_diff={max_diff})"

        # ImageNet normalization and tensor construction
        tensor_norm = torch.from_numpy(normalize_imagenet(rgb_letter)).unsqueeze(0)  # (1, 3, 224, 224)
        print(f"  Normalized tensor shape: {tensor_norm.shape}, dtype={tensor_norm.dtype}")
        print(f"  Value range: [{tensor_norm.min():.4f}, {tensor_norm.max():.4f}]")
        assert tensor_norm.shape == (1, 3, 224, 224)
        assert tensor_norm.dtype == torch.float32

        results["Smoke Test 3 (Crop Preprocessing & Letterbox)"] = ("PASSED", f"max_diff={max_diff}, tensor_shape={tuple(tensor_norm.shape)}")
        print("  => Smoke Test 3: PASSED")
    except Exception as e:
        results["Smoke Test 3 (Crop Preprocessing & Letterbox)"] = ("FAILED", str(e))
        print(f"  => Smoke Test 3: FAILED ({e})")

    # -----------------------------------------------------------------
    # Smoke Test 4: Forward Pass & Feature Embedding Extraction
    # -----------------------------------------------------------------
    print("\n[Smoke Test 4] Testing Forward Pass & Feature Embedding Extraction...")
    try:
        # Replace fc with Identity to get 2048-d pooled features
        model.fc = nn.Identity()

        # Batch 1 forward pass
        t_start = time.time()
        with torch.no_grad():
            emb_1 = model(tensor_norm)
        t_fwd_1 = (time.time() - t_start) * 1000

        print(f"  Batch 1 output shape: {emb_1.shape}, dtype={emb_1.dtype}, latency={t_fwd_1:.1f} ms")
        assert emb_1.shape == (1, 2048), f"Expected (1, 2048), got {emb_1.shape}"
        assert not torch.isnan(emb_1).any(), "Embedding contains NaN values"
        assert not torch.isinf(emb_1).any(), "Embedding contains Inf values"

        # Batch 4 forward pass
        batch_4 = torch.cat([tensor_norm] * 4, dim=0)  # (4, 3, 224, 224)
        with torch.no_grad():
            emb_4 = model(batch_4)
        print(f"  Batch 4 output shape: {emb_4.shape}, dtype={emb_4.dtype}")
        assert emb_4.shape == (4, 2048), f"Expected (4, 2048), got {emb_4.shape}"

        results["Smoke Test 4 (Forward Pass & Embeddings)"] = ("PASSED", f"out_shape={tuple(emb_1.shape)}, latency={t_fwd_1:.1f}ms")
        print("  => Smoke Test 4: PASSED")
    except Exception as e:
        results["Smoke Test 4 (Forward Pass & Embeddings)"] = ("FAILED", str(e))
        print(f"  => Smoke Test 4: FAILED ({e})")

    # -----------------------------------------------------------------
    # Smoke Test 5: Hybrid Fusion Dimension Check
    # -----------------------------------------------------------------
    print("\n[Smoke Test 5] Testing Hybrid Feature Fusion Interface...")
    try:
        # L2-normalize 2048-d embedding
        emb_norm = F.normalize(emb_1, p=2, dim=1)
        norm_val = torch.norm(emb_norm, p=2, dim=1).item()
        print(f"  L2-norm of normalized embedding: {norm_val:.6f}")
        assert abs(norm_val - 1.0) < 1e-5, f"L2 norm not unit: {norm_val}"

        # 9 standardized morphology features
        morph_mock = torch.randn((1, 9), dtype=torch.float32)

        # Concatenate: [1, 2048] + [1, 9] -> [1, 2057]
        fused = torch.cat([emb_norm, morph_mock], dim=1)
        print(f"  Fused hybrid vector shape: {fused.shape}")
        assert fused.shape == (1, 2057), f"Expected (1, 2057), got {fused.shape}"

        # Feed to mock linear head (2057 -> 2)
        head = nn.Linear(2057, 2)
        logits = head(fused)
        probs = F.softmax(logits, dim=1)
        print(f"  Classification head output logits: {logits.shape}, probs: {probs.shape}")
        assert logits.shape == (1, 2), f"Expected logits (1, 2), got {logits.shape}"
        assert probs.shape == (1, 2), f"Expected probs (1, 2), got {probs.shape}"
        assert abs(probs.sum().item() - 1.0) < 1e-5

        results["Smoke Test 5 (Hybrid Fusion Interface)"] = ("PASSED", f"fused_shape={tuple(fused.shape)}, logits_shape={tuple(logits.shape)}")
        print("  => Smoke Test 5: PASSED")
    except Exception as e:
        results["Smoke Test 5 (Hybrid Fusion Interface)"] = ("FAILED", str(e))
        print(f"  => Smoke Test 5: FAILED ({e})")

    print("\n=================================================================")
    print("                    Smoke Test Summary Table                     ")
    print("=================================================================")
    all_passed = True
    for test_name, (status, detail) in results.items():
        print(f"  {test_name:<45}: {status:<8} ({detail})")
        if status != "PASSED":
            all_passed = False
    print("=================================================================")
    print(f"OVERALL STATUS: {'ALL 5 PASSED' if all_passed else 'SOME FAILED'}")
    return all_passed


if __name__ == "__main__":
    success = run_smoke_tests()
    sys.exit(0 if success else 1)
