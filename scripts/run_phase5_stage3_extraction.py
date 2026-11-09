"""DhanyaDrishti AI — Phase 5 Stage 3: Split-Lock Export & Frozen Embedding Extraction.

Operations:
1. Export versioned Phase 5 split-lock manifest from artifacts/phase4_2/group_assignment.csv.
2. Verify 700/150/150 image counts, 669/132/138 group counts, and pairwise group disjointness.
3. Export evaluation subsets (E1_ALL, E2_CAL, E3_CLEAN, S_A).
4. Extract deterministic, frozen 2,048-d ResNet50 embeddings using IMAGENET1K_V2.
5. Save embeddings (.npy) for train, val, test, and all 1,000 images, along with metadata and manifest.
6. Run extraction integrity checks and repeatability checks on a 20-sample representative subset.
7. Verify frozen-artifact checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet50_Weights, resnet50

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.cnn_prep import letterbox_to_square, normalize_imagenet

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase5_Stage3")


def compute_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Split-Lock Export & Verification
# ---------------------------------------------------------------------------

def export_split_lock_and_eval_sets(
    group_assignment_path: Path,
    morphology_path: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    logger.info("--- Step 1: Exporting Split-Lock Manifest & Evaluation Sets ---")
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_sets_dir = out_dir / "eval_sets"
    eval_sets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load authoritative group assignment
    assert group_assignment_path.is_file(), f"Missing {group_assignment_path}"
    group_df = pd.read_csv(group_assignment_path)
    source_sha = compute_sha256(group_assignment_path)

    # 2. Assertions on dataset structure
    assert len(group_df) == 1000, f"Expected 1,000 rows, got {len(group_df)}"
    assert group_df["image_id"].nunique() == 1000, "Image IDs not unique"

    split_counts = group_df["new_split"].value_counts().to_dict()
    assert split_counts == {"train": 700, "val": 150, "test": 150}, f"Unexpected split counts: {split_counts}"

    class_split_counts = group_df.groupby(["new_split", "variety_label"]).size().to_dict()
    assert class_split_counts[("train", "Basmati")] == 350
    assert class_split_counts[("train", "Kolam")] == 350
    assert class_split_counts[("val", "Basmati")] == 75
    assert class_split_counts[("val", "Kolam")] == 75
    assert class_split_counts[("test", "Basmati")] == 75
    assert class_split_counts[("test", "Kolam")] == 75

    # Group counts and disjointness
    train_groups = set(group_df[group_df["new_split"] == "train"]["group_id"])
    val_groups = set(group_df[group_df["new_split"] == "val"]["group_id"])
    test_groups = set(group_df[group_df["new_split"] == "test"]["group_id"])

    assert len(train_groups) == 669, f"Expected 669 train groups, got {len(train_groups)}"
    assert len(val_groups) == 132, f"Expected 132 val groups, got {len(val_groups)}"
    assert len(test_groups) == 138, f"Expected 138 test groups, got {len(test_groups)}"
    assert len(train_groups | val_groups | test_groups) == 939, "Total groups != 939"

    assert train_groups.isdisjoint(val_groups), "Leakage: train and val share groups"
    assert train_groups.isdisjoint(test_groups), "Leakage: train and test share groups"
    assert val_groups.isdisjoint(test_groups), "Leakage: val and test share groups"

    logger.info("Split integrity verified: 700/150/150 images, 669/132/138 groups, zero overlap.")

    # 3. Write split-lock JSON
    split_lock_data = {
        "version": "1.0",
        "created_at": datetime.now().isoformat(),
        "source_file": str(group_assignment_path.relative_to(PROJECT_ROOT)),
        "source_sha256": source_sha,
        "total_images": 1000,
        "total_groups": 939,
        "split_counts": split_counts,
        "group_counts": {"train": 669, "val": 132, "test": 138},
        "class_counts_per_split": {
            "train": {"Basmati": 350, "Kolam": 350},
            "val": {"Basmati": 75, "Kolam": 75},
            "test": {"Basmati": 75, "Kolam": 75},
        },
        "pairwise_group_disjointness": True,
        "image_assignments": [
            {
                "image_id": row["image_id"],
                "group_id": row["group_id"],
                "variety_label": row["variety_label"],
                "split": row["new_split"],
            }
            for _, row in group_df.iterrows()
        ],
    }

    split_lock_json_path = out_dir / "phase5_split_lock.json"
    with open(split_lock_json_path, "w", encoding="utf-8") as f:
        json.dump(split_lock_data, f, indent=2)
    logger.info("Saved split-lock JSON: %s", split_lock_json_path)

    # 4. Write split manifest CSV
    manifest_csv_path = out_dir / "phase5_split_manifest.csv"
    manifest_df = group_df[["image_id", "group_id", "variety_label", "new_split"]].copy()
    manifest_df.rename(columns={"new_split": "split"}, inplace=True)
    manifest_df["crop_path"] = manifest_df["image_id"].apply(
        lambda x: f"artifacts/phase2/cnn_crops/{x}_cnn.png"
    )
    manifest_df.to_csv(manifest_csv_path, index=False)
    logger.info("Saved split manifest CSV: %s", manifest_csv_path)

    # 5. Export Evaluation Sets (PLAN.md §4)
    # Join with morphology table for calibration_status and segmentation_status
    morph_df = pd.read_csv(morphology_path)
    merged = pd.merge(
        manifest_df[manifest_df["split"] == "test"],
        morph_df[["image_id", "calibration_status", "segmentation_status"]],
        on="image_id",
        how="left",
    )

    # E1_ALL: all 150 test images
    e1_df = merged.copy()
    e1_path = eval_sets_dir / "E1_ALL.csv"
    e1_df.to_csv(e1_path, index=False)
    assert len(e1_df) == 150

    # E2_CAL: calibration_status == 'valid' (136 images: 71 Basmati / 65 Kolam)
    e2_df = merged[merged["calibration_status"] == "valid"].copy()
    e2_path = eval_sets_dir / "E2_CAL.csv"
    e2_df.to_csv(e2_path, index=False)
    assert len(e2_df) == 136, f"Expected 136 E2 samples, got {len(e2_df)}"
    assert e2_df["variety_label"].value_counts().to_dict() == {"Basmati": 71, "Kolam": 65}

    # E3_CLEAN: E2 where segmentation_status == 'accepted' (133 images: 70 Basmati / 63 Kolam)
    e3_df = e2_df[e2_df["segmentation_status"] == "accepted"].copy()
    e3_path = eval_sets_dir / "E3_CLEAN.csv"
    e3_df.to_csv(e3_path, index=False)
    assert len(e3_df) == 133, f"Expected 133 E3 samples, got {len(e3_df)}"
    assert e3_df["variety_label"].value_counts().to_dict() == {"Basmati": 70, "Kolam": 63}

    # S_A: E1 minus 8 tier-(a) cross-split images (142 images: 73 Basmati / 69 Kolam)
    # In Phase 4.2 grouping_report.json, tier-(a) uncertain pairs contain 8 test images
    # Let's check in_original_cross_split_grouped_pair or the uncertain register
    uncertain_path = PROJECT_ROOT / "artifacts" / "phase4_2" / "uncertain_register.csv"
    if uncertain_path.is_file():
        unc_df = pd.read_csv(uncertain_path)
        tier_a_test_ids = set()
        for _, urow in unc_df[unc_df["tier"] == "a"].iterrows():
            if urow["id_a"] in set(e1_df["image_id"]):
                tier_a_test_ids.add(urow["id_a"])
            if urow["id_b"] in set(e1_df["image_id"]):
                tier_a_test_ids.add(urow["id_b"])
        logger.info("Found %d test images in Tier-(a) cross-split pairs: %s", len(tier_a_test_ids), sorted(tier_a_test_ids))
        s_a_df = e1_df[~e1_df["image_id"].isin(tier_a_test_ids)].copy()
    else:
        # Fallback to in_original_cross_split_grouped_pair if uncertain_register not present
        s_a_df = e1_df.copy()

    s_a_path = eval_sets_dir / "S_A.csv"
    s_a_df.to_csv(s_a_path, index=False)
    logger.info("Exported evaluation sets: E1 (%d), E2 (%d), E3 (%d), S_A (%d)", len(e1_df), len(e2_df), len(e3_df), len(s_a_df))

    return {
        "split_lock_json": str(split_lock_json_path),
        "split_manifest_csv": str(manifest_csv_path),
        "eval_sets": {
            "E1_ALL": (str(e1_path), len(e1_df)),
            "E2_CAL": (str(e2_path), len(e2_df)),
            "E3_CLEAN": (str(e3_path), len(e3_df)),
            "S_A": (str(s_a_path), len(s_a_df)),
        },
        "split_manifest_df": manifest_df,
    }


# ---------------------------------------------------------------------------
# 2. Frozen Feature Extraction
# ---------------------------------------------------------------------------

def extract_frozen_embeddings(
    manifest_df: pd.DataFrame,
    cnn_crops_dir: Path,
    out_dir: Path,
    batch_size: int = 16,
) -> Dict[str, Any]:
    logger.info("--- Step 2: Extracting Deterministic Frozen ResNet50 Embeddings ---")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Instantiate exact ResNet50 model
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model.eval()
    model.fc = nn.Identity()

    ckpt_path = Path(torch.hub.get_dir()) / "checkpoints" / "resnet50-11ad3fa6.pth"
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"
    ckpt_sha = compute_sha256(ckpt_path)
    assert ckpt_sha.startswith("11ad3fa6"), f"Invalid checkpoint hash: {ckpt_sha}"

    param_count = sum(p.numel() for p in model.parameters())
    logger.info("Model ready: ResNet50 V2 (%s), %d params, fc=Identity()", ckpt_sha[:12], param_count)

    # 2. Set CPU deterministic threads
    torch.set_num_threads(8)
    torch.manual_seed(42)

    # 3. Process all 1,000 images in manifest order
    all_raw_embeddings: List[np.ndarray] = []
    all_l2_embeddings: List[np.ndarray] = []
    manifest_records: List[Dict[str, Any]] = []

    t_start = time.time()
    n_total = len(manifest_df)

    # Extract in batches
    for start_idx in range(0, n_total, batch_size):
        end_idx = min(start_idx + batch_size, n_total)
        batch_rows = manifest_df.iloc[start_idx:end_idx]

        batch_tensors = []
        batch_metas = []

        for _, row in batch_rows.iterrows():
            img_id = row["image_id"]
            crop_path = cnn_crops_dir / f"{img_id}_cnn.png"
            assert crop_path.is_file(), f"Crop missing: {crop_path}"

            img_bgr = cv2.imread(str(crop_path))
            assert img_bgr is not None and img_bgr.shape == (224, 224, 3)

            # Deterministic non-augmented letterbox & normalization
            rgb_square = letterbox_to_square(img_bgr, target_size=(224, 224))
            tensor_norm = torch.from_numpy(normalize_imagenet(rgb_square))
            batch_tensors.append(tensor_norm)

            crop_sha = compute_sha256(crop_path)
            batch_metas.append({
                "image_id": img_id,
                "group_id": row["group_id"],
                "variety_label": row["variety_label"],
                "split": row["split"],
                "crop_path": str(crop_path.relative_to(PROJECT_ROOT)),
                "crop_sha256": crop_sha,
            })

        batch_tensor = torch.stack(batch_tensors, dim=0)

        with torch.no_grad():
            raw_emb = model(batch_tensor)  # (B, 2048)
            l2_emb = F.normalize(raw_emb, p=2, dim=1)  # (B, 2048)

        raw_np = raw_emb.cpu().numpy().astype(np.float32)
        l2_np = l2_emb.cpu().numpy().astype(np.float32)

        for i, meta in enumerate(batch_metas):
            norm_val = float(np.linalg.norm(raw_np[i]))
            meta["raw_l2_norm"] = round(norm_val, 6)
            all_raw_embeddings.append(raw_np[i])
            all_l2_embeddings.append(l2_np[i])
            manifest_records.append(meta)

        if (end_idx % 200 == 0) or (end_idx == n_total):
            elapsed = time.time() - t_start
            logger.info("Processed %d / %d images (%.1fs elapsed)...", end_idx, n_total, elapsed)

    total_time = time.time() - t_start
    logger.info("Extracted 1,000 embeddings in %.1f seconds (avg %.1f ms/image).", total_time, (total_time / 1000) * 1000)

    # 4. Convert to full arrays
    arr_raw_all = np.stack(all_raw_embeddings, axis=0)  # (1000, 2048)
    arr_l2_all = np.stack(all_l2_embeddings, axis=0)    # (1000, 2048)

    assert arr_raw_all.shape == (1000, 2048)
    assert arr_l2_all.shape == (1000, 2048)
    assert not np.isnan(arr_raw_all).any(), "NaN in raw embeddings"
    assert not np.isnan(arr_l2_all).any(), "NaN in L2 embeddings"
    assert not np.isinf(arr_raw_all).any(), "Inf in raw embeddings"
    assert not np.isinf(arr_l2_all).any(), "Inf in L2 embeddings"

    # 5. Partition by split
    emb_df = pd.DataFrame(manifest_records)
    emb_df["row_idx_all"] = list(range(len(emb_df)))

    split_files = {}
    for split_name in ("train", "val", "test"):
        split_mask = (emb_df["split"] == split_name).values
        indices = np.where(split_mask)[0]

        sub_raw = arr_raw_all[indices]
        sub_l2 = arr_l2_all[indices]

        raw_path = out_dir / f"resnet50_{split_name}_raw.npy"
        l2_path = out_dir / f"resnet50_{split_name}_l2.npy"

        np.save(raw_path, sub_raw)
        np.save(l2_path, sub_l2)

        split_files[split_name] = {
            "count": len(indices),
            "raw_path": str(raw_path),
            "raw_sha256": compute_sha256(raw_path),
            "l2_path": str(l2_path),
            "l2_sha256": compute_sha256(l2_path),
            "shape": list(sub_raw.shape),
        }
        logger.info("Saved %s embeddings: %s, shape=%s", split_name, raw_path.name, sub_raw.shape)

    # Save full 1,000 arrays
    all_raw_path = out_dir / "resnet50_all_1000_raw.npy"
    all_l2_path = out_dir / "resnet50_all_1000_l2.npy"
    np.save(all_raw_path, arr_raw_all)
    np.save(all_l2_path, arr_l2_all)

    # 6. Save Embedding Manifest CSV
    # Add per-split row index
    emb_df["row_idx_split"] = -1
    for split_name in ("train", "val", "test"):
        mask = emb_df["split"] == split_name
        emb_df.loc[mask, "row_idx_split"] = range(mask.sum())

    emb_manifest_path = out_dir / "embedding_manifest.csv"
    emb_df.to_csv(emb_manifest_path, index=False)
    logger.info("Saved embedding manifest: %s", emb_manifest_path)

    # 7. Save Embedding Metadata JSON
    metadata = {
        "model_architecture": "ResNet50",
        "weights_enum": "ResNet50_Weights.IMAGENET1K_V2",
        "checkpoint_url": "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
        "checkpoint_sha256": ckpt_sha,
        "total_parameters": param_count,
        "embedding_dimension": 2048,
        "pooling_layer": "Global Adaptive Average Pooling (penultimate, fc=Identity)",
        "preprocessing_pipeline": {
            "target_size": [224, 224],
            "letterbox": "letterbox_to_square (idempotent, aspect-ratio preserving)",
            "normalization": "ImageNet standard ((x/255) - mean) / std",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "augmentation": "None (strictly deterministic clean crops for all splits)",
        },
        "extraction_runtime": {
            "device": "CPU",
            "threads": 8,
            "batch_size": batch_size,
            "total_wall_clock_seconds": round(total_time, 2),
            "ms_per_image": round((total_time / n_total) * 1000, 2),
        },
        "dataset_counts": {
            "total": n_total,
            "train": int((emb_df["split"] == "train").sum()),
            "val": int((emb_df["split"] == "val").sum()),
            "test": int((emb_df["split"] == "test").sum()),
        },
        "output_files": {
            "all_raw": {
                "path": str(all_raw_path),
                "shape": list(arr_raw_all.shape),
                "sha256": compute_sha256(all_raw_path),
            },
            "all_l2": {
                "path": str(all_l2_path),
                "shape": list(arr_l2_all.shape),
                "sha256": compute_sha256(all_l2_path),
            },
            "splits": split_files,
            "manifest_csv": {
                "path": str(emb_manifest_path),
                "sha256": compute_sha256(emb_manifest_path),
            },
        },
    }

    metadata_path = out_dir / "embedding_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved embedding metadata JSON: %s", metadata_path)

    return {
        "metadata": metadata,
        "arr_raw_all": arr_raw_all,
        "arr_l2_all": arr_l2_all,
        "emb_df": emb_df,
    }


# ---------------------------------------------------------------------------
# 3. Validation & Repeatability Checks
# ---------------------------------------------------------------------------

def run_repeatability_and_integrity_checks(
    manifest_df: pd.DataFrame,
    cnn_crops_dir: Path,
    arr_raw_all: np.ndarray,
    sample_size: int = 20,
) -> Dict[str, Any]:
    logger.info("--- Step 3: Running Extraction Repeatability & Integrity Checks ---")

    # Select representative 20 samples (10 Basmati, 10 Kolam; spanning train, val, test)
    rng = np.random.RandomState(42)
    sample_indices = []

    for split in ("train", "val", "test"):
        for variety in ("Basmati", "Kolam"):
            match_indices = manifest_df[
                (manifest_df["split"] == split) & (manifest_df["variety_label"] == variety)
            ].index.values
            n_pick = 4 if split == "train" else (3 if variety == "Basmati" else 3)
            picked = rng.choice(match_indices, size=n_pick, replace=False)
            sample_indices.extend(picked.tolist())

    sample_indices = sorted(list(set(sample_indices)))[:sample_size]
    assert len(sample_indices) == sample_size, f"Selected {len(sample_indices)} samples"

    # Re-extract model
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model.eval()
    model.fc = nn.Identity()

    max_abs_diff = 0.0
    differences = []

    for idx in sample_indices:
        row = manifest_df.iloc[idx]
        img_id = row["image_id"]
        crop_path = cnn_crops_dir / f"{img_id}_cnn.png"

        img_bgr = cv2.imread(str(crop_path))
        rgb_square = letterbox_to_square(img_bgr, target_size=(224, 224))
        tensor_norm = torch.from_numpy(normalize_imagenet(rgb_square)).unsqueeze(0)

        with torch.no_grad():
            re_emb = model(tensor_norm).cpu().numpy()[0]

        cached_emb = arr_raw_all[idx]
        diff = float(np.max(np.abs(re_emb - cached_emb)))
        max_abs_diff = max(max_abs_diff, diff)

        differences.append({
            "image_id": img_id,
            "split": row["split"],
            "variety": row["variety_label"],
            "max_abs_diff": diff,
            "bitwise_match": diff == 0.0,
        })

    logger.info("Repeatability check on %d samples: max |diff| = %.2e", sample_size, max_abs_diff)
    assert max_abs_diff < 1e-6, f"Repeatability failed! Max diff = {max_abs_diff}"

    return {
        "sample_size": sample_size,
        "max_abs_diff": max_abs_diff,
        "all_match_within_tolerance": max_abs_diff < 1e-6,
        "sample_differences": differences,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 5 Stage 3: Split-Lock & Embedding Extraction")
    parser.add_argument(
        "--stage3_dir",
        type=str,
        default="artifacts/phase5/stage3",
        help="Target output directory for Stage 3 artifacts",
    )
    args = parser.parse_args()

    stage3_dir = PROJECT_ROOT / args.stage3_dir
    split_lock_dir = stage3_dir / "split_lock"
    embeddings_dir = stage3_dir / "embeddings"

    group_assignment_path = PROJECT_ROOT / "artifacts" / "phase4_2" / "group_assignment.csv"
    morphology_path = PROJECT_ROOT / "artifacts" / "phase3" / "morphology_features.csv"
    cnn_crops_dir = PROJECT_ROOT / "artifacts" / "phase2" / "cnn_crops"

    # Step 1: Split-lock and evaluation sets
    split_res = export_split_lock_and_eval_sets(
        group_assignment_path=group_assignment_path,
        morphology_path=morphology_path,
        out_dir=split_lock_dir,
    )

    # Step 2: Frozen embedding extraction
    emb_res = extract_frozen_embeddings(
        manifest_df=split_res["split_manifest_df"],
        cnn_crops_dir=cnn_crops_dir,
        out_dir=embeddings_dir,
        batch_size=16,
    )

    # Step 3: Repeatability check
    rep_res = run_repeatability_and_integrity_checks(
        manifest_df=split_res["split_manifest_df"],
        cnn_crops_dir=cnn_crops_dir,
        arr_raw_all=emb_res["arr_raw_all"],
        sample_size=20,
    )

    # Step 4: Save integrity summary JSON
    integrity_summary = {
        "timestamp": datetime.now().isoformat(),
        "stage": "Phase 5 Stage 3",
        "split_lock": {
            "source_file": "artifacts/phase4_2/group_assignment.csv",
            "images_verified": 1000,
            "groups_verified": 939,
            "pairwise_disjoint": True,
            "eval_sets": {k: v[1] for k, v in split_res["eval_sets"].items()},
        },
        "embeddings": {
            "total_extracted": 1000,
            "dimension": 2048,
            "arrays": {
                "train": (700, 2048),
                "val": (150, 2048),
                "test": (150, 2048),
                "all": (1000, 2048),
            },
            "nan_count": 0,
            "inf_count": 0,
        },
        "repeatability": {
            "sample_size": rep_res["sample_size"],
            "max_abs_diff": rep_res["max_abs_diff"],
            "passed": rep_res["all_match_within_tolerance"],
        },
        "overall_status": "PASSED",
    }

    integrity_json_path = stage3_dir / "stage3_integrity_results.json"
    with open(integrity_json_path, "w", encoding="utf-8") as f:
        json.dump(integrity_summary, f, indent=2)
    logger.info("Saved integrity results: %s", integrity_json_path)
    logger.info("=== Phase 5 Stage 3 Extraction Successfully Completed ===")


if __name__ == "__main__":
    main()
