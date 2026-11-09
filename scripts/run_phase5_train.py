"""DhanyaDrishti AI — Phase 5: Stage 4/5 Training Script.

Executes the pre-registered training protocol for:
- S4a: F2a CNN linear probe (frozen embeddings + logistic regression)
- S4b: F2b CNN fine-tune (layer4 + fc, time-boxed)
- S5:  F3 Hybrid models (calibrated, shape, MLP exploratory)

Mandatory gates enforced before training:
1. Split-lock SHA-256 verification
2. Frozen-artifact checksum baseline
3. Test-isolation guards (code-level barriers)
4. Config file frozen timestamp

Usage:
    python scripts/run_phase5_train.py --stage s4a
    python scripts/run_phase5_train.py --stage s4b
    python scripts/run_phase5_train.py --stage s5
    python scripts/run_phase5_train.py --stage all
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

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid import (
    CLASS_TO_IDX,
    PHYSICAL_CALIBRATED_COLS,
    SHAPE_ONLY_COLS,
    build_hybrid_input,
    fit_scaler_train_only,
    load_embedding_manifest,
    load_embeddings_for_split,
    load_labels_for_split,
    train_f2a_probe,
    train_hybrid_logistic,
    train_hybrid_mlp,
    transform_morphology_with_scaler,
    verify_frozen_checksums,
    verify_split_lock,
)
from src.evaluation.phase5_eval import (
    compute_classification_metrics,
    compare_validation_results,
    format_seed_stability_report,
    save_validation_report,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("phase5_train")


def load_config(config_path: str = "configs/phase5_config.yaml") -> dict:
    """Load and return the frozen Phase 5 configuration."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def freeze_config(config: dict, config_path: str) -> str:
    """Stamp the config with a frozen_at timestamp and return its SHA-256."""
    config["frozen_at"] = datetime.now().isoformat()
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    sha = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
    logger.info("Config frozen at %s (SHA: %s)", config["frozen_at"], sha[:16])
    return sha


def run_pre_training_gates(config: dict) -> dict:
    """Run all pre-training verification gates.

    Returns:
        Gate results dict. Raises on failure.
    """
    gates = {}
    paths = config["paths"]

    # Gate 1: Split-lock verification
    logger.info("=" * 60)
    logger.info("GATE 1: Split-lock verification")
    expected_sha = config["split_lock"]["source_sha256"]
    lock = verify_split_lock(
        paths["split_lock_json"],
        expected_source_sha256=expected_sha,
    )
    gates["split_lock"] = "PASSED"
    logger.info("GATE 1: PASSED")

    # Gate 2: Frozen-artifact checksums
    logger.info("=" * 60)
    logger.info("GATE 2: Frozen-artifact checksums")
    preserved = config.get("preserved_inputs", [])
    checksums = verify_frozen_checksums(preserved, base_dir=".")
    missing = [p for p, h in checksums.items() if h == "FILE_NOT_FOUND"]
    if missing:
        logger.warning("Missing preserved inputs: %s", missing)
    gates["frozen_checksums"] = checksums
    gates["frozen_checksums_status"] = "PASSED" if not missing else "WARNING"
    logger.info("GATE 2: %s (%d files checked, %d missing)",
                gates["frozen_checksums_status"], len(checksums), len(missing))

    # Gate 3: Embedding integrity
    logger.info("=" * 60)
    logger.info("GATE 3: Embedding integrity")
    emb_meta_path = paths["embedding_metadata_json"]
    with open(emb_meta_path, "r") as f:
        emb_meta = json.load(f)
    assert emb_meta["embedding_dimension"] == 2048
    assert emb_meta["dataset_counts"]["total"] == 1000
    gates["embedding_integrity"] = "PASSED"
    logger.info("GATE 3: PASSED")

    return gates


# ---------------------------------------------------------------------------
# S4a: F2a CNN Linear Probe
# ---------------------------------------------------------------------------
def run_s4a(config: dict) -> dict:
    """Train F2a linear probes across all seeds."""
    logger.info("=" * 60)
    logger.info("STAGE S4a: F2a CNN Linear Probe")
    logger.info("=" * 60)

    paths = config["paths"]
    f2a_cfg = config["f2a_probe"]
    seeds = f2a_cfg["seeds"]
    c_grid = f2a_cfg["hyperparameters"]["C"]
    max_iter = f2a_cfg["hyperparameters"]["max_iter"]

    # Load embeddings (train + val only — test blocked by guard)
    train_emb = load_embeddings_for_split(paths["embeddings_dir"], "train")
    val_emb = load_embeddings_for_split(paths["embeddings_dir"], "val")

    # Load labels
    manifest = load_embedding_manifest(paths["embedding_manifest_csv"])
    train_labels, train_ids = load_labels_for_split(manifest, "train")
    val_labels, val_ids = load_labels_for_split(manifest, "val")

    logger.info("Train: %d embeddings, Val: %d embeddings", len(train_emb), len(val_emb))
    logger.info("C grid: %s, Seeds: %s", c_grid, seeds)

    seed_results = {}
    all_models = {}

    for seed in seeds:
        logger.info("-" * 40)
        logger.info("F2a Probe — Seed %d", seed)
        result = train_f2a_probe(
            train_emb, train_labels,
            val_emb, val_labels,
            c_grid=c_grid,
            max_iter=max_iter,
            seed=seed,
        )

        seed_results[seed] = result
        all_models[seed] = result["model"]

        logger.info("Seed %d: selected C=%.2f, val_BA=%.4f",
                     seed, result["selected_C"], result["best_val_balanced_accuracy"])

    # Save primary seed model
    models_dir = Path(paths["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        model_path = models_dir / f"probe_seed{seed}.joblib"
        joblib.dump(all_models[seed], str(model_path))
        logger.info("Saved: %s", model_path)

    # Stability report
    stability = format_seed_stability_report(
        {s: {"val_balanced_accuracy": r["best_val_balanced_accuracy"]}
         for s, r in seed_results.items()},
        metric="balanced_accuracy",
        model_name="F2a_probe",
    )

    # Selection report
    primary_seed = f2a_cfg["primary_seed"]
    primary_result = seed_results[primary_seed]

    report = {
        "stage": "S4a",
        "family": "F2a",
        "timestamp": datetime.now().isoformat(),
        "primary_seed": primary_seed,
        "selected_C": primary_result["selected_C"],
        "primary_val_balanced_accuracy": primary_result["best_val_balanced_accuracy"],
        "grid_results_primary": primary_result["grid_results"],
        "seed_stability": stability,
        "all_seed_results": {
            str(s): {
                "selected_C": r["selected_C"],
                "val_balanced_accuracy": r["best_val_balanced_accuracy"],
                "grid_results": r["grid_results"],
            }
            for s, r in seed_results.items()
        },
    }

    metrics_dir = Path(paths["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    save_validation_report(report, str(metrics_dir / "probe_val_selection.json"))

    return report


# ---------------------------------------------------------------------------
# S4b: F2b CNN Fine-tune
# ---------------------------------------------------------------------------
def run_s4b(config: dict) -> dict:
    """Train F2b fine-tuned CNN (time-boxed)."""
    logger.info("=" * 60)
    logger.info("STAGE S4b: F2b CNN Fine-tune (time-boxed)")
    logger.info("=" * 60)

    f2b_cfg = config["f2b_finetune"]
    paths = config["paths"]
    time_box_seconds = f2b_cfg["time_box_seconds"]
    seeds = f2b_cfg["seeds"]
    primary_seed = f2b_cfg["primary_seed"]

    start_time = time.time()
    seed_results = {}

    for seed in seeds:
        elapsed = time.time() - start_time
        remaining = time_box_seconds - elapsed
        if remaining < 300:  # Need at least 5 minutes for meaningful training
            logger.warning("Time box exceeded for seed %d (%.1f s elapsed, %.1f s remaining). Stopping.",
                           seed, elapsed, remaining)
            break

        logger.info("-" * 40)
        logger.info("F2b Fine-tune — Seed %d (%.1f s remaining)", seed, remaining)

        try:
            result = _train_single_finetune(config, seed, remaining)
            seed_results[seed] = result
            logger.info("Seed %d: val_BA=%.4f (epoch %d, %.1f s)",
                         seed, result["best_val_balanced_accuracy"],
                         result["best_epoch"], result["total_time_seconds"])
        except TimeoutError as e:
            logger.warning("Seed %d timed out: %s", seed, e)
            seed_results[seed] = {"status": "TIMED_OUT", "error": str(e)}
        except Exception as e:
            logger.error("Seed %d failed: %s", seed, e)
            seed_results[seed] = {"status": "FAILED", "error": str(e)}

    total_elapsed = time.time() - start_time

    # Save results
    models_dir = Path(paths["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    completed_seeds = {s: r for s, r in seed_results.items()
                       if isinstance(r, dict) and r.get("status") != "TIMED_OUT"
                       and r.get("status") != "FAILED"}

    for seed, result in completed_seeds.items():
        if "model_state_dict" in result:
            model_path = models_dir / f"finetune_seed{seed}.pt"
            torch.save(result["model_state_dict"], str(model_path))
            logger.info("Saved: %s", model_path)

    report = {
        "stage": "S4b",
        "family": "F2b",
        "timestamp": datetime.now().isoformat(),
        "time_box_seconds": time_box_seconds,
        "total_elapsed_seconds": round(total_elapsed, 1),
        "seeds_completed": list(completed_seeds.keys()),
        "seeds_attempted": list(seed_results.keys()),
        "primary_seed": primary_seed,
        "all_seed_results": {str(s): _safe_result(r) for s, r in seed_results.items()},
    }

    if completed_seeds:
        stability = format_seed_stability_report(
            {s: {"val_balanced_accuracy": r.get("best_val_balanced_accuracy", 0.0)}
             for s, r in completed_seeds.items()},
            metric="balanced_accuracy",
            model_name="F2b_finetune",
        )
        report["seed_stability"] = stability

        if primary_seed in completed_seeds:
            report["primary_val_balanced_accuracy"] = completed_seeds[primary_seed].get(
                "best_val_balanced_accuracy", 0.0)

    metrics_dir = Path(paths["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    save_validation_report(report, str(metrics_dir / "finetune_val_selection.json"))

    return report


def _safe_result(result: dict) -> dict:
    """Remove non-serializable items from result dict."""
    safe = {}
    for k, v in result.items():
        if k in ("model_state_dict", "model"):
            continue
        safe[k] = v
    return safe


def _train_single_finetune(config: dict, seed: int, time_remaining: float) -> dict:
    """Train a single fine-tune run with time limit."""
    from src.models.cnn import Phase5GrainDataset, create_phase5_augmentor, load_phase5_splits
    from torch.utils.data import DataLoader

    f2b_cfg = config["f2b_finetune"]
    paths = config["paths"]

    # Deterministic settings
    torch.manual_seed(seed)
    np.random.seed(seed)
    if hasattr(torch, "set_num_threads"):
        torch.set_num_threads(config["training"]["torch_threads"])

    # Load ResNet50 with IMAGENET1K_V2 weights
    from torchvision.models import resnet50, ResNet50_Weights
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

    # Freeze all layers except layer4 and fc
    for name, param in model.named_parameters():
        if not (name.startswith("layer4") or name.startswith("fc")):
            param.requires_grad = False

    # Replace fc with 2-way linear head
    model.fc = torch.nn.Linear(model.fc.in_features, 2)

    model.train()

    # Create datasets
    augmentor = create_phase5_augmentor(random_seed=seed)
    datasets = load_phase5_splits(
        group_assignment_path=paths["group_assignment_csv"],
        augmentor=augmentor,
        return_mask=False,
        include_morphology=False,
    )

    def _collate_cnn(batch):
        return {
            "image": torch.stack([b["image"] for b in batch]),
            "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        }

    train_loader = DataLoader(
        datasets["train"], batch_size=f2b_cfg["batch_size"],
        shuffle=True, num_workers=0, collate_fn=_collate_cnn,
    )
    val_loader = DataLoader(
        datasets["val"], batch_size=f2b_cfg["batch_size"],
        shuffle=False, num_workers=0, collate_fn=_collate_cnn,
    )

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=f2b_cfg["optimizer"]["lr"],
        weight_decay=f2b_cfg["optimizer"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=f2b_cfg["scheduler"]["T_max"],
    )

    # Loss with label smoothing
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=f2b_cfg["label_smoothing"],
    )

    # Training loop
    max_epochs = f2b_cfg["max_epochs"]
    patience = f2b_cfg["early_stopping"]["patience"]
    best_val_ba = -1.0
    best_epoch = 0
    best_state_dict = None
    patience_counter = 0
    epoch_logs = []
    start_time = time.time()

    for epoch in range(1, max_epochs + 1):
        elapsed = time.time() - start_time
        if elapsed > time_remaining:
            logger.warning("Time limit reached at epoch %d", epoch)
            raise TimeoutError(f"Time limit reached at epoch {epoch}")

        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch in train_loader:
            images = batch["image"].float()
            labels = batch["label"].long()

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(labels)
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(labels).sum().item()
            train_total += len(labels)

        scheduler.step()

        # Validate
        model.eval()
        val_preds = []
        val_trues = []
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].float()
                labels = batch["label"].long()
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * len(labels)
                _, predicted = outputs.max(1)
                val_preds.extend(predicted.numpy().tolist())
                val_trues.extend(labels.numpy().tolist())

        val_ba = balanced_accuracy_score(val_trues, val_preds)
        val_f1 = f1_score(val_trues, val_preds, average="macro")

        epoch_log = {
            "epoch": epoch,
            "train_loss": round(train_loss / max(train_total, 1), 4),
            "train_accuracy": round(train_correct / max(train_total, 1), 4),
            "val_balanced_accuracy": round(float(val_ba), 4),
            "val_macro_f1": round(float(val_f1), 4),
            "lr": round(scheduler.get_last_lr()[0], 8),
            "elapsed_seconds": round(elapsed, 1),
        }
        epoch_logs.append(epoch_log)

        logger.info("Epoch %d/%d: train_loss=%.4f, val_BA=%.4f, val_F1=%.4f (%.1fs)",
                     epoch, max_epochs,
                     epoch_log["train_loss"], val_ba, val_f1, elapsed)

        # Early stopping
        if val_ba > best_val_ba:
            best_val_ba = val_ba
            best_epoch = epoch
            best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping at epoch %d (patience=%d)", epoch, patience)
                break

    total_time = time.time() - start_time

    return {
        "seed": seed,
        "best_val_balanced_accuracy": round(float(best_val_ba), 6),
        "best_epoch": best_epoch,
        "total_epochs": epoch,
        "total_time_seconds": round(total_time, 1),
        "epoch_logs": epoch_logs,
        "model_state_dict": best_state_dict,
        "status": "COMPLETED",
    }


# ---------------------------------------------------------------------------
# S5: F3 Hybrid Models
# ---------------------------------------------------------------------------
def run_s5(config: dict) -> dict:
    """Train all F3 hybrid model variants."""
    logger.info("=" * 60)
    logger.info("STAGE S5: F3 Hybrid Models")
    logger.info("=" * 60)

    paths = config["paths"]
    f3_cfg = config["f3_hybrid"]
    morph_csv = paths["morphology_csv"]

    # Load embeddings
    train_emb = load_embeddings_for_split(paths["embeddings_dir"], "train")
    val_emb = load_embeddings_for_split(paths["embeddings_dir"], "val")

    # Load manifest
    manifest = load_embedding_manifest(paths["embedding_manifest_csv"])
    train_labels, train_ids = load_labels_for_split(manifest, "train")
    val_labels, val_ids = load_labels_for_split(manifest, "val")

    models_dir = Path(paths["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = Path(paths["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    all_reports = {}

    # -----------------------------------------------------------------------
    # F3 Primary: embedding + physical_calibrated
    # -----------------------------------------------------------------------
    logger.info("=" * 40)
    logger.info("F3 Primary: Hybrid Calibrated")
    primary_cfg = f3_cfg["primary"]

    # Fit scaler on train only
    cal_scaler, cal_train_ids, cal_fit_meta = fit_scaler_train_only(
        morph_csv, manifest, PHYSICAL_CALIBRATED_COLS, require_calibration=True,
    )
    joblib.dump(cal_scaler, str(models_dir / "morphology_scaler_calibrated.joblib"))
    logger.info("Calibrated scaler saved (fit on %d train rows)", cal_fit_meta["n_samples_fit"])

    # Transform train and val morphology
    cal_train_scaled, cal_train_elig, cal_train_excl = transform_morphology_with_scaler(
        cal_scaler, morph_csv, manifest, PHYSICAL_CALIBRATED_COLS, "train",
        require_calibration=True,
    )
    cal_val_scaled, cal_val_elig, cal_val_excl = transform_morphology_with_scaler(
        cal_scaler, morph_csv, manifest, PHYSICAL_CALIBRATED_COLS, "val",
        require_calibration=True,
    )

    logger.info("Calibrated train: %d eligible, %d excluded", len(cal_train_elig), len(cal_train_excl))
    logger.info("Calibrated val: %d eligible, %d excluded", len(cal_val_elig), len(cal_val_excl))

    # Build hybrid inputs
    cal_train_hybrid, _, cal_train_common = build_hybrid_input(
        train_emb, cal_train_scaled, train_ids, cal_train_elig,
    )
    cal_val_hybrid, _, cal_val_common = build_hybrid_input(
        val_emb, cal_val_scaled, val_ids, cal_val_elig,
    )

    # Align labels
    cal_train_y = np.array([CLASS_TO_IDX[manifest[manifest["image_id"] == iid]["variety_label"].values[0]]
                            for iid in cal_train_common])
    cal_val_y = np.array([CLASS_TO_IDX[manifest[manifest["image_id"] == iid]["variety_label"].values[0]]
                          for iid in cal_val_common])

    # Train across seeds
    cal_seed_results = {}
    c_grid = primary_cfg["hyperparameters"]["C"]
    for seed in primary_cfg["seeds"]:
        result = train_hybrid_logistic(
            cal_train_hybrid, cal_train_y,
            cal_val_hybrid, cal_val_y,
            c_grid=c_grid, seed=seed, name="hybrid_calibrated",
        )
        cal_seed_results[seed] = result
        if seed == primary_cfg["primary_seed"]:
            joblib.dump(result["model"], str(models_dir / "hybrid_primary.joblib"))

    cal_stability = format_seed_stability_report(
        {s: {"val_balanced_accuracy": r["best_val_balanced_accuracy"]}
         for s, r in cal_seed_results.items()},
        metric="balanced_accuracy",
        model_name="F3_hybrid_calibrated",
    )

    primary_result = cal_seed_results[primary_cfg["primary_seed"]]
    all_reports["hybrid_calibrated"] = {
        "variant": "hybrid_calibrated",
        "selected_C": primary_result["selected_C"],
        "primary_val_balanced_accuracy": primary_result["best_val_balanced_accuracy"],
        "input_dim": int(cal_train_hybrid.shape[1]),
        "train_samples": len(cal_train_common),
        "val_samples": len(cal_val_common),
        "train_excluded": len(cal_train_excl),
        "val_excluded": len(cal_val_excl),
        "scaler_fit_metadata": cal_fit_meta,
        "seed_stability": cal_stability,
        "grid_results_primary": primary_result["grid_results"],
        "all_seed_results": {
            str(s): {
                "selected_C": r["selected_C"],
                "val_balanced_accuracy": r["best_val_balanced_accuracy"],
            }
            for s, r in cal_seed_results.items()
        },
    }

    # -----------------------------------------------------------------------
    # F3 Shape variant: embedding + shape_only
    # -----------------------------------------------------------------------
    logger.info("=" * 40)
    logger.info("F3 Shape Variant: Hybrid Shape")
    shape_cfg = f3_cfg["shape_variant"]

    shape_scaler, shape_train_ids, shape_fit_meta = fit_scaler_train_only(
        morph_csv, manifest, SHAPE_ONLY_COLS, require_calibration=False,
    )
    joblib.dump(shape_scaler, str(models_dir / "morphology_scaler_shape.joblib"))

    shape_train_scaled, shape_train_elig, shape_train_excl = transform_morphology_with_scaler(
        shape_scaler, morph_csv, manifest, SHAPE_ONLY_COLS, "train",
        require_calibration=False,
    )
    shape_val_scaled, shape_val_elig, shape_val_excl = transform_morphology_with_scaler(
        shape_scaler, morph_csv, manifest, SHAPE_ONLY_COLS, "val",
        require_calibration=False,
    )

    shape_train_hybrid, _, shape_train_common = build_hybrid_input(
        train_emb, shape_train_scaled, train_ids, shape_train_elig,
    )
    shape_val_hybrid, _, shape_val_common = build_hybrid_input(
        val_emb, shape_val_scaled, val_ids, shape_val_elig,
    )

    shape_train_y = np.array([CLASS_TO_IDX[manifest[manifest["image_id"] == iid]["variety_label"].values[0]]
                              for iid in shape_train_common])
    shape_val_y = np.array([CLASS_TO_IDX[manifest[manifest["image_id"] == iid]["variety_label"].values[0]]
                            for iid in shape_val_common])

    shape_seed_results = {}
    for seed in shape_cfg["seeds"]:
        result = train_hybrid_logistic(
            shape_train_hybrid, shape_train_y,
            shape_val_hybrid, shape_val_y,
            c_grid=shape_cfg["hyperparameters"]["C"], seed=seed, name="hybrid_shape",
        )
        shape_seed_results[seed] = result
        if seed == shape_cfg["primary_seed"]:
            joblib.dump(result["model"], str(models_dir / "hybrid_shape.joblib"))

    shape_stability = format_seed_stability_report(
        {s: {"val_balanced_accuracy": r["best_val_balanced_accuracy"]}
         for s, r in shape_seed_results.items()},
        metric="balanced_accuracy",
        model_name="F3_hybrid_shape",
    )

    shape_primary = shape_seed_results[shape_cfg["primary_seed"]]
    all_reports["hybrid_shape"] = {
        "variant": "hybrid_shape",
        "selected_C": shape_primary["selected_C"],
        "primary_val_balanced_accuracy": shape_primary["best_val_balanced_accuracy"],
        "input_dim": int(shape_train_hybrid.shape[1]),
        "train_samples": len(shape_train_common),
        "val_samples": len(shape_val_common),
        "scaler_fit_metadata": shape_fit_meta,
        "seed_stability": shape_stability,
        "all_seed_results": {
            str(s): {
                "selected_C": r["selected_C"],
                "val_balanced_accuracy": r["best_val_balanced_accuracy"],
            }
            for s, r in shape_seed_results.items()
        },
    }

    # -----------------------------------------------------------------------
    # F3 Exploratory MLP
    # -----------------------------------------------------------------------
    logger.info("=" * 40)
    logger.info("F3 Exploratory: Hybrid MLP")
    mlp_cfg = f3_cfg["mlp_exploratory"]

    mlp_seed_results = {}
    hidden_grid = mlp_cfg["hyperparameters"]["hidden_layer_sizes"]
    for seed in mlp_cfg["seeds"]:
        result = train_hybrid_mlp(
            cal_train_hybrid, cal_train_y,
            cal_val_hybrid, cal_val_y,
            hidden_layer_sizes_grid=hidden_grid,
            max_iter=mlp_cfg["hyperparameters"]["max_iter"],
            seed=seed,
        )
        mlp_seed_results[seed] = result
        if seed == mlp_cfg["primary_seed"]:
            joblib.dump(result["model"], str(models_dir / "hybrid_mlp.joblib"))

    mlp_stability = format_seed_stability_report(
        {s: {"val_balanced_accuracy": r["best_val_balanced_accuracy"]}
         for s, r in mlp_seed_results.items()},
        metric="balanced_accuracy",
        model_name="F3_hybrid_mlp",
    )

    mlp_primary = mlp_seed_results[mlp_cfg["primary_seed"]]
    all_reports["hybrid_mlp"] = {
        "variant": "hybrid_mlp",
        "status": "exploratory",
        "selected_hidden_layer_sizes": mlp_primary["selected_hidden_layer_sizes"],
        "primary_val_balanced_accuracy": mlp_primary["best_val_balanced_accuracy"],
        "seed_stability": mlp_stability,
        "all_seed_results": {
            str(s): {
                "selected_hidden": r.get("selected_hidden_layer_sizes"),
                "val_balanced_accuracy": r["best_val_balanced_accuracy"],
            }
            for s, r in mlp_seed_results.items()
        },
    }

    # Save combined S5 report
    s5_report = {
        "stage": "S5",
        "family": "F3",
        "timestamp": datetime.now().isoformat(),
        "variants": all_reports,
    }
    save_validation_report(s5_report, str(metrics_dir / "hybrid_val_selection.json"))

    return s5_report


# ---------------------------------------------------------------------------
# F2 selection: F2a vs F2b
# ---------------------------------------------------------------------------
def run_f2_selection(config: dict) -> dict:
    """Select between F2a and F2b based on validation balanced accuracy."""
    logger.info("=" * 60)
    logger.info("F2 Selection: F2a vs F2b")
    logger.info("=" * 60)

    metrics_dir = Path(config["paths"]["metrics_dir"])

    # Load F2a results
    f2a_path = metrics_dir / "probe_val_selection.json"
    with open(f2a_path, "r") as f:
        f2a_report = json.load(f)
    f2a_ba = f2a_report.get("primary_val_balanced_accuracy", 0.0)

    # Load F2b results (may not exist if timed out)
    f2b_path = metrics_dir / "finetune_val_selection.json"
    f2b_ba = 0.0
    f2b_available = False
    if f2b_path.is_file():
        with open(f2b_path, "r") as f:
            f2b_report = json.load(f)
        f2b_ba = f2b_report.get("primary_val_balanced_accuracy", 0.0)
        f2b_available = len(f2b_report.get("seeds_completed", [])) > 0

    # Selection: higher val BA wins; tie → F2a
    tie_winner = config["f2_selection"]["tie_winner"]
    if f2b_available and f2b_ba > f2a_ba:
        selected = "F2b"
        selected_ba = f2b_ba
    else:
        selected = "F2a"
        selected_ba = f2a_ba

    selection = {
        "selected_cnn": selected,
        "f2a_val_ba": round(float(f2a_ba), 6),
        "f2b_val_ba": round(float(f2b_ba), 6) if f2b_available else None,
        "f2b_available": f2b_available,
        "tie_winner_rule": tie_winner,
        "reason": f"{selected} selected with val_BA={selected_ba:.4f}" +
                  (" (tie → F2a)" if f2a_ba == f2b_ba else ""),
    }

    save_validation_report(selection, str(metrics_dir / "f2_selection.json"))
    logger.info("F2 Selection: %s (F2a=%.4f, F2b=%s)",
                selected, f2a_ba,
                f"{f2b_ba:.4f}" if f2b_available else "N/A")

    return selection


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phase 5 Stage 4/5 Training")
    parser.add_argument("--stage", choices=["s4a", "s4b", "s5", "f2_select", "all"],
                        default="all", help="Which stage to run")
    parser.add_argument("--config", default="configs/phase5_config.yaml",
                        help="Path to Phase 5 config YAML")
    parser.add_argument("--skip-s4b", action="store_true",
                        help="Skip F2b fine-tuning (time-saving option)")
    args = parser.parse_args()

    os.chdir(str(PROJECT_ROOT))
    config = load_config(args.config)

    # Freeze config before any training
    config_sha = freeze_config(config, args.config)
    logger.info("Config SHA: %s", config_sha)

    # Pre-training gates
    gates = run_pre_training_gates(config)
    logger.info("All pre-training gates: %s",
                {k: v for k, v in gates.items() if isinstance(v, str)})

    # Record pre-training checksums
    pre_checksums = gates.get("frozen_checksums", {})

    results = {}

    if args.stage in ("s4a", "all"):
        results["s4a"] = run_s4a(config)

    if args.stage in ("s4b", "all") and not args.skip_s4b:
        results["s4b"] = run_s4b(config)

    if args.stage in ("f2_select", "all"):
        results["f2_selection"] = run_f2_selection(config)

    if args.stage in ("s5", "all"):
        results["s5"] = run_s5(config)

    # Post-training frozen-artifact verification
    logger.info("=" * 60)
    logger.info("POST-TRAINING: Frozen-artifact verification")
    post_checksums = verify_frozen_checksums(
        config.get("preserved_inputs", []), base_dir=".",
    )

    checksum_match = True
    for path in pre_checksums:
        if pre_checksums[path] != post_checksums.get(path, "MISSING"):
            logger.error("CHECKSUM MISMATCH: %s", path)
            checksum_match = False

    if checksum_match:
        logger.info("POST-TRAINING: All frozen-artifact checksums MATCH")
    else:
        logger.error("POST-TRAINING: CHECKSUM MISMATCH DETECTED — results may be invalid")

    # Save run summary
    run_summary = {
        "timestamp": datetime.now().isoformat(),
        "config_sha256": config_sha,
        "stages_run": list(results.keys()),
        "pre_training_gates": {k: v for k, v in gates.items() if isinstance(v, str)},
        "post_training_checksum_match": checksum_match,
        "pre_checksums": pre_checksums,
        "post_checksums": post_checksums,
    }

    summary_path = Path(config["paths"]["output_dir"]) / "stage4_5_run_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(run_summary, f, indent=2, default=str)
    logger.info("Run summary saved: %s", summary_path)

    logger.info("=" * 60)
    logger.info("PHASE 5 STAGE 4/5 COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
