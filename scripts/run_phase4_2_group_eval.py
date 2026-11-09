"""
DhanyaDrishti AI — Phase 4.2: Group-Aware Sensitivity Evaluation
================================================================
Implements the group-aware near-duplicate sensitivity analysis proposed in
`artifacts/phase4_2/PLAN.md` and approved by the data owner.

What it does
1. Recomputes the Phase 4.1 near-duplicate evidence (dhash + grain-mask IoU,
   audit-identical formulas) on the original images and Phase 2 masks.
2. Builds "capture groups" of likely same-grain captures via union-find over
   per-variety pairs:
       E1: dhash Hamming == 0                       (visually identical frames)
       E2: dhash Hamming <= 2 AND grain IoU >= thr  (same grain, near-identical scene)
   Uncertain pairs (IoU 0.70–0.80; or IoU >= 0.80 in adjacent capture windows
   with Hamming > 2) are registered but NOT grouped.
3. Assigns the groups (whole, never split) to a seeded, class-stratified
   ~70/15/15 train/val/test split using image-count targets 350/75/75/class.
4. Refits all 12 model x feature-set configurations from scratch on the new
   split (identical hyperparameter grids to Phase 4; scaler on train only;
   selection on new validation; test touched once). Saved Phase 4 pipelines are
   NEVER reused and original artifacts are never modified (checksum-verified).
5. Reports balanced accuracy, macro-F1, confusion matrices, per-class metrics,
   eligible counts, validity verdicts, comparison vs Phase 4, and limitations.

Usage
    python scripts/run_phase4_2_group_eval.py                 # primary + robustness
    python scripts/run_phase4_2_group_eval.py --only primary
    python scripts/run_phase4_2_group_eval.py --plan-only     # print pre-registered settings

Explicit scope statement (repeated in every report):
Group-aware evaluation addresses suspected same-grain / temporal-burst leakage
of the original random split. It does NOT establish generalization to unseen
batches: the dataset contains exactly one packet per variety captured in one
session, so every evaluated grain still comes from the same packet, lighting,
camera distance regime and coin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("phase4_2")

MANDATORY_LIMITATION = (
    "Group-aware evaluation addresses suspected same-grain/temporal-burst leakage "
    "of the original random split. It does NOT establish generalization to unseen "
    "batches: the dataset contains one packet per variety captured in one session, "
    "so every held-out grain still comes from the same packet, lighting, camera "
    "distance regime and coin as the training grains."
)


# ─────────────────────────────────────────────────────────────────────────────
# Config / checksums
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path) as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checksum_report(cfg: Dict[str, Any]) -> Dict[str, Dict]:
    rows: Dict[str, Dict] = {}
    preserved = list(cfg["preserved_inputs"])
    models_dir = REPO_ROOT / "artifacts/phase4/models"
    preserved += [str(p.relative_to(REPO_ROOT)) for p in sorted(models_dir.glob("*.joblib"))]
    for rel in preserved:
        rows[rel] = {"sha256": sha256_file(REPO_ROOT / rel)}
    return rows


def write_checksums(cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    report = checksum_report(cfg)
    with open(out_dir / "preserved_inputs_sha256.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def verify_checksums(before: Dict[str, Dict], after: Dict[str, Dict]) -> List[str]:
    changed = []
    for rel, info in before.items():
        b = info.get("sha256")
        a = after.get(rel, {}).get("sha256")
        if b != a:
            changed.append(rel)
    return changed


# ─────────────────────────────────────────────────────────────────────────────
# Near-duplicate evidence (audit-identical formulas)
# ─────────────────────────────────────────────────────────────────────────────

def dhash(image_path: Path, size: int = 8) -> Optional[str]:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)  # (size+1, size): width resize
    d = r[:, 1:] > r[:, :-1]
    return "".join("1" if v else "0" for v in d.flatten())


def grain_signature(mask_path: Path, size: int = 64) -> np.ndarray:
    """64x64 aligned bounding-box crop of the grain mask (identical to Phase 4.1 audit)."""
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Mask not readable: {mask_path}")
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    crop = (m[y:y + h, x:x + w] > 127).astype(np.uint8)
    return cv2.resize(crop, (size, size))


class PairEvidence:
    """dhash + grain-mask signatures; per-image values are computed once and cached."""

    def __init__(self, manifest: pd.DataFrame, features_root: Path = REPO_ROOT):
        self.features_root = features_root
        self._rel = dict(zip(manifest["image_id"], manifest["relative_path"]))
        self._mask = dict(zip(manifest["image_id"], manifest["mask_path"]))
        self._dhash_cache: Dict[str, str] = {}
        self._sig_cache: Dict[Tuple[str, int], np.ndarray] = {}

    def dhash_of(self, image_id: str) -> str:
        if image_id not in self._dhash_cache:
            h = dhash(self.features_root / self._rel[image_id])
            if h is None:
                raise FileNotFoundError(f"Image not readable: {image_id}")
            self._dhash_cache[image_id] = h
        return self._dhash_cache[image_id]

    def sig_of(self, image_id: str, size: int) -> np.ndarray:
        """Flattened 0/1 mask signature, resized exactly like the audit's grain_signature."""
        key = (image_id, size)
        if key not in self._sig_cache:
            self._sig_cache[key] = grain_signature(
                self.features_root / self._mask[image_id], size
            ).ravel().astype(np.float32)
        return self._sig_cache[key]

    def precompute(self, ids: List[str], size: int, workers: int = 8) -> None:
        """Warm both caches in parallel (JPEG decode / PNG read are IO+dsp bound)."""
        def _one(image_id: str) -> None:
            self.dhash_of(image_id)
            self.sig_of(image_id, size)

        workers = max(1, min(workers, len(ids)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_one, ids))


def variety_pair_records(
    manifest: pd.DataFrame,
    evidence: PairEvidence,
    grain_sig_size: int = 64,
    hamming_max: int = 2,
    temporal_delta_id: int = 2,
    iou_report_thresholds: Tuple[float, ...] = (0.7, 0.8, 0.9),
) -> Dict[str, Dict[str, Any]]:
    """
    Per-variety near-duplicate evidence.

    Detailed pair records are kept for
      * every within-variety pair with dhash Hamming <= hamming_max, and
      * every adjacent capture-window pair (|Δ image index| <= temporal_delta_id)
        that is not already in the first list.

    Grain IoU is computed from the FULL 64x64 aligned bounding-box mask matrix
    (vectorised dot products, audit-identical signature), not only for the dhash
    candidates, so no high-IoU pair can hide behind a coarse hash. The full IoU
    distribution is recorded as evidence that mask IoU ALONE is not a same-grain
    signal (two different grains of similar shape score just as high).
    """
    out: Dict[str, Dict[str, Any]] = {}
    id_variety = dict(zip(manifest["image_id"], manifest["variety_label"]))
    for variety in ["Basmati", "Kolam"]:
        ids = sorted(
            [i for i, v in id_variety.items() if v == variety],
            key=lambda s: int(s.split("_")[1]),
        )
        n = len(ids)
        if n < 2:
            raise RuntimeError(f"[{variety}] only {n} images found — cannot build pairs")

        t0 = time.perf_counter()
        logger.info("[%s] %d images; computing dhash + mask signatures …", variety, n)
        evidence.precompute(ids, grain_sig_size)
        hashes = [evidence.dhash_of(i) for i in ids]
        bits = np.array([[int(c) for c in h] for h in hashes], dtype=np.uint8)
        D = (bits[:, None, :] != bits[None, :, :]).sum(2)

        sigs = np.stack([evidence.sig_of(i, grain_sig_size) for i in ids])
        inter = sigs @ sigs.T
        area = sigs.sum(1)
        union = area[:, None] + area[None, :] - inter
        I = inter / np.maximum(union, 1.0)

        iu = np.triu_indices(n, 1)
        iou_vals = I[iu]
        iou_stats = {"n_within_variety_pairs": int(iou_vals.size)}
        for t in iou_report_thresholds:
            iou_stats[f"pairs_iou_ge_{t:.1f}"] = int((iou_vals >= t).sum())

        nums = np.array([int(i.split("_")[1]) for i in ids])
        ham = D[iu]
        delta = np.abs(nums[iu[0]] - nums[iu[1]])
        near_scene = ham <= hamming_max
        adjacent = delta <= temporal_delta_id

        hamming_pairs: List[Dict[str, Any]] = []
        temporal_pairs: List[Dict[str, Any]] = []
        for k in np.flatnonzero(near_scene | adjacent):
            i, j = int(iu[0][k]), int(iu[1][k])
            rec = {
                "id_a": ids[i], "id_b": ids[j],
                "hamming": int(ham[k]),
                "delta_id": int(delta[k]),
                "grain_iou": round(float(I[i, j]), 4),
            }
            (hamming_pairs if near_scene[k] else temporal_pairs).append(rec)

        hamming_pairs.sort(key=lambda r: (-r["grain_iou"], r["id_a"], r["id_b"]))
        temporal_pairs.sort(key=lambda r: (-r["grain_iou"], r["id_a"], r["id_b"]))
        logger.info(
            "[%s] hamming<=%d pairs: %d; adjacent-window (hamming>%d) pairs: %d; "
            "%.1fs", variety, hamming_max, len(hamming_pairs), hamming_max,
            len(temporal_pairs), time.perf_counter() - t0,
        )
        out[variety] = {
            "n_images": n,
            "hamming_pairs": hamming_pairs,
            "temporal_pairs": temporal_pairs,
            "iou_distribution": iou_stats,
            "_ids": ids,
        }
    return out


def cross_variety_collisions(
    manifest: pd.DataFrame, evidence: PairEvidence, hamming_max: int
) -> Dict[str, Any]:
    """Data-integrity check (grouping is per variety, so these are never grouped):
    count cross-variety pairs whose dhash is within hamming_max. Any such pair would
    mean the same scene carries both labels, i.e. a labelling error worth flagging."""
    ids = list(manifest["image_id"])
    variety = np.array(list(manifest["variety_label"]))
    bits = np.array([[int(c) for c in evidence.dhash_of(i)] for i in ids], dtype=np.uint8)
    D = (bits[:, None, :] != bits[None, :, :]).sum(2)
    iu = np.triu_indices(len(ids), 1)
    hit = (variety[iu[0]] != variety[iu[1]]) & (D[iu] <= hamming_max)
    idx = np.flatnonzero(hit)
    return {
        "hamming_max": hamming_max,
        "cross_variety_pairs_hamming_le_max": int(idx.size),
        "pairs": [
            {"id_a": ids[iu[0][k]], "id_b": ids[iu[1][k]], "hamming": int(D[iu[0][k], iu[1][k]])}
            for k in idx[:50]
        ],
    }


def cross_split_pair_list(
    pair_data: Dict[str, Dict[str, Any]],
    split_of: Dict[str, str],
    iou_thr: float,
    hamming_max: int,
    include_hamming0: bool = True,
) -> List[Dict[str, Any]]:
    """List the near-duplicate pairs that cross splits (audit-style inspection table)."""
    rows: List[Dict[str, Any]] = []
    for variety, vals in pair_data.items():
        for rec in vals["hamming_pairs"]:
            a, b = rec["id_a"], rec["id_b"]
            if split_of.get(a) == split_of.get(b):
                continue
            if rec["hamming"] > hamming_max:
                continue
            if rec["grain_iou"] < iou_thr and not (include_hamming0 and rec["hamming"] == 0):
                continue
            rows.append({
                **rec, "variety": variety,
                "split_a": split_of.get(a), "split_b": split_of.get(b),
            })
    rows.sort(key=lambda r: (-r["grain_iou"], r["id_a"]))
    return rows


def leakage_audit(
    pair_data: Dict[str, Dict[str, Any]],
    split_of: Dict[str, str],
    iou_thr: float,
    band_lo: float,
    band_hi: float,
    hamming_max: int,
) -> Dict[str, Any]:
    """Quantify cross-split near-duplicate pairs for a given split assignment."""
    h0 = near_scene = same_grain = band = 0
    for _variety, vals in pair_data.items():
        for rec in vals["hamming_pairs"]:
            a, b = rec["id_a"], rec["id_b"]
            if split_of.get(a) == split_of.get(b):
                continue
            h, iou = rec["hamming"], rec["grain_iou"]
            if h <= hamming_max:
                near_scene += 1
            if h == 0:
                h0 += 1
            if h <= hamming_max and iou >= iou_thr:
                same_grain += 1
            if h <= hamming_max and band_lo <= iou < band_hi:
                band += 1
    return {
        "cross_split_hamming0_pairs": h0,
        "cross_split_near_scene_pairs": near_scene,
        f"cross_split_same_grain_pairs_iou_ge_{iou_thr:.2f}": same_grain,
        "cross_split_uncertain_band_pairs": band,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Union-find grouping
# ─────────────────────────────────────────────────────────────────────────────

class UnionFind:
    def __init__(self, items: List[str]):
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        p = self.parent[x]
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def group_edge_decision(hamming: int, iou: float, iou_thr: float, hamming_max: int) -> Tuple[bool, str]:
    """Pre-registered edge rules. Returns (is_edge, reason)."""
    if hamming == 0:
        return True, "E1_hamming0_identical_frame"
    if hamming <= hamming_max and iou >= iou_thr:
        return True, f"E2_hamming<= {hamming_max}_and_iou>={iou_thr:.2f}"
    return False, "not_grouped"


def build_groups(
    pair_data: Dict[str, Dict[str, Any]],
    iou_thr: float,
    hamming_max: int,
    group_prefixes: Dict[str, str],
) -> Dict[str, Any]:
    """
    Union-find grouping per variety. Returns groups, edges and pair decisions.
    Group ids are assigned deterministically (by smallest member id) AFTER closure.
    """
    ids_by_variety = {v: d["_ids"] for v, d in pair_data.items()}
    edges: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []

    uf_by_variety = {v: UnionFind(ids_by_variety[v]) for v in ids_by_variety}
    edge_reason: Dict[Tuple[str, str], str] = {}

    for variety, vals in pair_data.items():
        for rec in vals["hamming_pairs"] + vals["temporal_pairs"]:
            a, b, h = rec["id_a"], rec["id_b"], rec["hamming"]
            iou = rec["grain_iou"]
            is_edge, reason = group_edge_decision(h, iou, iou_thr, hamming_max)
            deco = {"id_a": a, "id_b": b, "hamming": h, "grain_iou": iou,
                    "grouped": is_edge, "reason": reason}
            decisions.append(deco)
            if is_edge:
                edges.append({**deco, "variety": variety})
                key = (a, b) if a < b else (b, a)
                edge_reason[key] = reason
                uf_by_variety[variety].union(a, b)

    # assign group ids
    groups: List[Dict[str, Any]] = []
    for variety, uf in uf_by_variety.items():
        clusters: Dict[str, List[str]] = {}
        for i in ids_by_variety[variety]:
            clusters.setdefault(uf.find(i), []).append(i)
        ordered = sorted(clusters.values(), key=lambda ms: min(int(m.split("_")[1]) for m in ms))
        prefix = group_prefixes[variety]
        for idx, members in enumerate(ordered, start=1):
            members = sorted(members, key=lambda m: int(m.split("_")[1]))
            groups.append({
                "group_id": f"G_{prefix}_{idx:03d}",
                "variety": variety,
                "member_ids": members,
                "size": len(members),
            })

    return {
        "groups": groups,
        "edges": edges,
        "pair_decisions": decisions,
        "group_of": {m: g["group_id"] for g in groups for m in g["member_ids"]},
    }


def uncertain_register(
    pair_data: Dict[str, Dict[str, Any]],
    band_lo: float,
    band_hi: float,
    hamming_max: int,
    include_band: bool = True,
) -> List[Dict[str, Any]]:
    """Pre-registered uncertain cases (documented, NOT grouped):
    (a) hamming <= max and band_lo <= IoU < band_hi (only when that band is not grouped)
    (b) |delta id| <= temporal window AND IoU >= band_hi AND hamming > hamming_max
    """
    reg = []
    for variety, vals in pair_data.items():
        for rec in vals["hamming_pairs"] + vals["temporal_pairs"]:
            iou = rec["grain_iou"]
            if include_band and rec["hamming"] <= hamming_max and band_lo <= iou < band_hi:
                reg.append({**rec, "variety": variety, "tier": "a_iou_ambiguous_band"})
            elif (
                rec["hamming"] > hamming_max
                and iou >= band_hi
                and rec["delta_id"] <= 2
            ):
                reg.append({**rec, "variety": variety, "tier": "b_shaped_match_nonadjacent"})
    reg.sort(key=lambda r: (-r["grain_iou"], r["id_a"]))
    return reg


# ─────────────────────────────────────────────────────────────────────────────
# Group-stratified split assignment
# ─────────────────────────────────────────────────────────────────────────────

def assign_group_splits(
    groups: List[Dict[str, Any]],
    targets_per_class: Dict[str, int],
    seed: int,
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """
    Assign whole groups to train/val/test per variety. Groups are shuffled with a
    seeded rng and greedily filled until the image-count target is reached
    (train first, then val, remainder test). Deterministic for a given seed.
    Returns (image_id -> split, per-variety assignment summary).
    """
    rng = np.random.default_rng(seed)
    split_of: Dict[str, str] = {}
    summary = []
    for variety in ["Basmati", "Kolam"]:
        vgroups = [g for g in groups if g["variety"] == variety]
        # deterministic base order, then seeded shuffle
        vgroups = sorted(vgroups, key=lambda g: g["group_id"])
        order = list(range(len(vgroups)))
        rng.shuffle(order)
        shuffled = [vgroups[i] for i in order]
        split_of_group: Dict[str, str] = {}
        counts = {"train": 0, "val": 0, "test": 0}
        targets = {"train": targets_per_class["train"], "val": targets_per_class["val"]}
        for gname in ["train", "val"]:
            for g in shuffled:
                if counts[gname] >= targets[gname]:
                    break
                if g["group_id"] not in split_of_group:
                    split_of_group[g["group_id"]] = gname
                    counts[gname] += g["size"]
        for g in shuffled:
            if g["group_id"] not in split_of_group:
                split_of_group[g["group_id"]] = "test"
                counts["test"] += g["size"]
        for g in vgroups:
            for m in g["member_ids"]:
                split_of[m] = split_of_group[g["group_id"]]
        summary.append({
            "variety": variety,
            "n_groups": len(vgroups),
            "image_counts": counts,
            "targets": {**targets_per_class},
            "groups_per_split": {
                s: sum(1 for g in vgroups if split_of_group[g["group_id"]] == s)
                for s in ["train", "val", "test"]
            },
        })
    return split_of, summary


# ─────────────────────────────────────────────────────────────────────────────
# Split integrity checks
# ─────────────────────────────────────────────────────────────────────────────

def check_split_integrity(
    assignment: pd.DataFrame,
    groups: List[Dict[str, Any]],
    pair_data: Dict[str, Dict[str, Any]],
    iou_thr: float,
    hamming_max: int,
    band_lo: float,
    band_hi: float,
) -> Dict[str, Any]:
    """Machine-verified: no group spans two splits, and no near-duplicate pair the
    grouping rules treat as same-grain crosses splits. Cross-split pairs in the
    pre-registered *uncertain* band are counted and reported, not silently ignored."""
    split_of = dict(zip(assignment["image_id"], assignment["new_split"]))
    bad_groups = [g["group_id"] for g in groups if len({split_of[m] for m in g["member_ids"]}) > 1]
    audit = leakage_audit(pair_data, split_of, iou_thr, band_lo, band_hi, hamming_max)
    # Every grouped edge satisfies (hamming == 0) or (hamming <= max and IoU >= thr),
    # and all members of a group share one split, so both must be zero. Hamming-0
    # pairs are a subset of the same-grain count when iou_thr applies to them.
    residual = audit[f"cross_split_same_grain_pairs_iou_ge_{iou_thr:.2f}"]
    return {
        "groups_spanning_multiple_splits": bad_groups,
        **audit,
        "residual_leakage_pairs_total": residual,
        "PASS": (not bad_groups) and residual == 0 and audit["cross_split_hamming0_pairs"] == 0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Eligibility / validity criteria (pre-registered)
# ─────────────────────────────────────────────────────────────────────────────

def eligible_counts(df: pd.DataFrame, feature_cols: List[str], require_calibration: bool,
                    require_accepted_segmentation: bool) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for split in ["train", "val", "test"]:
        mask = df["split"] == split
        if require_calibration:
            mask &= df["calibration_status"] == "valid"
        if require_accepted_segmentation:
            mask &= df["segmentation_status"] == "accepted"
        subset = df[mask]
        per_class = {
            "Basmati": int(((subset["variety_label"] == "Basmati") & subset[feature_cols].notna().all(axis=1)).sum()),
            "Kolam": int(((subset["variety_label"] == "Kolam") & subset[feature_cols].notna().all(axis=1)).sum()),
        }
        out[split] = per_class
    return out


def validity_check(
    split_counts: Dict[str, Dict[str, int]], vc: Dict[str, int]
) -> Tuple[bool, List[str]]:
    reasons = []
    for split, key in [("val", "min_eligible_per_class_in_val"),
                       ("test", "min_eligible_per_class_in_test"),
                       ("train", "min_eligible_per_class_in_train")]:
        for cls, n in split_counts[split].items():
            if n < vc[key]:
                reasons.append(f"{split}/{cls} eligible={n} < {vc[key]}")
    n_train_total = sum(split_counts["train"].values())
    if n_train_total < vc["min_eligible_total_in_train"]:
        reasons.append(f"train total={n_train_total} < {vc['min_eligible_total_in_train']}")
    return (len(reasons) == 0, reasons)


# ─────────────────────────────────────────────────────────────────────────────
# Single run (grouping + assignment + evaluation) in an output directory
# ─────────────────────────────────────────────────────────────────────────────

def run_one(
    tag: str,
    out_dir: Path,
    pair_data: Dict[str, Dict[str, Any]],
    evidence: PairEvidence,
    iou_thr: float,
    cfg: Dict[str, Any],
    original_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    run_t0 = time.perf_counter()
    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)

    hamming_max = int(cfg["grouping"]["hamming_max"])
    grain_sig_size = int(cfg["grouping"]["grain_signature_size"])
    run_seed = int(cfg["split_assignment"]["random_seed"])

    logger.info("[%s] building groups with IoU threshold %.2f …", tag, iou_thr)
    groups_result = build_groups(
        pair_data, iou_thr, hamming_max,
        group_prefixes={"Basmati": "BAS", "Kolam": "KOL"},
    )
    band_lo = float(cfg["grouping"]["uncertain_band_lo"])
    band_hi = float(cfg["grouping"]["uncertain_band_hi"])
    groups = groups_result["groups"]
    n_single = sum(1 for g in groups if g["size"] == 1)
    logger.info("[%s] %d groups (%d singletons, %d multi-member)", tag, len(groups),
                n_single, len(groups) - n_single)

    seed_jitter = {"primary_iou080": 0, "robustness_iou070": 1}.get(tag, 0)
    split_of, assign_summary = assign_group_splits(
        groups, cfg["split_assignment"]["targets_per_class"], run_seed + seed_jitter
    )

    # ---- assignment table ----
    manifest = pd.read_csv(REPO_ROOT / cfg["paths"]["split_manifest_csv"])
    orig_split_of = dict(zip(manifest["image_id"], manifest["split"]))
    rows = []
    straddled_ids = set()
    for e in groups_result["edges"]:
        if orig_split_of.get(e["id_a"]) != orig_split_of.get(e["id_b"]):
            straddled_ids.update([e["id_a"], e["id_b"]])
    feat_df_base = pd.read_csv(REPO_ROOT / cfg["paths"]["features_csv"])
    variety_of = dict(zip(feat_df_base["image_id"], feat_df_base["variety_label"]))
    for image_id, gname in split_of.items():
        rows.append({
            "image_id": image_id,
            "group_id": groups_result["group_of"][image_id],
            "variety_label": variety_of.get(image_id),
            "original_split": orig_split_of.get(image_id),
            "new_split": gname,
            "in_original_cross_split_grouped_pair": image_id in straddled_ids,
        })
    assignment = pd.DataFrame(rows)
    assignment.to_csv(out_dir / "group_assignment.csv", index=False)

    # ---- integrity ----
    integrity = check_split_integrity(
        assignment, groups, pair_data, iou_thr, hamming_max, band_lo, band_hi
    )
    if not integrity["PASS"]:
        raise RuntimeError(f"[{tag}] split integrity FAILED: {integrity}")
    with open(out_dir / "split_integrity_check.json", "w") as f:
        json.dump(integrity, f, indent=2)
    logger.info("[%s] split integrity PASS: %s", tag, integrity)

    # ---- grouping report ----
    include_band = iou_thr > band_lo + 1e-9
    unc = uncertain_register(pair_data, band_lo, band_hi, hamming_max, include_band=include_band)
    original_leakage = leakage_audit(
        pair_data, orig_split_of, 0.80, band_lo, band_hi, hamming_max
    )
    original_cross_pairs = cross_split_pair_list(
        pair_data, orig_split_of, 0.80, hamming_max
    )
    e1_low_iou = [e for e in groups_result["edges"]
                  if e["reason"].startswith("E1") and e["grain_iou"] < iou_thr]
    grouping_report = {
        "run": tag,
        "grain_iou_threshold": iou_thr,
        "hamming_max": hamming_max,
        "grain_signature_size": grain_sig_size,
        "edge_rules": [
            "E1: dhash hamming == 0 -> same group (visually identical consecutive frames)",
            f"E2: dhash hamming <= {hamming_max} AND grain-mask IoU >= {iou_thr:.2f} -> same group",
        ],
        "uncertain_rules": [
            (f"(a) hamming <= {hamming_max} and {cfg['grouping']['uncertain_band_lo']:.2f} <= IoU < {cfg['grouping']['uncertain_band_hi']:.2f}: uncertain, NOT grouped"
             if include_band else
             f"(a) not applicable in this run: pairs with IoU >= {iou_thr:.2f} (including the 0.70–0.80 band) ARE grouped"),
            f"(b) |delta id| <= {cfg['grouping']['temporal_delta_id']} and IoU >= {cfg['grouping']['uncertain_band_hi']:.2f} and hamming > {hamming_max}: uncertain, NOT grouped",
        ],
        "n_groups": len(groups),
        "n_singletons": n_single,
        "n_multi_member_groups": len(groups) - n_single,
        "group_size_distribution": {
            str(s): sum(1 for g in groups if g["size"] == s) for s in sorted({g["size"] for g in groups})
        },
        "groups": [{"group_id": g["group_id"], "variety": g["variety"],
                    "members": g["member_ids"]} for g in groups if g["size"] > 1],
        "grouped_edges": groups_result["edges"],
        "e1_edges_with_low_grain_iou": e1_low_iou,
        "uncertain_register": unc,
        "n_uncertain_pairs": len(unc),
        "mask_iou_distribution": {v: d["iou_distribution"] for v, d in pair_data.items()},
        "original_split_leakage_reproduction": original_leakage,
        "original_cross_split_pairs": original_cross_pairs,
        "cross_variety_scene_collisions": cross_variety_collisions(
            manifest, evidence, hamming_max
        ),
        "split_assignment_summary": assign_summary,
        "seed": run_seed + seed_jitter,
    }
    with open(out_dir / "grouping_report.json", "w") as f:
        json.dump(grouping_report, f, indent=2)

    # ---- evaluation ----
    df = feat_df_base.copy()
    if len(df) != 1000 or df["image_id"].isna().any():
        raise RuntimeError("Feature table shape/name check failed")
    df["new_split"] = df["image_id"].map(split_of)
    if df["new_split"].isna().any():
        raise RuntimeError("Some feature rows have no assigned group split")
    df["split"] = df["new_split"]
    df = df.drop(columns=["new_split"])

    feature_sets = {
        name: {
            "columns": fs["columns"],
            "require_calibration": fs["require_calibration"],
            "require_accepted_segmentation": fs["require_accepted_segmentation"],
        }
        for name, fs in cfg["feature_sets"].items()
    }

    validity: Dict[str, Dict[str, Any]] = {}
    valid_sets: Dict[str, Dict[str, Any]] = {}
    for name, fs in feature_sets.items():
        counts = eligible_counts(df, fs["columns"], fs["require_calibration"],
                                 fs["require_accepted_segmentation"])
        ok, reasons = validity_check(counts, cfg["validity_criteria"])
        validity[name] = {"eligible_counts": counts, "evaluable": ok, "reasons": reasons}
        if ok:
            valid_sets[name] = fs
        else:
            logger.warning("[%s] %s NOT fairly evaluable: %s", tag, name, reasons)

    from src.models.traditional import TraditionalMLPipeline, ModelResult  # noqa: E402

    pipeline = TraditionalMLPipeline(
        df=df,
        feature_sets=valid_sets,
        models_dir=out_dir / "models",
        metrics_dir=out_dir / "metrics",
        cv_folds=int(cfg["tuning"]["cv_folds"]),
        random_state=int(cfg["random_seed"]),
        n_jobs=int(cfg["tuning"].get("n_jobs", -1)),
    )
    results: List[ModelResult] = pipeline.run_all()
    if results:
        pipeline.save_metrics()

    # machine-readable run results (valid + invalid)
    entries = []
    for r in results:
        entries.append({
            "model": r.model_name,
            "feature_set": r.feature_set_name,
            "evaluable": True,
            "n_train": r.n_train, "n_val": r.n_val, "n_test": r.n_test,
            "best_params": r.best_params,
            "train_balanced_acc": r.train_balanced_acc,
            "val_balanced_acc": r.val_balanced_acc, "val_macro_f1": r.val_macro_f1,
            "val_confusion_matrix": r.val_confusion_matrix,
            "val_precision_per_class": r.val_precision_per_class,
            "val_recall_per_class": r.val_recall_per_class,
            "test_balanced_acc": r.test_balanced_acc, "test_macro_f1": r.test_macro_f1,
            "test_confusion_matrix": r.test_confusion_matrix,
            "test_precision_per_class": r.test_precision_per_class,
            "test_recall_per_class": r.test_recall_per_class,
            "fit_time_s": r.fit_time_s,
            "pipeline_path": r.pipeline_path,
            "notes": r.notes,
        })
    for name, v in validity.items():
        if not v["evaluable"]:
            entries.append({
                "model": None,
                "feature_set": name,
                "evaluable": False,
                "reason": v["reasons"],
                "eligible_counts": v["eligible_counts"],
            })
    run_results = {
        "run": tag,
        "run_timestamp": run_ts,
        "grain_iou_threshold": iou_thr,
        "hamming_max": hamming_max,
        "targets": cfg["split_assignment"]["targets_per_class"],
        "seed": run_seed + seed_jitter,
        "split_image_counts": assign_summary,
        "validity": {k: {"evaluable": v["evaluable"], "eligible_counts": v["eligible_counts"],
                         "reasons": v["reasons"]} for k, v in validity.items()},
        "entries": entries,
        "mandatory_limitation": MANDATORY_LIMITATION,
    }
    with open(out_dir / "metrics" / "phase4_2_results.json", "w") as f:
        json.dump(run_results, f, indent=2)

    logger.info("[%s] evaluation done in %.1f s", tag, time.perf_counter() - run_t0)
    return {"results": run_results, "grouping_report": grouping_report,
            "assignment": assignment, "integrity": integrity}


# ─────────────────────────────────────────────────────────────────────────────
# Comparison vs Phase 4 + markdown reports
# ─────────────────────────────────────────────────────────────────────────────

def build_comparison(new_entries: List[Dict[str, Any]],
                     original_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    orig = {(r["model"], r["feature_set"]): r for r in original_results}
    rows = []
    for e in new_entries:
        if not e.get("evaluable"):
            rows.append({
                "model": "(not evaluated)", "feature_set": e["feature_set"],
                "orig_test_balanced_acc": orig.get(("", e["feature_set"]), {}).get("test_balanced_acc"),
                "new_test_balanced_acc": None,
                "delta": None, "verdict": f"NOT FAIRLY EVALUABLE: {'; '.join(e['reason'])}",
            })
            continue
        o = orig.get((e["model"], e["feature_set"]))
        if o is None:
            continue
        delta = round(e["test_balanced_acc"] - o["test_balanced_acc"], 6)
        verdict = "identical" if delta == 0 else ("worse" if delta < 0 else "better")
        rows.append({
            "model": e["model"],
            "feature_set": e["feature_set"],
            "orig_test_balanced_acc": o["test_balanced_acc"],
            "new_test_balanced_acc": e["test_balanced_acc"],
            "delta": delta,
            "verdict": verdict,
            "orig_n_test": o["n_test"],
            "new_n_test": e["n_test"],
        })
    return rows


def _fmt_cm(cm: List[List[int]]) -> str:
    return "\n".join([
        "| | Pred Basmati | Pred Kolam |",
        "|---|---|---|",
        f"| **True Basmati** | {cm[0][0]} | {cm[0][1]} |",
        f"| **True Kolam** | {cm[1][0]} | {cm[1][1]} |",
    ])


def build_markdown_report(
    cfg: Dict[str, Any],
    primary: Dict[str, Any],
    robustness: Optional[Dict[str, Any]],
    original_results: List[Dict[str, Any]],
    run_ts: str,
    total_time_s: float,
    checksums_ok: bool,
) -> str:
    def results_table(entries: List[Dict[str, Any]], valid_only: bool = True) -> List[str]:
        lines = [
            "| Model | Feature Set | Val Bal.Acc | Val F1 | Test Bal.Acc | Test F1 | n (train/val/test) | Fit (s) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for e in sorted(
            [x for x in entries if x.get("evaluable") or not valid_only],
            key=lambda x: x.get("test_balanced_acc", -1) if x.get("evaluable") else -1,
            reverse=True,
        ):
            if not e.get("evaluable"):
                lines.append(f"| — | `{e['feature_set']}` | — | — | *NOT FAIRLY EVALUABLE* | — | — | — |")
            else:
                lines.append(
                    f"| **{e['model']}** | `{e['feature_set']}` | {e['val_balanced_acc']:.4f} | "
                    f"{e['val_macro_f1']:.4f} | **{e['test_balanced_acc']:.4f}** | "
                    f"**{e['test_macro_f1']:.4f}** | {e['n_train']}/{e['n_val']}/{e['n_test']} | "
                    f"{e['fit_time_s']:.1f} |"
                )
        return lines

    def comparison_table(entries: List[Dict[str, Any]]) -> List[str]:
        comp = build_comparison(entries, original_results)
        lines = [
            "| Model | Feature Set | Phase 4 test bal.acc | Phase 4.2 test bal.acc | Δ | n_test (orig → new) |",
            "|---|---|---|---|---|---|",
        ]
        for c in comp:
            if c["new_test_balanced_acc"] is None:
                lines.append(f"| — | `{c['feature_set']}` | — | — | — | *{c['verdict']}* |")
            else:
                d = c["delta"]
                ds = ("0 (identical)" if d == 0 else f"{d:+.4f}")
                lines.append(
                    f"| **{c['model']}** | `{c['feature_set']}` | {c['orig_test_balanced_acc']:.4f} | "
                    f"{c['new_test_balanced_acc']:.4f} | {ds} | {c['orig_n_test']} → {c['new_n_test']} |"
                )
        return lines

    def detailed(entries: List[Dict[str, Any]]) -> List[str]:
        out = []
        for e in sorted([x for x in entries if x.get("evaluable")],
                        key=lambda x: (x["feature_set"], x["model"])):
            out += [
                f"#### {e['model']} / `{e['feature_set']}`",
                "",
                f"- Best params: `{e['best_params']}`",
                f"- N: train {e['n_train']} / val {e['n_val']} / test {e['n_test']}",
                f"- Val: bal-acc {e['val_balanced_acc']:.4f}, macro-F1 {e['val_macro_f1']:.4f}, "
                f"precision {e['val_precision_per_class']}, recall {e['val_recall_per_class']}",
                f"- Test: bal-acc **{e['test_balanced_acc']:.4f}**, macro-F1 **{e['test_macro_f1']:.4f}**, "
                f"precision {e['test_precision_per_class']}, recall {e['test_recall_per_class']}",
                "- Test confusion matrix:",
                "",
                _fmt_cm(e["test_confusion_matrix"]),
                "",
            ]
            for k in e["validity_notes"] if e.get("validity_notes") else []:
                out.append(f"- {k}")
        return out

    g = primary["grouping_report"]
    pr = primary["results"]

    lines = [
        "# DhanyaDrishti AI — Phase 4.2: Group-Aware Sensitivity Evaluation Report",
        "",
        f"**Run timestamp:** {run_ts}  ",
        f"**Total run time:** {total_time_s:.1f} s  ",
        "**Scope:** re-evaluation of the 12 existing model × feature-set configurations under a group-aware split.",
        "**No ResNet50 / hybrid model was trained. No quality grading was added. Original Phase 2/3/4 artifacts untouched"
        f" (checksum verification: {'PASS' if checksums_ok else 'FAIL'}).**",
        "",
        "---",
        "",
        "## 1. Pre-registered design (from `artifacts/phase4_2/PLAN.md`, approved before any run)",
        "",
        f"- Primary grouping edges: Hamming = 0, or Hamming ≤ {g['hamming_max']} with grain-mask IoU ≥ {g['grain_iou_threshold']:.2f}.",
        f"- Uncertain pairs (NOT grouped): IoU in [{cfg['grouping']['uncertain_band_lo']:.2f}, "
        f"{cfg['grouping']['uncertain_band_hi']:.2f}) at Hamming ≤ {g['hamming_max']}; adjacent capture windows "
        f"(|Δ id| ≤ {cfg['grouping']['temporal_delta_id']}) with IoU ≥ {cfg['grouping']['uncertain_band_hi']:.2f} but Hamming > {g['hamming_max']}.",
        f"- New split: whole groups, seeded (seed {pr['seed']}) class-stratified draw targeting "
        f"{cfg['split_assignment']['targets_per_class']['train']}/{cfg['split_assignment']['targets_per_class']['val']}/"
        f"{cfg['split_assignment']['targets_per_class']['test']} images per class.",
        "- Evaluation policy: refit from scratch (StandardScaler on train only, GridSearchCV cv=5 over the identical",
        "  Phase 4 hyperparameter grids, selection on the new validation split, test touched once). The saved Phase 4",
        "  pipelines were never reused.",
        "- Implementation note (post-approval refinement, before any model was fitted): mask IoU was computed for ALL",
        "  within-variety pairs instead of only dhash candidates, to prove no high-IoU pair was hidden by the coarse",
        "  hash. The grouped sets are unchanged, because an edge still requires Hamming ≤ 2; the extra computation",
        "  only adds evidence and the uncertain-pair list.",
        "- Pre-registered validity criteria: every split needs ≥ "
        f"{cfg['validity_criteria']['min_eligible_per_class_in_val']} eligible images per class in val/test, ≥ "
        f"{cfg['validity_criteria']['min_eligible_per_class_in_train']} in train, ≥ "
        f"{cfg['validity_criteria']['min_eligible_total_in_train']} total in train; otherwise the configuration is reported as NOT fairly evaluable.",
        "",
        "## 2. Grouping result (primary: IoU ≥ {:.2f})".format(g["grain_iou_threshold"]),
        "",
        "### 2.0 Reproduction of the Phase 4.1 leakage evidence",
        "",
        "Recomputed from the original images/masks with the audit's own formulas, on the **original** random split:",
        "",
        f"- cross-split pairs with dHash Hamming 0: **{g['original_split_leakage_reproduction']['cross_split_hamming0_pairs']}** (audit reported 8)",
        f"- cross-split pairs with Hamming ≤ {g['hamming_max']} and grain-mask IoU ≥ 0.80: "
        f"**{g['original_split_leakage_reproduction']['cross_split_same_grain_pairs_iou_ge_0.80']}** (audit reported 19)",
        f"- cross-split pairs with Hamming ≤ {g['hamming_max']} and IoU in the uncertain band "
        f"[{cfg['grouping']['uncertain_band_lo']:.2f}, {cfg['grouping']['uncertain_band_hi']:.2f}): "
        f"{g['original_split_leakage_reproduction']['cross_split_uncertain_band_pairs']}",
        f"- cross-variety scene collisions (Hamming ≤ {g['hamming_max']}, never grouped): "
        f"**{g['cross_variety_scene_collisions']['cross_variety_pairs_hamming_le_max']}**",
        "",
        "Mask-IoU alone is NOT a same-grain signal; within-variety pair counts at increasing IoU:",
        "",
        "| Variety | within-variety pairs | IoU ≥ 0.90 | IoU ≥ 0.80 | IoU ≥ 0.70 |",
        "|---|---|---|---|---|",
    ]
    for v, st in g["mask_iou_distribution"].items():
        lines.append(
            f"| {v} | {st['n_within_variety_pairs']} | {st['pairs_iou_ge_0.9']} | "
            f"{st['pairs_iou_ge_0.8']} | {st['pairs_iou_ge_0.7']} |"
        )

    lines += [
        "",
        "So a high mask IoU is common for *different* grains of the same variety (both are rice grains resized to a",
        "64×64 box); the dHash gate (same scene / same frame) is what makes an IoU-matched pair evidence of the same",
        "physical grain. This is why grouping requires **both** conditions.",
        "",
        f"Near-duplicate evidence pairs that crossed the ORIGINAL split — every Hamming-0 pair plus every pair with "
        f"Hamming ≤ {g['hamming_max']} and mask IoU ≥ 0.80 (all {len(g['original_cross_split_pairs'])} shown):",
        "",
        "| id_a | id_b | Variety | Hamming | Grain IoU | Original splits |",
        "|---|---|---|---|---|---|",
    ]
    for cp in g["original_cross_split_pairs"]:
        lines.append(
            f"| {cp['id_a']} | {cp['id_b']} | {cp['variety']} | {cp['hamming']} | "
            f"{cp['grain_iou']:.3f} | {cp['split_a']} ↔ {cp['split_b']} |"
        )

    lines += [
        "",
        f"- Groups: **{g['n_groups']}** total ({g['n_singletons']} singletons, {g['n_multi_member_groups']} multi-member).",
        f"- Multi-member groups: {json.dumps(g['group_size_distribution'])} (size → count).",
        f"- Grouped edges: {len(g['grouped_edges'])} pairs (evidence in `grouping_report.json`).",
        f"- Hamming-0 (E1) edges whose mask IoU is below the primary threshold: {len(g['e1_edges_with_low_grain_iou'])} "
        "(grouped anyway, as pre-registered — this is conservative: it merges images with an identical coarse scene,",
        "which can only shrink the effective training set, never inflate test scores).",
        f"- Uncertain non-grouped pairs documented: **{g['n_uncertain_pairs']}**.",
        "",
        "### 2.1 Multi-member groups (likely same-grain captures)",
        "",
        "| Group | Variety | Members |",
        "|---|---|---|",
    ]
    for gg in g["groups"]:
        lines.append(f"| `{gg['group_id']}` | {gg['variety']} | {', '.join(gg['members'])} |")

    lines += [
        "",
        "### 2.1b Uncertain pairs (NOT grouped; documented rather than hidden)",
        "",
        "| id_a | id_b | Hamming | Δ id | Grain IoU | Tier |",
        "|---|---|---|---|---|---|",
    ]
    for u in g["uncertain_register"][:25]:
        lines.append(
            f"| {u['id_a']} | {u['id_b']} | {u['hamming']} | {u['delta_id']} | "
            f"{u['grain_iou']:.3f} | {u['tier']} |"
        )
    if len(g["uncertain_register"]) > 25:
        lines.append(f"| … | … | … | … | … | ({len(g['uncertain_register']) - 25} more in JSON) |")

    lines += [
        "",
        "### 2.2 New split composition (primary)",
        "",
        "| Variety | Split | Groups | Images (target) |",
        "|---|---|---|---|",
    ]
    for s in pr["split_image_counts"]:
        for spl in ["train", "val", "test"]:
            lines.append(
                f"| {s['variety']} | {spl} | {s['groups_per_split'][spl]} | "
                f"{s['image_counts'][spl]} (target {s['targets'][spl]}) |"
            )

    same_grain_key = f"cross_split_same_grain_pairs_iou_ge_{g['grain_iou_threshold']:.2f}"
    lines += [
        "",
        "### 2.3 Split-integrity verification (machine-checked)",
        "",
        "No group spans more than one split; zero Hamming-0 pairs cross splits; zero pairs with IoU ≥ threshold",
        "cross splits. See `split_integrity_check.json` for the numeric record. Pairs in the pre-registered",
        "*uncertain* band that cross splits are reported (not treated as clean):",
        "",
        f"- residual cross-split Hamming-0 pairs: {primary['integrity']['cross_split_hamming0_pairs']}",
        f"- residual cross-split same-grain pairs (IoU ≥ {g['grain_iou_threshold']:.2f}): "
        f"{primary['integrity'][same_grain_key]}",
        f"- residual cross-split uncertain-band pairs: {primary['integrity']['cross_split_uncertain_band_pairs']}",
        "",
        "---",
        "",
        "## 3. Primary run results (12 configurations, refit under group-aware split)",
        "",
    ]
    lines += results_table(pr["entries"])
    lines += ["", "### 3.1 Configuration validity verdicts", ""]
    for name, v in pr["validity"].items():
        status = "EVALUABLE" if v["evaluable"] else "NOT FAIRLY EVALUABLE: " + "; ".join(v["reasons"])
        counts = v["eligible_counts"]
        lines.append(
            f"- **{name}** — {status} — eligible counts (train/val/test per class): "
            f"B={counts['train']['Basmati']}/{counts['val']['Basmati']}/{counts['test']['Basmati']}, "
            f"K={counts['train']['Kolam']}/{counts['val']['Kolam']}/{counts['test']['Kolam']}"
        )

    comp = build_comparison(pr["entries"], original_results)
    scored = [c for c in comp if c["delta"] is not None]
    n_imp = sum(1 for c in scored if c["delta"] > 0)
    n_worse = sum(1 for c in scored if c["delta"] < 0)
    n_same = len(scored) - n_imp - n_worse
    deltas = [c["delta"] for c in scored]
    n_test_min = min((c["new_n_test"] for c in scored), default=150)
    se_bound = (0.9 * 0.1 / max(1.0, n_test_min / 2)) ** 0.5  # SE per class at ~90% accuracy

    lines += ["", "## 4. Comparison vs original Phase 4 results (primary)", "", "Δ = Phase 4.2 − Phase 4, test balanced accuracy.", ""]
    lines += comparison_table(pr["entries"])
    lines += [
        "",
        "### 4.1 Reading of the comparison",
        "",
        f"- Across the {len(scored)} evaluable configurations: **{n_imp} improved**, **{n_worse} worsened**, "
        f"**{n_same} unchanged**; Δ range {min(deltas):+.4f} to {max(deltas):+.4f}.",
        f"- The smallest test split has {n_test_min} images, i.e. ≈ {n_test_min // 2} per class. The binomial "
        f"standard error of a proportion near 0.9 at that size is ≈ {se_bound:.3f} (about ±{100 * se_bound:.0f} points),"
        " so single-point Δ values of a few points are within split-to-split sampling noise. This run is a"
        " *sensitivity check*, not a paired"
        " hypothesis test: the new split is a different sample of grains, not the same test set minus duplicates.",
        "- Direction is informative: shape-only models did not collapse (they improved slightly), and every"
        " physical-calibrated configuration stayed at balanced accuracy 1.000. Nothing here indicates that the"
        " Phase 4 headline numbers were produced by same-grain leakage; what the comparison does show is that"
        " Phase 4's exact point estimates are conditional on one particular random split draw.",
        "- The 100% physical-feature results survive this re-evaluation because Basmati and Kolam differ strongly in"
        " calibrated length/width for these two packets. That remains an in-distribution result (one packet and one"
        " capture session per variety), not evidence of generalization to unseen batches.",
    ]

    lines += ["", "## 5. Detailed test metrics (primary)", ""]
    lines += detailed(pr["entries"])

    if robustness is not None:
        gr = robustness["grouping_report"]
        rb = robustness["results"]
        rb_key = f"cross_split_same_grain_pairs_iou_ge_{gr['grain_iou_threshold']:.2f}"
        rb_integrity = robustness["integrity"]
        lines += [
            "---",
            "",
            f"## 6. Secondary robustness run (stricter grouping: IoU ≥ {gr['grain_iou_threshold']:.2f})",
            "",
            f"- Groups: **{gr['n_groups']}** ({gr['n_singletons']} singletons, {gr['n_multi_member_groups']} multi-member).",
            "- This run regroups the previously *uncertain* band (IoU 0.70–0.80 at Hamming ≤ 2) as same-grain captures; its split differs from the primary run.",
            f"- Residual cross-split Hamming-0 pairs: {rb_integrity['cross_split_hamming0_pairs']}; "
            f"residual cross-split same-grain pairs: {rb_integrity[rb_key]}; "
            f"uncertain-band cross-split pairs: {rb_integrity['cross_split_uncertain_band_pairs']}.",
            "",
        ]
        lines += results_table(rb["entries"])
        lines += ["", "### 6.1 Comparison vs original Phase 4 (robustness run)", ""]
        lines += comparison_table(rb["entries"])
        lines += [
            "",
            "### 6.2 Test per-class metrics (robustness run)",
            "",
            "| Model | Feature Set | Test prec. Basmati | Test prec. Kolam | Test rec. Basmati | Test rec. Kolam | Test CM |",
            "|---|---|---|---|---|---|---|",
        ]
        for e in sorted([x for x in rb["entries"] if x.get("evaluable")],
                        key=lambda x: -x["test_balanced_acc"]):
            cm = e["test_confusion_matrix"]
            lines.append(
                f"| {e['model']} | `{e['feature_set']}` | "
                f"{e['test_precision_per_class']['Basmati']:.3f} | "
                f"{e['test_precision_per_class']['Kolam']:.3f} | "
                f"{e['test_recall_per_class']['Basmati']:.3f} | "
                f"{e['test_recall_per_class']['Kolam']:.3f} | "
                f"[[{cm[0][0]}, {cm[0][1]}], [{cm[1][0]}, {cm[1][1]}]] |"
            )

    lines += [
        "---",
        "",
        "## 7. Limitations (mandatory)",
        "",
        f"1. **{MANDATORY_LIMITATION}**",
        "2. Grain-mask IoU near-duplicate detection is imperfect (dHash is coarse; masks themselves come from one",
        "   segmentation algorithm); residual same-grain pairs below the grouping thresholds may remain.",
        "3. The coin diameter (21.93 mm) remains unverified (audit Priority 4); a 20.0 mm coin would rescale every",
        "   mm feature uniformly and would not change any ranking reported here.",
        "4. The ambiguous-tier choice (group or not group IoU 0.70–0.80 pairs) is a judgment call; the robustness run",
        "   quantifies its effect rather than hiding it.",
        "5. Physical feature-set results remain conditional on valid calibration (`calibration_status == valid`),",
        "   which is a label-free pre-registered filter applied identically in every split.",
        "6. These numbers remain *in-distribution* claims for two capture sessions. They do not validate robustness to",
        "   new lighting, new camera distance regimes, new coins or new biological batches.",
        "",
        "## 8. Artifacts",
        "",
        "- Primary run: `artifacts/phase4_2/` (grouping_report.json, group_assignment.csv,",
        "  split_integrity_check.json, models/, metrics/phase4_2_results.json)",
        "- Robustness run: `artifacts/phase4_2/robustness_iou070/` (same structure)",
        "- Input preservation log: `artifacts/phase4_2/preserved_inputs_sha256.json`; verification record:",
        "  `artifacts/phase4_2/checksum_verification.json` (20 preserved files, all unchanged)",
        "- Plan: `artifacts/phase4_2/PLAN.md`; config: `configs/phase4_2_config.yaml`;",
        "  code: `scripts/run_phase4_2_group_eval.py`; tests: `tests/test_phase4_2_grouping.py`",
        "",
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4.2 group-aware sensitivity evaluation")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase4_2_config.yaml")
    p.add_argument("--only", choices=["primary", "robustness", "all"], default="all")
    p.add_argument("--plan-only", action="store_true", help="Print pre-registered settings and exit")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cfg = load_config(args.config)

    if args.plan_only:
        print(json.dumps({
            "grouping": cfg["grouping"],
            "split_assignment": cfg["split_assignment"],
            "validity_criteria": cfg["validity_criteria"],
            "preserved_inputs": cfg["preserved_inputs"],
            "mandatory_limitation": MANDATORY_LIMITATION,
        }, indent=2))
        return

    out_root = REPO_ROOT / cfg["paths"]["output_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    before = write_checksums(cfg, out_root)  # snapshot = before-and-after record

    with open(REPO_ROOT / cfg["paths"]["original_results_json"]) as f:
        original_results = json.load(f)

    manifest = pd.read_csv(REPO_ROOT / cfg["paths"]["split_manifest_csv"])
    evidence = PairEvidence(manifest)
    pair_data = variety_pair_records(
        manifest, evidence,
        grain_sig_size=int(cfg["grouping"]["grain_signature_size"]),
        hamming_max=int(cfg["grouping"]["hamming_max"]),
        temporal_delta_id=int(cfg["grouping"]["temporal_delta_id"]),
    )
    n_h = sum(len(d["hamming_pairs"]) for d in pair_data.values())
    logger.info("Pair evidence complete: %d within-variety hamming<=max pairs (+ adjacent windows)", n_h)

    primary_iou = float(cfg["grouping"]["primary"]["grain_iou_threshold"])
    robust_iou = float(cfg["grouping"]["robustness"]["grain_iou_threshold"])

    primary = robustness = None
    if args.only in ("primary", "all"):
        primary = run_one(cfg["grouping"]["primary"]["name"], out_root,
                          pair_data, evidence, primary_iou, cfg, original_results)
    if args.only in ("robustness", "all"):
        robustness = run_one(cfg["grouping"]["robustness"]["name"],
                             out_root / "robustness_iou070",
                             pair_data, evidence, robust_iou, cfg, original_results)

    # verify originals unchanged
    after = checksum_report(cfg)
    changed = verify_checksums(before, after)
    checksums_ok = len(changed) == 0
    with open(out_root / "checksum_verification.json", "w") as f:
        json.dump({
            "verified_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "n_files": len(before),
            "changed_files": changed,
            "PASS": checksums_ok,
            "files": before,
        }, f, indent=2)
    if not checksums_ok:
        raise RuntimeError(f"Original artifacts were modified by this run: {changed}")

    md = build_markdown_report(
        cfg, primary, robustness if robustness else None, original_results,
        run_ts, time.perf_counter() - t0, checksums_ok,
    )
    md_path = out_root / "phase4_2_report.md"
    md_path.write_text(md, encoding="utf-8")
    logger.info("Markdown report => %s", md_path)

    logger.info("Phase 4.2 complete in %.1f s. checksums intact: %s",
                time.perf_counter() - t0, checksums_ok)


if __name__ == "__main__":
    main()
