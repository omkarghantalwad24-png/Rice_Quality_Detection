"""
DhanyaDrishti AI — Phase 4.2 Tests
==================================
Tests verify the pre-registered grouping and split-assignment logic on
synthetic data (no dataset IO):
- Union-find closure: transitive grouping of connected pairs.
- Edge rules: Hamming-0 always grouped; E2 uses the IoU threshold;
  uncertain band pairs are NOT grouped.
- Group-stratified split: whole groups in one split, determinism for a seed,
  near-target image counts per class/split.
- Integrity check: no group spans splits; grouped edges never cross splits.
- Uncertain register: IoU 0.70–0.80 pairs excluded (and included at 0.70).
- Validity criteria: small val/test classes -> not fairly evaluable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_phase4_2_group_eval import (  # noqa: E402
    UnionFind,
    assign_group_splits,
    build_groups,
    check_split_integrity,
    eligible_counts,
    group_edge_decision,
    leakage_audit,
    uncertain_register,
    validity_check,
)


def _pair_data(pairs):
    """Build minimal pair_data structure from (id_a, id_b, hamming, iou) tuples,
    assuming ids like BAS_0001 with delta < 3 for every pair, sorted per id."""
    by_var = {"Basmati": [], "Kolam": []}
    for a, b, h, iou in pairs:
        prefix = "BAS" if a.startswith("BAS") else "KOL"
        rec = {"id_a": a, "id_b": b, "hamming": h, "delta_id": abs(int(a[-4:]) - int(b[-4:])), "grain_iou": iou}
        by_var["Basmati" if prefix == "BAS" else "Kolam"].append(rec)
    out = {}
    for variety, recs in by_var.items():
        ids = sorted({r["id_a"] for r in recs} | {r["id_b"] for r in recs})
        out[variety] = {
            "n_images": len(ids) if ids else 0,
            "hamming_pairs": [r for r in recs if r["hamming"] <= 2],
            "temporal_pairs": [r for r in recs if r["hamming"] > 2],
            "_ids": ids,
        }
    return out


# ── Edge rules ───────────────────────────────────────────────────────────────

def test_edge_rule_hamming_zero_always_grouped():
    is_edge, reason = group_edge_decision(0, 0.0, 0.80, 2)
    assert is_edge and "E1" in reason


def test_edge_rule_iou_threshold_respected():
    # At thr=0.80: IoU 0.85 grouped, IoU 0.75 not grouped.
    is_edge, _ = group_edge_decision(2, 0.85, 0.80, 2)
    assert is_edge
    is_edge, _ = group_edge_decision(2, 0.75, 0.80, 2)
    assert not is_edge
    # At thr=0.70: IoU 0.75 IS grouped.
    is_edge, _ = group_edge_decision(2, 0.75, 0.70, 2)
    assert is_edge
    is_edge, _ = group_edge_decision(2, 0.60, 0.70, 2)
    assert not is_edge


def test_edge_rule_hamming_above_max_never_grouped():
    is_edge, _ = group_edge_decision(3, 0.95, 0.80, 2)
    assert not is_edge


# ── Union-find closure ──────────────────────────────────────────────────────

def test_union_find_transitive_closure():
    uf = UnionFind(["a", "b", "c", "d", "e"])
    uf.union("a", "b")
    uf.union("b", "c")
    uf.union("d", "e")
    assert uf.find("a") == uf.find("c")
    assert uf.find("d") == uf.find("e")
    assert uf.find("a") != uf.find("d")


def test_build_groups_transitive_and_singletons():
    # a-b hamming 0; c-d iou 0.9 hamming 2; e-hamming chain b-c iou 0.95
    pair_data = _pair_data([
        ("BAS_0001", "BAS_0002", 0, 0.4),   # grouped via E1
        ("BAS_0002", "BAS_0003", 2, 0.95),  # grouped via E2 -> all three together
        ("BAS_0010", "BAS_0011", 2, 0.60),  # uncertain band -> NOT grouped
        ("KOL_0001", "KOL_0002", 2, 0.85),  # grouped via E2
        ("KOL_0020", "KOL_0021", 1, 0.75),  # uncertain band -> NOT grouped
    ])
    groups_res = build_groups(pair_data, iou_thr=0.80, hamming_max=2,
                              group_prefixes={"Basmati": "BAS", "Kolam": "KOL"})
    groups = {(g["group_id"]): g for g in groups_res["groups"]}
    assert len(groups) == 6  # 3 basmati groups + 3 kolam groups
    # a, b, c same group
    g = groups_res["group_of"]
    assert g["BAS_0001"] == g["BAS_0002"] == g["BAS_0003"]
    # 0010/0011 separate singletons
    assert g["BAS_0010"] != g["BAS_0011"]
    # kolam pair grouped
    assert g["KOL_0001"] == g["KOL_0002"]
    assert g["KOL_0020"] != g["KOL_0021"]


# ── Uncertain register ──────────────────────────────────────────────────────

def test_uncertain_register_tiers():
    pair_data = _pair_data([
        ("BAS_0001", "BAS_0002", 2, 0.75),  # tier a
        ("BAS_0005", "BAS_0006", 4, 0.92),  # tier b (adjacent, hamming > 2)
        ("BAS_0009", "BAS_0010", 2, 0.95),  # certain, not uncertain
        ("BAS_0012", "BAS_0013", 2, 0.65),  # below band, ignored
    ])
    reg = uncertain_register(pair_data, 0.70, 0.80, 2)
    tiers = {(r["id_a"], r["tier"]) for r in reg}
    assert ("BAS_0001", "a_iou_ambiguous_band") in tiers
    assert ("BAS_0005", "b_shaped_match_nonadjacent") in tiers
    assert all(i not in {t[0] for t in tiers} for i in ["BAS_0009", "BAS_0012"])


# ── Split assignment ────────────────────────────────────────────────────────

def _groups_of_sizes(sizes, variety="Basmati"):
    prefix = "BAS" if variety == "Basmati" else "KOL"
    n = 0
    groups = []
    for s in sizes:
        members = [f"{prefix}_{i:04d}" for i in range(n + 1, n + s + 1)]
        n += s
        groups.append({"group_id": f"G_{prefix}_{n:03d}", "variety": variety,
                       "member_ids": members, "size": s})
    return groups


def test_assignment_whole_groups_and_targets():
    groups = _groups_of_sizes([1] * 480 + [3] * 2)  # 486 images total
    split_of, summary = assign_group_splits(groups, {"train": 300, "val": 40, "test": None}, seed=42)
    # every member of a group in same split
    for g in groups:
        splits = {split_of[m] for m in g["member_ids"]}
        assert len(splits) == 1
    counts = summary[0]["image_counts"]
    assert counts["train"] == 300 and counts["val"] == 40
    assert counts["test"] == 486 - 340


def test_assignment_deterministic_for_seed():
    groups = _groups_of_sizes([1] * 50)
    a, _ = assign_group_splits(groups, {"train": 10, "val": 10, "test": None}, seed=7)
    b, _ = assign_group_splits(groups, {"train": 10, "val": 10, "test": None}, seed=7)
    assert a == b


def test_assignment_every_image_assigned():
    groups = _groups_of_sizes([1] * 30) + _groups_of_sizes([2] * 5, variety="Kolam")  # 40 images
    split_of, _ = assign_group_splits(groups, {"train": 15, "val": 5, "test": None}, seed=1)
    assert len(split_of) == 40
    # 30 Basmati > 15+5 and 10 Kolam > 15+5-per-variety → both varieties leave a test remainder
    assert set(split_of.values()) == {"train", "val", "test"}
    # every group entirely inside one split (check via group registry)
    kolam_groups = _groups_of_sizes([2] * 5, variety="Kolam")
    for g in kolam_groups:
        assert len({split_of[m] for m in g["member_ids"]}) == 1


# ── Integrity check ─────────────────────────────────────────────────────────

def test_integrity_pass_on_clean_split():
    pair_data = _pair_data([
        ("BAS_0001", "BAS_0002", 0, 0.1),
        ("BAS_0005", "BAS_0006", 2, 0.85),
    ])
    groups_res = build_groups(pair_data, 0.80, 2, {"Basmati": "BAS", "Kolam": "KOL"})
    split_of, _ = assign_group_splits(groups_res["groups"], {"train": 3, "val": 1, "test": None}, seed=2)
    assignment = pd.DataFrame({
        "image_id": list(split_of.keys()),
        "new_split": list(split_of.values()),
    })
    res = check_split_integrity(assignment, groups_res["groups"], pair_data, 0.80, 2, 0.70, 0.80)
    assert res["PASS"] is True
    assert res["residual_leakage_pairs_total"] == 0
    assert res["cross_split_hamming0_pairs"] == 0


def test_integrity_detects_bad_group_spanning_splits():
    pair_data = _pair_data([])
    groups = _groups_of_sizes([2])  # one group of two members
    assignment = pd.DataFrame({
        "image_id": groups[0]["member_ids"],
        "new_split": ["train", "test"],  # deliberately broken
    })
    res = check_split_integrity(assignment, groups, pair_data, 0.80, 2, 0.70, 0.80)
    assert res["PASS"] is False
    assert res["groups_spanning_multiple_splits"] == [groups[0]["group_id"]]


def test_integrity_detects_cross_split_same_grain_pair():
    """A grouped edge whose two images were assigned to different splits must fail,
    even if no group record spans splits (i.e. an inconsistent assignment table)."""
    pair_data = _pair_data([("BAS_0001", "BAS_0002", 1, 0.95)])
    groups = [{"group_id": "G_BAS_001", "variety": "Basmati",
               "member_ids": ["BAS_0001", "BAS_0002"], "size": 2}]
    assignment = pd.DataFrame({
        "image_id": ["BAS_0001", "BAS_0002"],
        "new_split": ["train", "val"],
    })
    res = check_split_integrity(assignment, groups, pair_data, 0.80, 2, 0.70, 0.80)
    assert res["PASS"] is False
    assert res["residual_leakage_pairs_total"] == 1


# ── Leakage audit ───────────────────────────────────────────────────────────

def test_leakage_audit_counts_only_cross_split_pairs():
    pair_data = _pair_data([
        ("BAS_0001", "BAS_0002", 0, 0.2),     # hamming 0, different grain -> grouped E1
        ("BAS_0005", "BAS_0006", 1, 0.90),    # same grain
        ("BAS_0009", "BAS_0010", 2, 0.75),    # uncertain band
        ("BAS_0020", "BAS_0021", 2, 0.90),    # same split -> not counted
    ])
    split_of = {
        "BAS_0001": "train", "BAS_0002": "test",
        "BAS_0005": "train", "BAS_0006": "val",
        "BAS_0009": "train", "BAS_0010": "test",
        "BAS_0020": "train", "BAS_0021": "train",
    }
    audit = leakage_audit(pair_data, split_of, 0.80, 0.70, 0.80, 2)
    assert audit["cross_split_hamming0_pairs"] == 1
    assert audit["cross_split_same_grain_pairs_iou_ge_0.80"] == 1  # only the IoU>=0.80 pair
    assert audit["cross_split_uncertain_band_pairs"] == 1


# ── Validity criteria ───────────────────────────────────────────────────────

def test_validity_check_fails_small_test_class():
    counts = {"train": {"Basmati": 300, "Kolam": 300},
              "val": {"Basmati": 50, "Kolam": 50},
              "test": {"Basmati": 5, "Kolam": 60}}
    ok, reasons = validity_check(counts, {"min_eligible_per_class_in_val": 10,
                                         "min_eligible_per_class_in_test": 10,
                                         "min_eligible_per_class_in_train": 5,
                                         "min_eligible_total_in_train": 50})
    assert not ok and any("test/Basmati" in r for r in reasons)


def test_validity_check_passes_healthy_counts():
    counts = {"train": {"Basmati": 300, "Kolam": 300},
              "val": {"Basmati": 50, "Kolam": 50},
              "test": {"Basmati": 50, "Kolam": 50}}
    ok, reasons = validity_check(counts, {"min_eligible_per_class_in_val": 10,
                                         "min_eligible_per_class_in_test": 10,
                                         "min_eligible_per_class_in_train": 5,
                                         "min_eligible_total_in_train": 50})
    assert ok and reasons == []


# ── Eligible counts on real-shaped synthetic features ──────────────────────

def test_eligible_counts_respects_filters():
    df = pd.DataFrame({
        "image_id": [f"IMG_{i:03d}" for i in range(20)],
        "split": ["train"] * 10 + ["test"] * 10,
        "variety_label": ["Basmati"] * 5 + ["Kolam"] * 5 + ["Basmati"] * 5 + ["Kolam"] * 5,
        "calibration_status": ["valid"] * 18 + ["uncertain"] * 2,
        "segmentation_status": ["accepted"] * 16 + ["warning"] * 4,
        "feature_a": [1.0] * 20,
        "feature_b": [2.0] * 18 + [None] * 2,  # NaN rows dropped
    })
    counts = eligible_counts(df, ["feature_a", "feature_b"], require_calibration=True,
                             require_accepted_segmentation=False)
    # Train rows 0-9: all valid calibration, no NaN -> 5 Basmati + 5 Kolam.
    assert counts["train"] == {"Basmati": 5, "Kolam": 5}
    # Test rows 15-19 (Kolam): rows 18-19 uncertain calibration AND NaN -> only 3 eligible.
    assert counts["test"]["Kolam"] == 3
    # Test rows 10-14 (Basmati): all valid -> 5 eligible.
    assert counts["test"]["Basmati"] == 5
    # With the accepted-segmentation filter, warning rows (16-19, all Kolam) drop out:
    counts2 = eligible_counts(df, ["feature_a", "feature_b"], require_calibration=True,
                              require_accepted_segmentation=True)
    assert counts2["test"]["Kolam"] == 1 and counts2["test"]["Kolam"] < counts["test"]["Kolam"]
    assert counts2["test"]["Basmati"] == 5
