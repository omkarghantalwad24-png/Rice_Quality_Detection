"""Reproducible dataset splitting for DhanyaDrishti AI.

Performs stratified train/val/test splitting on original image IDs using
a fixed random seed. Enforces zero data leakage and non-overlapping partitions.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np


class DatasetSplitter:
    """Stratified dataset splitter for original image records."""

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
    ):
        total = train_ratio + val_ratio + test_ratio
        if not (0.999 <= total <= 1.001):
            raise ValueError(f"Split ratios must sum to 1.0; got {total}")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed

    def split_records(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Assigns a 'split' attribute ('train', 'val', 'test') to each record.

        Args:
            records: List of record dictionaries containing 'image_id' and 'variety_label'.

        Returns:
            List of record dictionaries with 'split' assigned.
        """
        # Ensure image_ids are unique
        ids = [r["image_id"] for r in records]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate image_id found in records prior to splitting.")

        rng = np.random.default_rng(self.random_seed)

        # Group by variety_label
        by_class: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            cls = r.get("variety_label", "unknown")
            by_class.setdefault(cls, []).append(r)

        result_records: List[Dict[str, Any]] = []

        for cls_name in sorted(by_class.keys()):
            class_records = by_class[cls_name]
            # Deterministic sorting before shuffle guarantees reproducibility across systems
            class_records.sort(key=lambda x: x["image_id"])
            n = len(class_records)

            indices = np.arange(n)
            rng.shuffle(indices)

            n_train = int(round(n * self.train_ratio))
            n_val = int(round(n * self.val_ratio))
            # Remaining goes to test to ensure exact total
            n_test = n - n_train - n_val

            train_idx = set(indices[:n_train])
            val_idx = set(indices[n_train : n_train + n_val])
            test_idx = set(indices[n_train + n_val :])

            for i, r in enumerate(class_records):
                r_copy = dict(r)
                if i in train_idx:
                    r_copy["split"] = "train"
                elif i in val_idx:
                    r_copy["split"] = "val"
                else:
                    r_copy["split"] = "test"
                result_records.append(r_copy)

        # Final verification
        train_count = sum(1 for r in result_records if r["split"] == "train")
        val_count = sum(1 for r in result_records if r["split"] == "val")
        test_count = sum(1 for r in result_records if r["split"] == "test")

        assert train_count + val_count + test_count == len(records), "Splits do not sum to total records"
        return result_records

    def save_split_manifest(
        self,
        records: List[Dict[str, Any]],
        output_csv_path: Path,
    ) -> Path:
        """Saves split records to CSV file."""
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not records:
            return output_csv_path

        fieldnames = list(records[0].keys())
        # Ensure 'split' is placed prominently
        if "split" in fieldnames:
            fieldnames.remove("split")
            fieldnames.insert(3, "split")

        with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                writer.writerow(r)

        return output_csv_path
