#!/usr/bin/env python3
"""Run Phase 1: Dataset Audit for DhanyaDrishti AI.

Validates dataset folders, checks integrity, counts images per variety,
identifies corruptions and duplicates, and outputs reproducible manifests
and reports.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Add project root to sys.path so src package is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.audit import AuditConfig, DatasetAuditor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DhanyaDrishti AI - Phase 1: Dataset Audit",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=os.getenv("DATASET_ROOT", "Dataset"),
        help="Path to dataset root folder containing class directories (Basmati and Kolam)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dataset_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=None,
        help="Path where the CSV manifest will be saved",
    )
    parser.add_argument(
        "--json-report-path",
        type=str,
        default=None,
        help="Path where the JSON audit report will be saved",
    )
    parser.add_argument(
        "--md-report-path",
        type=str,
        default=None,
        help="Path where the Markdown audit report will be saved",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Load configuration
    config_file = Path(args.config)
    if config_file.is_file():
        config = AuditConfig.from_yaml(config_file)
        # CLI argument overrides config file if explicitly provided or different from default
        if args.dataset_root != "Dataset" or not config.dataset_root:
            config.dataset_root = Path(args.dataset_root)
    else:
        config = AuditConfig(dataset_root=Path(args.dataset_root))

    if args.manifest_path:
        config.manifest_path = Path(args.manifest_path)
    if args.json_report_path:
        config.json_report_path = Path(args.json_report_path)
    if args.md_report_path:
        config.md_report_path = Path(args.md_report_path)

    print("=" * 70)
    print("  DHANYADRISHTI AI — PHASE 1: DATASET AUDIT")
    print("=" * 70)
    print(f"Dataset root:          {config.dataset_root.resolve()}")
    print(f"Target classes:        {list(config.class_folders.keys())}")
    print(f"Supported formats:     {config.supported_formats}")
    print(f"CSV Manifest output:   {config.manifest_path}")
    print(f"JSON Report output:    {config.json_report_path}")
    print(f"Markdown Report output:{config.md_report_path}")
    print("-" * 70)

    auditor = DatasetAuditor(config=config)

    # 1. Structure validation
    is_valid, errors = auditor.validate_dataset_structure()
    if not is_valid:
        print("\n[ERROR] Dataset structure validation failed:")
        for err in errors:
            print(f"  - {err}")
        print("\nAudit aborted. Please verify dataset paths.")
        return 1

    print("[INFO] Dataset structure verified. Scanning files and checking integrity...")

    # 2. Run audit
    records, summary = auditor.run_audit()

    # 3. Save outputs
    manifest_saved = auditor.save_manifest_csv(records)
    json_saved = auditor.save_json_report(summary)
    md_saved = auditor.save_markdown_report(summary)

    # 4. Display terminal report
    print("\n" + "=" * 70)
    print("  AUDIT SUMMARY RESULTS")
    print("=" * 70)
    print(f"Status:                      {summary['status']}")
    print(f"Total images discovered:     {summary['total_images_discovered']}")
    for cls_name, count in summary["images_discovered_per_class"].items():
        valid_cnt = summary["valid_images_per_class"].get(cls_name, 0)
        print(f"  - {cls_name:10s}:            {count} discovered ({valid_cnt} valid)")
    print(f"Valid readable images:       {summary['valid_images_count']}")
    print(f"Unreadable / corrupt images: {summary['unreadable_images_count']}")
    print(f"Exact duplicate images:      {summary['duplicate_images_count']}")
    print(f"Cross-class duplicate count: {summary['cross_class_duplicates_count']}")
    print(f"Unique resolutions found:    {summary['unique_resolutions']}")
    print(f"Formats detected:            {summary['formats_breakdown']}")

    print("\n" + "-" * 70)
    print("Generated Artifacts:")
    print(f"  [CSV Manifest]     -> {manifest_saved.resolve()}")
    print(f"  [JSON Report]      -> {json_saved.resolve()}")
    print(f"  [Markdown Report]  -> {md_saved.resolve()}")
    print("=" * 70)
    print("[SUCCESS] Phase 1: Dataset Audit completed successfully.\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
