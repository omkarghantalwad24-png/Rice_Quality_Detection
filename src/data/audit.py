"""Dataset auditing and manifest generation for DhanyaDrishti AI.

Inspects dataset structure, recursively discovers supported image formats,
validates folder existence, counts images per class, identifies corrupt/unreadable files,
detects exact duplicates via cryptographic hashes, and outputs reproducible manifests
and comprehensive audit reports.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image
import yaml


SUPPORTED_FORMATS_DEFAULT = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
DEFAULT_CLASS_FOLDERS = {"Basmati": "Basmati", "Kolam": "Kolam"}
DEFAULT_BATCHES = {"Basmati": "batch_basmati_01", "Kolam": "batch_kolam_01"}


@dataclass
class AuditConfig:
    """Configuration for dataset auditing."""

    dataset_root: Path = Path("Dataset")
    class_folders: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CLASS_FOLDERS))
    supported_formats: Tuple[str, ...] = SUPPORTED_FORMATS_DEFAULT
    manifest_path: Path = Path("data/manifests/dataset_manifest.csv")
    json_report_path: Path = Path("artifacts/reports/dataset_audit_report.json")
    md_report_path: Path = Path("artifacts/reports/dataset_audit_report.md")
    default_batches: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BATCHES))

    @classmethod
    def from_yaml(cls, yaml_path: Path | str) -> AuditConfig:
        """Load configuration from a YAML file."""
        path = Path(yaml_path)
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        ds = raw.get("dataset", {})
        audit = raw.get("audit", {})

        return cls(
            dataset_root=Path(ds.get("dataset_root", "Dataset")),
            class_folders=ds.get("class_folders", DEFAULT_CLASS_FOLDERS),
            supported_formats=tuple(
                fmt.lower() for fmt in ds.get("supported_formats", SUPPORTED_FORMATS_DEFAULT)
            ),
            manifest_path=Path(audit.get("manifest_path", "data/manifests/dataset_manifest.csv")),
            json_report_path=Path(
                audit.get("json_report_path", "artifacts/reports/dataset_audit_report.json")
            ),
            md_report_path=Path(
                audit.get("md_report_path", "artifacts/reports/dataset_audit_report.md")
            ),
            default_batches=audit.get("default_batches", DEFAULT_BATCHES),
        )


@dataclass
class ImageRecord:
    """Individual image record for the manifest."""

    image_id: str
    relative_path: str
    variety_label: str
    batch_id: str
    capture_session: str
    width: Optional[int]
    height: Optional[int]
    channels: Optional[int]
    file_format: str
    file_size_bytes: int
    sha256: str
    audit_status: str  # 'valid', 'duplicate', 'unreadable', 'unsupported_format'
    duplicate_of: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DatasetAuditor:
    """Performs non-destructive dataset discovery, verification, and reporting."""

    def __init__(self, config: Optional[AuditConfig] = None):
        self.config = config or AuditConfig()

    def validate_dataset_structure(self) -> Tuple[bool, List[str]]:
        """Validates that dataset root and required class folders exist."""
        errors: List[str] = []
        root = self.config.dataset_root

        if not root.exists():
            errors.append(f"Dataset root directory does not exist: {root.resolve()}")
            return False, errors

        if not root.is_dir():
            errors.append(f"Dataset root path is not a directory: {root.resolve()}")
            return False, errors

        for label, folder_name in self.config.class_folders.items():
            class_dir = root / folder_name
            if not class_dir.exists():
                errors.append(
                    f"Required class directory for '{label}' is missing: {class_dir.resolve()}"
                )
            elif not class_dir.is_dir():
                errors.append(
                    f"Class path for '{label}' exists but is not a directory: {class_dir.resolve()}"
                )

        return len(errors) == 0, errors

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        """Compute SHA-256 hash in 64KB blocks."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def extract_capture_session(stem: str) -> str:
        """Extract capture session date/tag from filename if available, else 'unknown'."""
        match = re.search(r"(\d{8})", stem)
        if match:
            return match.group(1)
        return "session_01"

    def discover_class_files(self, class_dir: Path) -> Tuple[List[Path], List[Path]]:
        """Recursively discover supported images and record any unsupported files.

        Returns:
            Tuple of (supported_image_paths, unsupported_file_paths), sorted deterministically.
        """
        supported_files: List[Path] = []
        unsupported_files: List[Path] = []

        if not class_dir.exists() or not class_dir.is_dir():
            return supported_files, unsupported_files

        for root_path, _, filenames in os.walk(class_dir):
            for name in filenames:
                file_path = Path(root_path) / name
                ext = file_path.suffix.lower()
                if ext in self.config.supported_formats:
                    supported_files.append(file_path)
                else:
                    unsupported_files.append(file_path)

        # Deterministic sorting
        supported_files.sort(key=lambda p: str(p.as_posix()))
        unsupported_files.sort(key=lambda p: str(p.as_posix()))
        return supported_files, unsupported_files

    def inspect_image_file(
        self,
        file_path: Path,
        label: str,
        image_id: str,
    ) -> ImageRecord:
        """Inspect a single image file without modifying it."""
        # Compute clean relative path with forward slashes
        try:
            rel_path = file_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            rel_path = file_path.as_posix()

        try:
            file_size = file_path.stat().st_size
        except OSError as e:
            return ImageRecord(
                image_id=image_id,
                relative_path=rel_path,
                variety_label=label,
                batch_id=self.config.default_batches.get(label, f"batch_{label.lower()}"),
                capture_session=self.extract_capture_session(file_path.stem),
                width=None,
                height=None,
                channels=None,
                file_format=file_path.suffix.upper().lstrip("."),
                file_size_bytes=0,
                sha256="",
                audit_status="unreadable",
                notes=f"Stat error: {str(e)}",
            )

        sha256_hash = self.compute_sha256(file_path)
        batch_id = self.config.default_batches.get(label, f"batch_{label.lower()}")
        session_id = self.extract_capture_session(file_path.stem)

        # Attempt safe opening with PIL
        try:
            with Image.open(file_path) as img:
                # Verify header integrity
                img.verify()

            # verify() closes/invalidates the image, reopen to inspect dimensions and mode safely
            with Image.open(file_path) as img:
                width, height = img.size
                img_format = (img.format or file_path.suffix.upper().lstrip(".")).upper()
                mode = img.mode
                # Estimate channels from mode
                mode_channel_map = {"RGB": 3, "RGBA": 4, "L": 1, "CMYK": 4, "YCbCr": 3, "1": 1}
                channels = mode_channel_map.get(mode, len(img.getbands()) if hasattr(img, "getbands") else 3)

                if width <= 0 or height <= 0:
                    return ImageRecord(
                        image_id=image_id,
                        relative_path=rel_path,
                        variety_label=label,
                        batch_id=batch_id,
                        capture_session=session_id,
                        width=width,
                        height=height,
                        channels=channels,
                        file_format=img_format,
                        file_size_bytes=file_size,
                        sha256=sha256_hash,
                        audit_status="unreadable",
                        notes=f"Invalid dimensions: {width}x{height}",
                    )

                return ImageRecord(
                    image_id=image_id,
                    relative_path=rel_path,
                    variety_label=label,
                    batch_id=batch_id,
                    capture_session=session_id,
                    width=width,
                    height=height,
                    channels=channels,
                    file_format=img_format,
                    file_size_bytes=file_size,
                    sha256=sha256_hash,
                    audit_status="valid",
                    notes="",
                )
        except Exception as e:
            return ImageRecord(
                image_id=image_id,
                relative_path=rel_path,
                variety_label=label,
                batch_id=batch_id,
                capture_session=session_id,
                width=None,
                height=None,
                channels=None,
                file_format=file_path.suffix.upper().lstrip("."),
                file_size_bytes=file_size,
                sha256=sha256_hash,
                audit_status="unreadable",
                notes=f"Image decode error: {type(e).__name__}: {str(e)}",
            )

    def run_audit(self) -> Tuple[List[ImageRecord], Dict[str, Any]]:
        """Run full dataset audit.

        Returns:
            Tuple of (list_of_image_records, audit_summary_dictionary)
        """
        is_valid_structure, structure_errors = self.validate_dataset_structure()
        if not is_valid_structure:
            summary = {
                "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_root": str(self.config.dataset_root.as_posix()),
                "status": "FAILED",
                "errors": structure_errors,
                "counts_per_class": {},
                "total_discovered": 0,
            }
            return [], summary

        root = self.config.dataset_root
        all_records: List[ImageRecord] = []
        unsupported_by_class: Dict[str, List[str]] = {}
        counts_discovered: Dict[str, int] = {}

        # 1. Discover files deterministically per class
        for label, folder_name in self.config.class_folders.items():
            class_dir = root / folder_name
            supported, unsupported = self.discover_class_files(class_dir)
            counts_discovered[label] = len(supported)
            if unsupported:
                unsupported_by_class[label] = [p.as_posix() for p in unsupported]

            # Generate stable deterministic image IDs per class: e.g. BASMATI_0001, KOLAM_0001
            for idx, file_path in enumerate(supported, start=1):
                image_id = f"{label.upper()}_{idx:04d}"
                record = self.inspect_image_file(file_path, label, image_id)
                all_records.append(record)

        # 2. Duplicate detection by SHA-256
        hash_to_primary_record: Dict[str, ImageRecord] = {}
        duplicate_groups: Dict[str, List[str]] = {}
        cross_class_duplicates: List[Dict[str, Any]] = []

        for record in all_records:
            if not record.sha256:
                continue

            if record.sha256 in hash_to_primary_record:
                primary = hash_to_primary_record[record.sha256]
                record.audit_status = "duplicate"
                record.duplicate_of = primary.image_id
                note = f"Exact duplicate of {primary.image_id} ({primary.relative_path})"
                record.notes = f"{record.notes}; {note}".strip("; ")

                if record.sha256 not in duplicate_groups:
                    duplicate_groups[record.sha256] = [primary.image_id]
                duplicate_groups[record.sha256].append(record.image_id)

                if primary.variety_label != record.variety_label:
                    cross_class_duplicates.append(
                        {
                            "sha256": record.sha256,
                            "primary_id": primary.image_id,
                            "primary_class": primary.variety_label,
                            "primary_path": primary.relative_path,
                            "duplicate_id": record.image_id,
                            "duplicate_class": record.variety_label,
                            "duplicate_path": record.relative_path,
                        }
                    )
            else:
                hash_to_primary_record[record.sha256] = record

        # 3. Aggregate statistics
        total_discovered = len(all_records)
        valid_records = [r for r in all_records if r.audit_status == "valid"]
        duplicate_records = [r for r in all_records if r.audit_status == "duplicate"]
        unreadable_records = [r for r in all_records if r.audit_status == "unreadable"]

        dimensions_set: Set[Tuple[int, int]] = set()
        dimensions_breakdown: Dict[str, int] = {}
        formats_breakdown: Dict[str, int] = {}
        channels_breakdown: Dict[str, int] = {}
        valid_per_class: Dict[str, int] = {}

        for r in all_records:
            formats_breakdown[r.file_format] = formats_breakdown.get(r.file_format, 0) + 1
            if r.channels is not None:
                ch_key = f"{r.channels}-channel"
                channels_breakdown[ch_key] = channels_breakdown.get(ch_key, 0) + 1

            if r.width and r.height:
                dim_str = f"{r.width}x{r.height}"
                dimensions_set.add((r.width, r.height))
                dimensions_breakdown[dim_str] = dimensions_breakdown.get(dim_str, 0) + 1

            if r.audit_status == "valid":
                valid_per_class[r.variety_label] = valid_per_class.get(r.variety_label, 0) + 1

        summary = {
            "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_root": str(self.config.dataset_root.as_posix()),
            "status": "PASSED" if is_valid_structure else "FAILED",
            "structure_errors": structure_errors,
            "total_images_discovered": total_discovered,
            "images_discovered_per_class": counts_discovered,
            "valid_images_count": len(valid_records),
            "valid_images_per_class": valid_per_class,
            "duplicate_images_count": len(duplicate_records),
            "duplicate_groups_count": len(duplicate_groups),
            "cross_class_duplicates_count": len(cross_class_duplicates),
            "cross_class_duplicates": cross_class_duplicates,
            "unreadable_images_count": len(unreadable_records),
            "unreadable_images": [r.to_dict() for r in unreadable_records],
            "unsupported_files_count": sum(len(v) for v in unsupported_by_class.values()),
            "unsupported_files": unsupported_by_class,
            "dimensions_breakdown": dimensions_breakdown,
            "unique_resolutions": [f"{w}x{h}" for w, h in sorted(dimensions_set)],
            "formats_breakdown": formats_breakdown,
            "channels_breakdown": channels_breakdown,
        }

        return all_records, summary

    def save_manifest_csv(self, records: List[ImageRecord], output_path: Optional[Path] = None) -> Path:
        """Save image records to reproducible CSV manifest."""
        out = output_path or self.config.manifest_path
        out.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "image_id",
            "relative_path",
            "variety_label",
            "batch_id",
            "capture_session",
            "width",
            "height",
            "channels",
            "file_format",
            "file_size_bytes",
            "sha256",
            "audit_status",
            "duplicate_of",
            "notes",
        ]

        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                writer.writerow(record.to_dict())

        return out

    def save_json_report(self, summary: Dict[str, Any], output_path: Optional[Path] = None) -> Path:
        """Save audit summary to JSON file."""
        out = output_path or self.config.json_report_path
        out.parent.mkdir(parents=True, exist_ok=True)

        with open(out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return out

    def save_markdown_report(self, summary: Dict[str, Any], output_path: Optional[Path] = None) -> Path:
        """Save human-readable audit report to Markdown file."""
        out = output_path or self.config.md_report_path
        out.parent.mkdir(parents=True, exist_ok=True)

        md_lines = [
            "# DhanyaDrishti AI — Dataset Audit Report",
            "",
            f"**Audit Timestamp (UTC):** `{summary.get('audit_timestamp_utc')}`  ",
            f"**Dataset Root:** `{summary.get('dataset_root')}`  ",
            f"**Audit Status:** `{summary.get('status')}`  ",
            "",
            "## 1. Executive Summary",
            "",
            "| Metric | Count |",
            "|---|---|",
            f"| Total Images Discovered | **{summary.get('total_images_discovered', 0)}** |",
            f"| Valid Readable Images | **{summary.get('valid_images_count', 0)}** |",
            f"| Unreadable / Corrupt Images | **{summary.get('unreadable_images_count', 0)}** |",
            f"| Duplicate Images (Exact Hash) | **{summary.get('duplicate_images_count', 0)}** |",
            f"| Cross-Class Duplicate Images | **{summary.get('cross_class_duplicates_count', 0)}** |",
            f"| Unsupported Files | **{summary.get('unsupported_files_count', 0)}** |",
            "",
            "## 2. Class Distribution",
            "",
            "| Variety Class | Discovered Images | Valid Images | Expected (PRD) | Discrepancy Note |",
            "|---|---|---|---|---|",
        ]

        expected_counts = {"Basmati": 500, "Kolam": 500}
        discovered_per_class = summary.get("images_discovered_per_class", {})
        valid_per_class = summary.get("valid_images_per_class", {})

        for cls_name in sorted(discovered_per_class.keys()):
            disc = discovered_per_class.get(cls_name, 0)
            val = valid_per_class.get(cls_name, 0)
            exp = expected_counts.get(cls_name, "N/A")
            diff = f"+{disc - exp}" if isinstance(exp, int) and disc > exp else (
                f"{disc - exp}" if isinstance(exp, int) and disc < exp else "Matches PRD"
            )
            md_lines.append(f"| **{cls_name}** | {disc} | {val} | {exp} | {diff} |")

        md_lines.extend([
            "",
            "## 3. Image Dimensions and Formats",
            "",
            "### Dimensions Breakdown",
            "",
            "| Dimensions (WxH) | Count | Share (%) |",
            "|---|---|---|",
        ])

        total_img = summary.get("total_images_discovered", 1) or 1
        for dim, cnt in sorted(summary.get("dimensions_breakdown", {}).items(), key=lambda x: -x[1]):
            pct = (cnt / total_img) * 100
            md_lines.append(f"| `{dim}` | {cnt} | {pct:.2f}% |")

        md_lines.extend([
            "",
            "### File Formats",
            "",
            "| Format | Count |",
            "|---|---|",
        ])
        for fmt, cnt in sorted(summary.get("formats_breakdown", {}).items()):
            md_lines.append(f"| `{fmt}` | {cnt} |")

        md_lines.extend([
            "",
            "### Channels",
            "",
            "| Mode / Channels | Count |",
            "|---|---|",
        ])
        for ch, cnt in sorted(summary.get("channels_breakdown", {}).items()):
            md_lines.append(f"| `{ch}` | {cnt} |")

        # Section 4: Data Quality & Integrity Checks
        md_lines.extend([
            "",
            "## 4. Integrity and Anomaly Checks",
            "",
        ])

        unreadable_cnt = summary.get("unreadable_images_count", 0)
        dup_cnt = summary.get("duplicate_images_count", 0)
        cross_cnt = summary.get("cross_class_duplicates_count", 0)

        if unreadable_cnt == 0:
            md_lines.append("- **Unreadable Files:** None detected. All image files opened and validated successfully.")
        else:
            md_lines.append(f"- **Unreadable Files:** **{unreadable_cnt}** file(s) failed decoding:")
            for item in summary.get("unreadable_images", []):
                md_lines.append(f"  - `{item.get('relative_path')}`: {item.get('notes')}")

        if dup_cnt == 0:
            md_lines.append("- **Exact Duplicates:** None detected. All image hashes are distinct.")
        else:
            md_lines.append(f"- **Exact Duplicates:** **{dup_cnt}** exact file hash duplicate(s) identified.")

        if cross_cnt == 0:
            md_lines.append("- **Cross-Class Duplicates:** None detected.")
        else:
            md_lines.append(f"- **WARNING — Cross-Class Duplicates:** **{cross_cnt}** image(s) exist across both classes:")
            for item in summary.get("cross_class_duplicates", []):
                md_lines.append(
                    f"  - Primary `{item['primary_id']}` ({item['primary_class']}) vs Duplicate `{item['duplicate_id']}` ({item['duplicate_class']})"
                )

        md_lines.extend([
            "",
            "## 5. Next Phase Readiness",
            "",
            "- **Manifest Generated:** Reproducible CSV with stable identifiers (`BASMATI_XXXX`, `KOLAM_XXXX`), dimensions, and SHA-256 hashes.",
            "- **Integrity Constraint Status:** Source images remain untouched.",
            "- **Phase 2 Prerequisite:** Awaiting user review of audit findings before proceeding to Phase 2 (Segmentation & Calibration).",
            "",
        ])

        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))

        return out
