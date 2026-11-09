"""Unit and integration tests for Phase 1: Dataset Audit."""

import csv
import json
from pathlib import Path
from PIL import Image
import pytest

from src.data.audit import AuditConfig, DatasetAuditor, ImageRecord


def _create_dummy_image(path: Path, size=(64, 64), color=(200, 150, 100), fmt="JPEG"):
    """Helper to create a valid minimal image file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format=fmt)


class TestFolderDiscoveryAndValidation:
    """Tests for validating dataset root and class directories."""

    def test_valid_structure(self, tmp_path):
        ds_root = tmp_path / "Dataset"
        (ds_root / "Basmati").mkdir(parents=True)
        (ds_root / "Kolam").mkdir(parents=True)

        config = AuditConfig(dataset_root=ds_root)
        auditor = DatasetAuditor(config)

        is_valid, errors = auditor.validate_dataset_structure()
        assert is_valid is True
        assert len(errors) == 0

    def test_missing_dataset_root(self, tmp_path):
        non_existent = tmp_path / "NonExistentDataset"
        config = AuditConfig(dataset_root=non_existent)
        auditor = DatasetAuditor(config)

        is_valid, errors = auditor.validate_dataset_structure()
        assert is_valid is False
        assert any("does not exist" in e for e in errors)

    def test_missing_single_class_folder(self, tmp_path):
        ds_root = tmp_path / "Dataset"
        (ds_root / "Basmati").mkdir(parents=True)
        # Kolam folder is intentionally omitted

        config = AuditConfig(dataset_root=ds_root)
        auditor = DatasetAuditor(config)

        is_valid, errors = auditor.validate_dataset_structure()
        assert is_valid is False
        assert any("Kolam" in e and "missing" in e for e in errors)

    def test_recursive_discovery_and_unsupported_files(self, tmp_path):
        ds_root = tmp_path / "Dataset"
        basmati_dir = ds_root / "Basmati"
        nested_dir = basmati_dir / "subfolder"
        nested_dir.mkdir(parents=True)

        # 2 valid images in different folder levels
        _create_dummy_image(basmati_dir / "img1.jpg")
        _create_dummy_image(nested_dir / "img2.png", fmt="PNG")

        # 1 unsupported non-image file
        (basmati_dir / "notes.txt").write_text("not an image", encoding="utf-8")

        config = AuditConfig(dataset_root=ds_root)
        auditor = DatasetAuditor(config)

        supported, unsupported = auditor.discover_class_files(basmati_dir)
        assert len(supported) == 2
        assert len(unsupported) == 1
        assert unsupported[0].name == "notes.txt"


class TestInvalidAndCorruptImages:
    """Tests for handling corrupted, zero-byte, and non-image files."""

    def test_zero_byte_file(self, tmp_path):
        img_path = tmp_path / "zero_byte.jpg"
        img_path.write_bytes(b"")

        auditor = DatasetAuditor()
        record = auditor.inspect_image_file(img_path, label="Basmati", image_id="TEST_0001")

        assert record.audit_status == "unreadable"
        assert record.width is None
        assert record.height is None
        assert "error" in record.notes.lower()

    def test_corrupted_bytes_file(self, tmp_path):
        img_path = tmp_path / "corrupt.jpg"
        img_path.write_bytes(b"NOT_A_VALID_JPEG_HEADER_RANDOM_BYTES_1234567890")

        auditor = DatasetAuditor()
        record = auditor.inspect_image_file(img_path, label="Basmati", image_id="TEST_0002")

        assert record.audit_status == "unreadable"
        assert record.width is None
        assert "error" in record.notes.lower()

    def test_valid_image_inspection(self, tmp_path):
        img_path = tmp_path / "valid.jpg"
        _create_dummy_image(img_path, size=(120, 80))

        auditor = DatasetAuditor()
        record = auditor.inspect_image_file(img_path, label="Basmati", image_id="TEST_0003")

        assert record.audit_status == "valid"
        assert record.width == 120
        assert record.height == 80
        assert record.channels == 3
        assert record.file_format == "JPEG"
        assert len(record.sha256) == 64


class TestLabelAssignmentAndStableIDs:
    """Tests for deterministic label assignment and stable image ID generation."""

    def test_deterministic_labeling_and_ids(self, tmp_path):
        ds_root = tmp_path / "Dataset"
        b_dir = ds_root / "Basmati"
        k_dir = ds_root / "Kolam"
        b_dir.mkdir(parents=True)
        k_dir.mkdir(parents=True)

        _create_dummy_image(b_dir / "b_img2.jpg", color=(10, 10, 10))
        _create_dummy_image(b_dir / "b_img1.jpg", color=(20, 20, 20))
        _create_dummy_image(k_dir / "k_img1.jpg", color=(30, 30, 30))

        config = AuditConfig(dataset_root=ds_root)
        auditor = DatasetAuditor(config)

        records, summary = auditor.run_audit()

        assert len(records) == 3
        basmati_records = [r for r in records if r.variety_label == "Basmati"]
        kolam_records = [r for r in records if r.variety_label == "Kolam"]

        assert len(basmati_records) == 2
        assert len(kolam_records) == 1

        # Check deterministic sorting: b_img1 should be BASMATI_0001, b_img2 BASMATI_0002
        assert basmati_records[0].image_id == "BASMATI_0001"
        assert "b_img1.jpg" in basmati_records[0].relative_path
        assert basmati_records[1].image_id == "BASMATI_0002"
        assert "b_img2.jpg" in basmati_records[1].relative_path

        assert kolam_records[0].image_id == "KOLAM_0001"
        assert kolam_records[0].variety_label == "Kolam"


class TestDuplicateDetection:
    """Tests for detecting exact image duplicates within and across classes."""

    def test_intra_class_duplicate_detection(self, tmp_path):
        ds_root = tmp_path / "Dataset"
        b_dir = ds_root / "Basmati"
        k_dir = ds_root / "Kolam"
        b_dir.mkdir(parents=True)
        k_dir.mkdir(parents=True)

        # Create original and identical duplicate in Basmati
        _create_dummy_image(b_dir / "original.jpg", size=(50, 50), color=(50, 50, 50))
        # Copy exact same bytes to duplicate file
        (b_dir / "duplicate.jpg").write_bytes((b_dir / "original.jpg").read_bytes())

        # Create distinct Kolam image
        _create_dummy_image(k_dir / "unique_k.jpg", size=(50, 50), color=(150, 150, 150))

        config = AuditConfig(dataset_root=ds_root)
        auditor = DatasetAuditor(config)
        records, summary = auditor.run_audit()

        assert summary["duplicate_images_count"] == 1
        assert summary["valid_images_count"] == 2

        dup_record = [r for r in records if r.audit_status == "duplicate"][0]
        assert dup_record.duplicate_of != ""
        assert "Exact duplicate" in dup_record.notes

    def test_cross_class_duplicate_detection(self, tmp_path):
        ds_root = tmp_path / "Dataset"
        b_dir = ds_root / "Basmati"
        k_dir = ds_root / "Kolam"
        b_dir.mkdir(parents=True)
        k_dir.mkdir(parents=True)

        # Place same image content in both classes
        _create_dummy_image(b_dir / "grain_basmati.jpg", size=(50, 50), color=(80, 80, 80))
        (k_dir / "grain_kolam.jpg").write_bytes((b_dir / "grain_basmati.jpg").read_bytes())

        config = AuditConfig(dataset_root=ds_root)
        auditor = DatasetAuditor(config)
        records, summary = auditor.run_audit()

        assert summary["duplicate_images_count"] == 1
        assert summary["cross_class_duplicates_count"] == 1
        assert len(summary["cross_class_duplicates"]) == 1
        cross_dup = summary["cross_class_duplicates"][0]
        assert cross_dup["primary_class"] == "Basmati"
        assert cross_dup["duplicate_class"] == "Kolam"


class TestArtifactGeneration:
    """Tests for saving CSV manifest, JSON report, and Markdown report."""

    def test_manifest_and_reports_output(self, tmp_path):
        ds_root = tmp_path / "Dataset"
        (ds_root / "Basmati").mkdir(parents=True)
        (ds_root / "Kolam").mkdir(parents=True)

        _create_dummy_image(ds_root / "Basmati" / "b1.jpg", color=(200, 100, 50))
        _create_dummy_image(ds_root / "Kolam" / "k1.jpg", color=(50, 100, 200))

        manifest_path = tmp_path / "manifest.csv"
        json_path = tmp_path / "report.json"
        md_path = tmp_path / "report.md"

        config = AuditConfig(
            dataset_root=ds_root,
            manifest_path=manifest_path,
            json_report_path=json_path,
            md_report_path=md_path,
        )
        auditor = DatasetAuditor(config)
        records, summary = auditor.run_audit()

        auditor.save_manifest_csv(records, manifest_path)
        auditor.save_json_report(summary, json_path)
        auditor.save_markdown_report(summary, md_path)

        # Check CSV manifest
        assert manifest_path.exists()
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            assert len(rows) == 2
            assert "image_id" in rows[0]
            assert "sha256" in rows[0]
            assert "audit_status" in rows[0]

        # Check JSON report
        assert json_path.exists()
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert data["status"] == "PASSED"
            assert data["total_images_discovered"] == 2
            assert data["valid_images_count"] == 2

        # Check Markdown report
        assert md_path.exists()
        content = md_path.read_text(encoding="utf-8")
        assert "DhanyaDrishti AI — Dataset Audit Report" in content
        assert "Executive Summary" in content
        assert "Basmati" in content
        assert "Kolam" in content
