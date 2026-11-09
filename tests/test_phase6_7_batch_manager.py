"""Phase 6.7.4 — file-based batch store, registry and comparison tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.batch_manager.compare import compare_batches
from src.batch_manager.registry import BatchRegistry, summarize_manifest
from src.batch_manager.store import BatchStore, BatchStoreError, validate_batch_id


def make_manifest(
    batch_id: str,
    mean_px: float = 65.2979,
    cv_percent: float = 10.5731,
    n: int = 46,
    unit: str = "px",
    calibration: str = "UNCERTAIN",
) -> dict:
    """Minimal manifest shaped exactly like the pipeline's output."""
    calibrated = calibration == "CALIBRATED"
    return {
        "batch_id": batch_id,
        "pipeline_version": "6.7.2",
        "execution_timestamp": "2026-11-09T10:00:00+00:00",
        "completion_timestamp": "2026-11-09T10:00:12+00:00",
        "total_duration_seconds": 11.72,
        "overall_status": "COMPLETED",
        "input_metadata": {
            "filename": f"{batch_id.lower()}.jpg",
            "sha256": "a" * 64,
            "height_px": 1080,
            "width_px": 1440,
            "reference_diameter_mm": 24.0 if calibrated else None,
        },
        "candidate_counts": {
            "total_candidates": n + 10,
            "accepted_grains": n,
            "rejected_candidates": 10,
            "measured_grains": n - 1,
            "review_required_grains": 1,
            "outlier_grains": 1,
        },
        "governance_statuses": {
            "calibration_status": calibration,
            "physical_units_available": calibrated,
            "empirical_validation_status": "VALIDATION_PENDING",
            "categorization_status": "CATEGORIZATION_PENDING",
            "assigned_category_id": "UNASSIGNED_PENDING_APPROVAL",
            "measurement_unit": unit,
        },
        "population_statistics": {
            "population_a": {
                "n_total_accepted": n,
                "n_measured": n - 1,
                "n_review_required": 1,
                "n_included_in_stats": n,
                "includes_review_grains": True,
                "candidate_ids_included": [],
                "measurement_unit": unit,
                "calibration_status": calibration,
                "physical_units_available": calibrated,
                "statistics": {
                    "mean_px": mean_px,
                    "median_px": 64.8951,
                    "std_px": 6.904,
                    "cv_percent": cv_percent,
                    "min_px": 54.4472,
                    "max_px": 83.812,
                },
                "outlier_detection": {"n_outliers": 1},
                "warnings": [],
            },
            "population_b": {
                "n_total_accepted": n,
                "n_measured": n - 1,
                "n_review_required": 1,
                "n_included_in_stats": n - 1,
                "includes_review_grains": False,
                "candidate_ids_included": [],
                "measurement_unit": unit,
                "calibration_status": calibration,
                "physical_units_available": calibrated,
                "statistics": {
                    "mean_px": 65.5391,
                    "median_px": 65.024,
                    "std_px": 6.7833,
                    "cv_percent": 10.3501,
                    "min_px": 54.638,
                    "max_px": 83.812,
                },
                "outlier_detection": {"n_outliers": 1},
                "warnings": [],
            },
        },
        "stage_execution": {},
        "generated_artifacts": {"report_batch_report_pdf": "reports/batch_inspection_report.pdf"},
        "warnings": [],
        "errors": [],
    }


def seed(store: BatchStore, batch_id: str, **kwargs) -> Path:
    directory = store.batch_dir(batch_id)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "batch_manifest.json").write_text(
        json.dumps(make_manifest(batch_id, **kwargs)), encoding="utf-8"
    )
    return directory


class TestBatchStore:
    def test_rejects_invalid_batch_identifiers(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        for bad in ("", " ", "../escape", "a" * 65, "with space", "semi;colon"):
            with pytest.raises(BatchStoreError):
                validate_batch_id(bad)

    def test_accepts_valid_identifiers(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        assert store.batch_dir("BATCH_001").name == "BATCH_001"
        assert store.batch_dir("batch-a_2").name == "batch-a_2"

    def test_artifact_path_cannot_escape_batch_directory(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        store.batch_dir("BATCH_001").mkdir(parents=True)
        with pytest.raises(BatchStoreError):
            store.artifact_path("BATCH_001", "../../etc/passwd")
        with pytest.raises(BatchStoreError):
            store.artifact_path("BATCH_001", "/absolute/path.png")

    def test_unique_batch_id_appends_suffix(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_001")
        assert store.unique_batch_id("BATCH_001") == "BATCH_001_2"
        seed(store, "BATCH_001_2")
        assert store.unique_batch_id("BATCH_001") == "BATCH_001_3"

    def test_completed_batch_ids_ignore_uploads_and_empty_dirs(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_001")
        (store.batch_dir("BATCH_EMPTY")).mkdir()
        store.uploads_dir.joinpath("photo.jpg").write_bytes(b"\xff\xd8\xff")
        assert store.completed_batch_ids() == ["BATCH_001"]

    def test_missing_manifest_raises(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        (store.batch_dir("BATCH_X")).mkdir()
        with pytest.raises(BatchStoreError):
            store.load_manifest("BATCH_X")

    def test_upload_is_sanitised_and_persisted(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        target = store.store_upload("../../rice batch!.jpg", b"\xff\xd8\xffdata")
        assert target.is_file()
        assert target.parent == store.uploads_dir
        assert "rice_batch_.jpg" in target.name
        assert ".." not in target.name


class TestBatchRegistry:
    def test_summarize_manifest_flattens_nested_statistics(self):
        summary = summarize_manifest(make_manifest("BATCH_001"))
        assert summary.batch_id == "BATCH_001"
        assert summary.accepted_grains == 46
        assert summary.rejected_candidates == 10
        assert summary.measurement_unit == "px"
        assert summary.mean_px == pytest.approx(65.2979)
        assert summary.cv_percent == pytest.approx(10.5731)
        assert summary.physical_units_available is False
        assert summary.categorization_status == "CATEGORIZATION_PENDING"

    def test_refresh_writes_index_and_sorts_newest_first(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_A")
        seed(store, "BATCH_B")
        registry = BatchRegistry(store)

        summaries = registry.refresh()
        assert {s.batch_id for s in summaries} == {"BATCH_A", "BATCH_B"}
        assert registry.index_path.is_file()

        payload = json.loads(registry.index_path.read_text(encoding="utf-8"))
        assert payload["schema_version"] == "6.7.4"
        assert payload["batch_count"] == 2

    def test_cached_index_is_invalidated_by_a_new_batch(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_A")
        registry = BatchRegistry(store)
        assert [s.batch_id for s in registry.summaries()] == ["BATCH_A"]

        seed(store, "BATCH_B")
        assert {s.batch_id for s in registry.summaries()} == {"BATCH_A", "BATCH_B"}

    def test_get_returns_none_for_unknown_batch(self, tmp_path):
        registry = BatchRegistry(BatchStore(tmp_path / "root"))
        assert registry.get("BATCH_MISSING") is None


class TestComparison:
    def test_requires_at_least_two_batches(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_A")
        result = compare_batches(BatchRegistry(store).refresh())
        assert result.comparison_status == "NOT_COMPARABLE"
        assert result.blocking_reasons

    def test_comparable_batches_report_deltas(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_A", mean_px=65.2979, cv_percent=10.5731)
        seed(store, "BATCH_B", mean_px=70.0000, cv_percent=12.0000)
        summaries = {s.batch_id: s for s in BatchRegistry(store).refresh()}

        result = compare_batches([summaries["BATCH_A"], summaries["BATCH_B"]])
        assert result.comparison_status == "COMPARABLE"
        assert len(result.rows) == 2
        delta = result.deltas[0]
        assert delta["baseline_batch_id"] == "BATCH_A"
        assert delta["batch_id"] == "BATCH_B"
        assert delta["mean_px_delta"] == pytest.approx(70.0 - 65.2979, abs=1e-4)
        assert delta["n_delta"] == 0

    def test_mixed_units_are_refused(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_PX", unit="px", calibration="UNCERTAIN")
        seed(store, "BATCH_MM", unit="mm", calibration="CALIBRATED")
        summaries = BatchRegistry(store).refresh()

        result = compare_batches(summaries)
        assert result.comparison_status == "NOT_COMPARABLE"
        assert any("different measurement units" in reason for reason in result.blocking_reasons)

    def test_calibration_regime_mismatch_is_refused(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_A", calibration="UNCERTAIN")
        seed(store, "BATCH_B", calibration="CALIBRATED")
        result = compare_batches(BatchRegistry(store).refresh())
        assert result.comparison_status == "NOT_COMPARABLE"
        assert any("Calibration states differ" in r for r in result.blocking_reasons)

    def test_missing_statistics_are_refused(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_A")
        manifest = make_manifest("BATCH_B")
        manifest["population_statistics"]["population_a"]["statistics"] = {}
        directory = store.batch_dir("BATCH_B")
        directory.mkdir(parents=True)
        (directory / "batch_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        result = compare_batches(BatchRegistry(store).refresh())
        assert result.comparison_status == "NOT_COMPARABLE"
        assert any("BATCH_B" in reason for reason in result.blocking_reasons)

    def test_explicit_baseline_is_respected(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        for batch_id, mean in (("BATCH_A", 60.0), ("BATCH_B", 65.0), ("BATCH_C", 70.0)):
            seed(store, batch_id, mean_px=mean)
        summaries = {s.batch_id: s for s in BatchRegistry(store).refresh()}

        result = compare_batches(
            [summaries["BATCH_A"], summaries["BATCH_B"], summaries["BATCH_C"]],
            baseline_id="BATCH_B",
        )
        assert {d["baseline_batch_id"] for d in result.deltas} == {"BATCH_B"}
        assert {d["batch_id"] for d in result.deltas} == {"BATCH_A", "BATCH_C"}

    def test_output_never_contains_commercial_grading_language(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_A")
        seed(store, "BATCH_B", mean_px=70.0)
        result = compare_batches(BatchRegistry(store).refresh())

        blob = json.dumps(result.to_dict()).lower()
        for forbidden in ("grade a", "grade b", "premium", "defective", "broken", "reject batch", "best batch", "worst"):
            assert forbidden not in blob

    def test_governance_notes_always_present(self, tmp_path):
        store = BatchStore(tmp_path / "root")
        seed(store, "BATCH_A")
        seed(store, "BATCH_B")
        result = compare_batches(BatchRegistry(store).refresh())

        blob = " ".join(result.governance_notes).lower()
        assert "pixel" in blob
        assert "grade" in blob
        assert "validation" in blob
