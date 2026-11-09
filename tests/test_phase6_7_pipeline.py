"""Phase 6.7.2 — unified pipeline integration tests.

These tests assert that the freshly unified pipeline reproduces the frozen
Phase 6.1–6.6 reference results for the canonical batch photograph, that frozen
upstream artifacts are untouched, and that input/calibration contracts hold.

Golden values are taken from the frozen Phase 6 records. The comparison
tolerance (relative 1e-4) matches the tolerance used by the existing Phase 6.3
suites, because the unified pipeline recomputes derived statistics from the same
measurement table rather than copying stored values.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import pytest

import run_batch_analysis
from src.batch_manager.compare import compare_batches
from src.batch_manager.registry import BatchRegistry
from src.batch_manager.store import BatchStore

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_IMAGE = REPO_ROOT / "Dataset" / "WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg"

REL_TOL = 1e-4

FROZEN_COUNTS = {
    "total_candidates": 56,
    "accepted_grains": 46,
    "rejected_candidates": 10,
    "measured_grains": 45,
    "review_required_grains": 1,
    "outlier_grains": 1,
}

FROZEN_POP_A = {
    "n": 46,
    "mean_px": 65.2972,
    "median_px": 64.895,
    "std_px": 6.9036,
    "cv_percent": 10.5726,
    "min_px": 54.4472,
    "max_px": 83.812,
}

FROZEN_POP_B = {
    "n": 45,
    "mean_px": 65.5382,
    "median_px": 65.02,
    "std_px": 6.7830,
    "cv_percent": 10.3498,
    "min_px": 54.638,
    "max_px": 83.812,
}


@pytest.fixture(scope="module")
def golden_run(tmp_path_factory):
    """Execute the full pipeline once on the canonical reference photograph."""
    if not REFERENCE_IMAGE.is_file():
        pytest.skip(f"reference photograph unavailable: {REFERENCE_IMAGE}")

    from src.pipeline.batch_pipeline import BatchAnalysisPipeline

    output_dir = tmp_path_factory.mktemp("phase6_7_2") / "golden_batch"
    pipeline = BatchAnalysisPipeline()
    context = pipeline.run(
        image_path=REFERENCE_IMAGE,
        output_dir=output_dir,
        batch_id="TEST_GOLDEN_REFERENCE",
        reference_diameter_mm=None,
    )
    return context, output_dir


def _read_grain_rows(output_dir: Path) -> dict:
    """Return individual-grain export rows keyed by candidate_id."""
    csv_path = output_dir / "exports" / "m6_5_individual_grain_analysis.csv"
    assert csv_path.is_file(), f"missing grain export: {csv_path}"
    with open(csv_path, newline="", encoding="utf-8") as handle:
        return {row["candidate_id"]: row for row in csv.DictReader(handle)}


class TestFrozenReferenceReproduction:
    """The unified pipeline must reproduce the frozen Phase 6 reference record."""

    def test_candidate_inventory_matches_frozen_record(self, golden_run):
        context, _ = golden_run
        counts = context.to_manifest_dict()["candidate_counts"]
        assert counts == FROZEN_COUNTS

    def test_all_rejections_are_too_small(self, golden_run):
        context, output_dir = golden_run
        assert {c.rejection_reason for c in context.rejected_candidates} == {"REJECT_TOO_SMALL"}
        areas = sorted(c.area_px for c in context.rejected_candidates)
        assert areas[0] >= 14 and areas[-1] <= 208, areas

    def test_population_a_statistics_match_frozen_record(self, golden_run):
        context, _ = golden_run
        manifest = context.to_manifest_dict()
        pop_a = manifest["population_statistics"]["population_a"]
        stats = pop_a["statistics"]

        assert pop_a["n_total_accepted"] == FROZEN_POP_A["n"]
        assert pop_a["n_included_in_stats"] == FROZEN_POP_A["n"]
        assert pop_a["includes_review_grains"] is True

        for key in ("mean_px", "median_px", "std_px", "cv_percent", "min_px", "max_px"):
            assert math.isclose(
                float(stats[key]), FROZEN_POP_A[key], rel_tol=REL_TOL
            ), f"{key}: {stats[key]} != {FROZEN_POP_A[key]}"

    def test_population_b_statistics_match_frozen_record(self, golden_run):
        context, _ = golden_run
        manifest = context.to_manifest_dict()
        pop_b = manifest["population_statistics"]["population_b"]
        stats = pop_b["statistics"]

        assert pop_b["n_included_in_stats"] == FROZEN_POP_B["n"]
        assert pop_b["includes_review_grains"] is False

        for key in ("mean_px", "median_px", "std_px", "cv_percent", "min_px", "max_px"):
            assert math.isclose(
                float(stats[key]), FROZEN_POP_B[key], rel_tol=REL_TOL
            ), f"{key}: {stats[key]} != {FROZEN_POP_B[key]}"

    def test_calibration_remains_uncertain_without_user_reference(self, golden_run):
        context, _ = golden_run
        manifest = context.to_manifest_dict()
        governance = manifest["governance_statuses"]

        assert governance["calibration_status"] == "UNCERTAIN"
        assert governance["physical_units_available"] is False
        assert governance["measurement_unit"] == "px"
        assert governance["empirical_validation_status"] == "VALIDATION_PENDING"
        assert governance["categorization_status"] == "CATEGORIZATION_PENDING"

    def test_governance_statuses_are_never_upgraded(self, golden_run):
        context, _ = golden_run
        governance = context.to_manifest_dict()["governance_statuses"]
        forbidden = {"CALIBRATED", "VALIDATED", "APPROVED", "CERTIFIED", "GRADED"}
        for value in governance.values():
            assert str(value).upper() not in forbidden

    def test_coin_reference_geometry_matches_frozen_record(self, golden_run):
        context, _ = golden_run
        calibration = context.calibration_result
        assert calibration is not None
        assert calibration.status == "UNCERTAIN"
        assert calibration.pixels_per_mm is None
        assert math.isclose(float(calibration.detected_diameter_px), 206.0, abs_tol=0.5)

    def test_outlier_grain_matches_frozen_record(self, golden_run):
        _, output_dir = golden_run
        rows = _read_grain_rows(output_dir)
        grain = rows["GRAIN_008"]
        assert grain["is_statistical_outlier"] == "True"
        assert math.isclose(float(grain["major_axis_px"]), 83.81, abs_tol=0.01)

    def test_review_required_grain_matches_frozen_record(self, golden_run):
        _, output_dir = golden_run
        rows = _read_grain_rows(output_dir)
        grain = rows["GRAIN_037"]
        assert grain["measurement_status"] == "REVIEW_REQUIRED"
        assert grain["measurement_review_required"] == "True"
        assert math.isclose(float(grain["major_axis_px"]), 54.45, abs_tol=0.01)
        assert math.isclose(float(grain["minor_axis_px"]), 15.56, abs_tol=0.01)
        assert math.isclose(float(grain["area_px"]), 596.5, abs_tol=0.1)
        assert math.isclose(float(grain["aspect_ratio"]), 3.5, abs_tol=0.01)

    def test_all_expected_deliverables_are_written(self, golden_run):
        _, output_dir = golden_run
        expected = [
            "batch_manifest.json",
            "exports/m6_5_batch_analysis.json",
            "exports/m6_5_batch_analysis_report.md",
            "exports/m6_5_batch_summary.csv",
            "exports/m6_5_individual_grain_analysis.csv",
            "exports/m6_5_grain_review_flags.csv",
            "exports/m6_5_category_assignment.csv",
            "images/m6_6_annotated_grain_analysis.png",
            "images/m6_6_segmentation_overlay.png",
            "images/m6_6_rejected_candidate_overlay.png",
            "images/m6_6_review_overlay.png",
            "reports/batch_inspection_report.md",
            "reports/batch_inspection_report.pdf",
            "reports/interactive_inspector.html",
        ]
        missing = [rel for rel in expected if not (output_dir / rel).is_file()]
        assert not missing, f"missing deliverables: {missing}"

        charts = list((output_dir / "charts").glob("*.png"))
        assert len(charts) >= 7, f"expected >= 7 statistical charts, found {len(charts)}"

    def test_manifest_is_machine_readable_and_self_consistent(self, golden_run):
        _, output_dir = golden_run
        manifest = json.loads((output_dir / "batch_manifest.json").read_text(encoding="utf-8"))

        assert manifest["batch_id"] == "TEST_GOLDEN_REFERENCE"
        assert manifest["overall_status"] == "COMPLETED"
        assert manifest["input_metadata"]["filename"] == REFERENCE_IMAGE.name
        assert len(manifest["input_metadata"]["sha256"]) == 64
        assert manifest["errors"] == []
        assert set(manifest["generated_artifacts"])  # non-empty
        for rel_path in manifest["generated_artifacts"].values():
            assert (output_dir / rel_path).is_file(), rel_path


class TestFrozenInputIntegrity:
    """Phase 6.7 must never mutate frozen upstream artifacts."""

    def test_all_frozen_inputs_still_match_recorded_hashes(self):
        from scripts.verify_frozen_inputs import verify

        all_ok, rows = verify()
        assert len(rows) == 20, f"expected 20 recorded inputs, found {len(rows)}"
        assert all_ok, [row for row in rows if row[1] != "MATCH"]


class TestCliContracts:
    """CLI-level validation must reject bad input before touching the pipeline."""

    def _namespace(self, **overrides) -> argparse.Namespace:
        base = dict(
            image=str(REFERENCE_IMAGE),
            output_dir="artifacts/phase6/phase6_7_2/_unused_cli_probe",
            batch_id="TEST_CLI",
            reference_diameter_mm=None,
            config=None,
            overwrite=False,
        )
        base.update(overrides)
        return argparse.Namespace(**base)

    def test_missing_image_is_rejected(self, tmp_path):
        from src.pipeline.exceptions import InputValidationError

        with pytest.raises(InputValidationError):
            run_batch_analysis.validate_inputs(
                self._namespace(image=str(tmp_path / "absent.jpg"))
            )

    def test_unsupported_extension_is_rejected(self, tmp_path):
        from src.pipeline.exceptions import InputValidationError

        bad = tmp_path / "notes.txt"
        bad.write_text("not an image", encoding="utf-8")
        with pytest.raises(InputValidationError):
            run_batch_analysis.validate_inputs(self._namespace(image=str(bad)))

    def test_non_positive_reference_diameter_is_rejected(self):
        from src.pipeline.exceptions import InputValidationError

        with pytest.raises(InputValidationError):
            run_batch_analysis.validate_inputs(
                self._namespace(reference_diameter_mm=0.0)
            )

    def test_invalid_batch_identifier_is_rejected(self):
        from src.pipeline.exceptions import InputValidationError

        with pytest.raises(InputValidationError):
            run_batch_analysis.validate_inputs(self._namespace(batch_id="bad id!"))

    def test_batch_id_is_derived_from_image_stem_when_omitted(self):
        _, _, batch_id = run_batch_analysis.validate_inputs(
            self._namespace(batch_id=None)
        )
        assert batch_id.startswith("BATCH_")
        assert " " not in batch_id


class TestBatchStorageIntegration:
    """The file-based batch store must round-trip a real pipeline run."""

    def test_store_and_registry_round_trip(self, golden_run, tmp_path):
        _, source_dir = golden_run
        store = BatchStore(tmp_path / "batch_root")
        destination = store.batch_dir("TEST_GOLDEN_REFERENCE")

        destination.mkdir(parents=True, exist_ok=True)
        (destination / "batch_manifest.json").write_bytes(
            (source_dir / "batch_manifest.json").read_bytes()
        )

        assert store.exists("TEST_GOLDEN_REFERENCE")
        manifest = store.load_manifest("TEST_GOLDEN_REFERENCE")
        assert manifest["batch_id"] == "TEST_GOLDEN_REFERENCE"

        registry = BatchRegistry(store)
        summaries = registry.refresh()
        assert [s.batch_id for s in summaries] == ["TEST_GOLDEN_REFERENCE"]
        summary = summaries[0]
        assert summary.accepted_grains == 46
        assert summary.rejected_candidates == 10
        assert summary.calibration_status == "UNCERTAIN"
        assert math.isclose(summary.mean_px, 65.2972, rel_tol=REL_TOL)
        assert registry.index_path.is_file()

    def test_artifact_path_traversal_is_blocked(self, tmp_path):
        from src.batch_manager.store import BatchStoreError

        store = BatchStore(tmp_path / "batch_root")
        store.batch_dir("TEST_GOLDEN_REFERENCE").mkdir(parents=True)
        with pytest.raises(BatchStoreError):
            store.artifact_path("TEST_GOLDEN_REFERENCE", "../../secrets.txt")

    def test_comparison_of_identical_batches_reports_zero_delta(self, golden_run, tmp_path):
        _, source_dir = golden_run
        store = BatchStore(tmp_path / "batch_root")
        for batch_id in ("TEST_A", "TEST_B"):
            target = store.batch_dir(batch_id)
            target.mkdir(parents=True, exist_ok=True)
            payload = json.loads(
                (source_dir / "batch_manifest.json").read_text(encoding="utf-8")
            )
            payload["batch_id"] = batch_id
            (target / "batch_manifest.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )

        summaries = BatchRegistry(store).refresh()
        result = compare_batches(summaries)

        assert result.comparison_status == "COMPARABLE"
        assert len(result.rows) == 2
        for delta in result.deltas:
            assert math.isclose(delta["mean_px_delta"], 0.0, abs_tol=1e-9)
            assert math.isclose(delta["cv_percent_delta"], 0.0, abs_tol=1e-9)
        assert any("pixel" in note.lower() for note in result.governance_notes)
        assert any("grad" in note.lower() for note in result.governance_notes)
