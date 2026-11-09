"""Phase 6.7.8 — millimetre reporting tests.

Governance rule under test: millimetres exist ONLY when the operator confirmed a
reference diameter and the pipeline recorded a valid px/mm factor. Without that,
every conversion returns None and the batch stays in pixels.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from src.pipeline.findings import MM_TABLE, build_findings
from src.pipeline.units import (
    calibration_factor,
    convert_grain_row,
    convert_grain_rows,
    convert_length_statistics,
    format_mm_table,
    mm_value,
)
from src.ui.service import AnalysisService

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_BATCH = REPO_ROOT / "artifacts" / "phase6" / "phase6_7_2" / "smoke_run"

FACTOR = 8.24  # 206 px detected diameter / 25.0 mm confirmed diameter


def make_manifest(calibrated: bool = True, factor: float = FACTOR) -> dict:
    return {
        "batch_id": "BATCH_MM_TEST",
        "overall_status": "COMPLETED",
        "input_metadata": {
            "filename": "rice.jpg",
            "sha256": "a" * 64,
            "reference_diameter_mm": 25.0 if calibrated else None,
        },
        "candidate_counts": {
            "total_candidates": 56,
            "accepted_grains": 46,
            "rejected_candidates": 10,
            "measured_grains": 45,
            "review_required_grains": 1,
            "outlier_grains": 1,
        },
        "governance_statuses": {
            "calibration_status": "VALID" if calibrated else "UNCERTAIN",
            "physical_units_available": calibrated,
            "empirical_validation_status": "VALIDATION_PENDING",
            "categorization_status": "CATEGORIZATION_PENDING",
            "assigned_category_id": "UNASSIGNED_PENDING_APPROVAL",
            "measurement_unit": "px",
            "pixels_per_mm": factor if calibrated else None,
            "detected_diameter_px": 206.0,
            "user_confirmed_diameter_mm": 25.0 if calibrated else None,
        },
        "population_statistics": {
            "population_a": {
                "n_total_accepted": 46,
                "n_measured": 45,
                "n_review_required": 1,
                "n_included_in_stats": 46,
                "includes_review_grains": True,
                "candidate_ids_included": [],
                "measurement_unit": "px",
                "calibration_status": "VALID" if calibrated else "UNCERTAIN",
                "physical_units_available": calibrated,
                "statistics": {
                    "mean_px": 65.2979,
                    "median_px": 64.8951,
                    "std_px": 6.904,
                    "cv_percent": 10.5731,
                    "min_px": 54.4472,
                    "max_px": 83.812,
                },
                "warnings": [],
            },
            "population_b": {
                "n_included_in_stats": 45,
                "includes_review_grains": False,
                "measurement_unit": "px",
                "statistics": {
                    "mean_px": 65.5391,
                    "median_px": 65.024,
                    "std_px": 6.7833,
                    "cv_percent": 10.3501,
                    "min_px": 54.638,
                    "max_px": 83.812,
                },
                "warnings": [],
            },
        },
        "warnings": [],
        "errors": [],
    }


GRAIN_CSV_HEADER = (
    "candidate_id,measurement_status,major_axis_px,minor_axis_px,aspect_ratio,"
    "area_px,perimeter_px,measurement_review_required,is_statistical_outlier\n"
)


class TestCalibrationFactor:
    def test_requires_physical_units_flag(self):
        manifest = make_manifest(calibrated=False)
        manifest["governance_statuses"]["pixels_per_mm"] = FACTOR  # stray value
        assert calibration_factor(manifest) is None

    def test_returns_recorded_factor(self):
        assert calibration_factor(make_manifest(calibrated=True)) == pytest.approx(FACTOR)

    def test_rejects_non_positive_and_missing_values(self):
        for bad in (0, -1.0, None, "n/a"):
            manifest = make_manifest(calibrated=True)
            manifest["governance_statuses"]["pixels_per_mm"] = bad
            assert calibration_factor(manifest) is None

    def test_missing_governance_block_is_safe(self):
        assert calibration_factor({}) is None


class TestConversions:
    def test_length_conversion(self):
        assert mm_value(65.2972, FACTOR) == pytest.approx(7.9244, abs=1e-4)

    def test_area_uses_squared_factor(self):
        # 900 px² / 8.24² px²/mm² = 13.2552 mm²
        assert mm_value(900.0, FACTOR, squared=True) == pytest.approx(13.2552, abs=1e-3)

    def test_without_factor_everything_is_none(self):
        assert mm_value(65.2972, None) is None
        assert convert_length_statistics({"mean_px": 65.2972}, None) is None
        assert convert_grain_row({"major_axis_px": 65.0}, None)["length_mm"] is None
        assert convert_grain_rows([{"major_axis_px": 65.0}], None) == []

    def test_unparseable_values_return_none(self):
        assert mm_value("bad", FACTOR) is None
        assert mm_value("", FACTOR) is None

    def test_statistics_conversion_keeps_cv_and_scales_others(self):
        mm = convert_length_statistics(make_manifest()["population_statistics"]["population_a"]["statistics"], FACTOR)
        assert mm["unit"] == "mm"
        assert mm["mean_mm"] == pytest.approx(65.2979 / FACTOR, abs=1e-6)
        assert mm["std_mm"] == pytest.approx(6.904 / FACTOR, abs=1e-6)
        assert mm["min_mm"] == pytest.approx(54.4472 / FACTOR, abs=1e-6)
        # CV is dimensionless: calibration must not change it.
        assert mm["cv_percent"] == pytest.approx(10.5731)

    def test_grain_row_and_rounding(self):
        row = {
            "candidate_id": "GRAIN_001",
            "major_axis_px": "65.10",
            "minor_axis_px": "17.40",
            "area_px": "900.2",
            "perimeter_px": "188.45",
            "aspect_ratio": "3.7414",
            "measurement_status": "MEASURED",
        }
        converted = convert_grain_row(row, FACTOR)
        assert converted["length_mm"] == pytest.approx(7.9005, abs=1e-4)
        assert converted["width_mm"] == pytest.approx(2.1117, abs=1e-4)
        assert converted["area_mm2"] == pytest.approx(13.2582, abs=1e-3)

        formatted = format_mm_table([converted])
        assert formatted[0]["length_mm"] == round(7.9005, 4)
        assert set(formatted[0]) == {
            "candidate_id", "length_mm", "width_mm", "area_mm2",
            "perimeter_mm", "aspect_ratio", "measurement_status",
        }


@pytest.fixture
def batch_copy(tmp_path):
    if not SMOKE_BATCH.is_dir():
        pytest.skip("reference batch output unavailable")
    target = tmp_path / "batch"
    shutil.copytree(SMOKE_BATCH, target)
    return target


class TestFindingsWithMillimetres:
    def test_calibrated_batch_writes_mm_table_and_statistics(self, batch_copy):
        findings = build_findings(batch_copy, make_manifest(True), variety_enabled=False)

        assert findings["measurement_unit"] == "mm"
        assert findings["pixels_per_mm"] == pytest.approx(FACTOR)
        assert findings["per_grain_mm_table"] == MM_TABLE

        mm_table = batch_copy / MM_TABLE
        assert mm_table.is_file()
        with open(mm_table, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 46

        # Every millimetre value must equal its pixel source divided by the factor.
        with open(batch_copy / "exports" / "m6_5_individual_grain_analysis.csv", newline="", encoding="utf-8") as handle:
            source = {r["candidate_id"]: r for r in csv.DictReader(handle)}
        for row in rows:
            grain = source[row["candidate_id"]]
            assert float(row["length_mm"]) == pytest.approx(
                float(grain["major_axis_px"]) / FACTOR, abs=1e-3
            )
            assert float(row["area_mm2"]) == pytest.approx(
                float(grain["area_px"]) / (FACTOR ** 2), abs=1e-3
            )

        mm_stats = findings["length_statistics_mm"]
        assert mm_stats["mean_mm"] == pytest.approx(65.2979 / FACTOR, abs=1e-4)
        assert mm_stats["cv_percent"] == pytest.approx(10.5731)

    def test_calibrated_board_uses_millimetres(self, batch_copy):
        from src.pipeline.findings import _board_lines

        findings = build_findings(batch_copy, make_manifest(True), variety_enabled=False)
        text = "\n".join(line[0] for line in _board_lines(findings))
        assert "LENGTH (mm)" in text
        assert "LENGTH (px)" not in text
        assert "65.30" not in text  # pixel mean must not leak into the mm board

    def test_uncalibrated_batch_stays_in_pixels_without_an_mm_table(self, batch_copy):
        findings = build_findings(batch_copy, make_manifest(False), variety_enabled=False)
        assert findings["measurement_unit"] == "px"
        assert findings["length_statistics_mm"] is None
        assert findings["per_grain_mm_table"] is None
        assert not (batch_copy / MM_TABLE).exists()

    def test_frozen_pixel_export_is_not_modified(self, batch_copy):
        grain_csv = batch_copy / "exports" / "m6_5_individual_grain_analysis.csv"
        before = grain_csv.read_bytes()
        build_findings(batch_copy, make_manifest(True), variety_enabled=False)
        assert grain_csv.read_bytes() == before


class TestServiceGrainTable:
    def test_reports_millimetres_when_calibrated(self, tmp_path):
        service = AnalysisService(store_root=tmp_path / "batches", variety_enabled=False)
        directory = service.store.batch_dir("BATCH_MM")
        directory.mkdir(parents=True)
        (directory / "batch_manifest.json").write_text(
            json.dumps(make_manifest(True)), encoding="utf-8"
        )
        (directory / "exports").mkdir()
        (directory / "exports" / "m6_5_individual_grain_analysis.csv").write_text(
            GRAIN_CSV_HEADER
            + "GRAIN_001,MEASURED,65.10,17.40,3.7414,900.2,188.45,False,False\n"
            + "GRAIN_037,REVIEW_REQUIRED,54.45,15.56,3.5000,596.5,125.10,True,False\n",
            encoding="utf-8",
        )

        detail = service.batch_detail("BATCH_MM")
        assert detail["measurement_unit"] == "mm"
        assert detail["pixels_per_mm"] == pytest.approx(FACTOR)

        rows = detail["grains"]
        assert rows[0]["unit"] == "mm"
        assert rows[0]["length"] == pytest.approx(7.9, abs=1e-2)
        assert rows[0]["width"] == pytest.approx(2.112, abs=1e-3)
        assert rows[1]["length"] == pytest.approx(6.608, abs=1e-3)

    def test_reports_pixels_when_uncalibrated(self, tmp_path):
        service = AnalysisService(store_root=tmp_path / "batches", variety_enabled=False)
        directory = service.store.batch_dir("BATCH_PX")
        directory.mkdir(parents=True)
        (directory / "batch_manifest.json").write_text(
            json.dumps(make_manifest(False)), encoding="utf-8"
        )
        (directory / "exports").mkdir()
        (directory / "exports" / "m6_5_individual_grain_analysis.csv").write_text(
            GRAIN_CSV_HEADER + "GRAIN_001,MEASURED,65.10,17.40,3.74,900.2,188.45,False,False\n",
            encoding="utf-8",
        )

        detail = service.batch_detail("BATCH_PX")
        assert detail["measurement_unit"] == "px"
        assert detail["pixels_per_mm"] is None
        assert detail["grains"][0]["length"] == "65.10"
