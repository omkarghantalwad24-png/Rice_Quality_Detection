"""Phase 6.7.3 — application service and Flask route tests."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from app import create_app
from src.ui.service import AnalysisService, AnalysisServiceError

JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"0" * 512


def make_manifest(batch_id: str, mean_px: float = 65.2979) -> dict:
    return {
        "batch_id": batch_id,
        "pipeline_version": "6.7.2",
        "execution_timestamp": "2026-11-09T10:00:00+00:00",
        "completion_timestamp": "2026-11-09T10:00:12+00:00",
        "total_duration_seconds": 11.72,
        "overall_status": "COMPLETED",
        "input_metadata": {
            "filename": "rice.jpg",
            "sha256": "a" * 64,
            "height_px": 1080,
            "width_px": 1440,
            "reference_diameter_mm": None,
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
            "calibration_status": "UNCERTAIN",
            "physical_units_available": False,
            "empirical_validation_status": "VALIDATION_PENDING",
            "categorization_status": "CATEGORIZATION_PENDING",
            "assigned_category_id": "UNASSIGNED_PENDING_APPROVAL",
            "measurement_unit": "px",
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
                "calibration_status": "UNCERTAIN",
                "physical_units_available": False,
                "statistics": {
                    "mean_px": mean_px,
                    "median_px": 64.8951,
                    "std_px": 6.904,
                    "cv_percent": 10.5731,
                    "min_px": 54.4472,
                    "max_px": 83.812,
                },
                "outlier_detection": {"n_outliers": 1},
                "warnings": [],
            },
            "population_b": {
                "n_total_accepted": 46,
                "n_measured": 45,
                "n_review_required": 1,
                "n_included_in_stats": 45,
                "includes_review_grains": False,
                "candidate_ids_included": [],
                "measurement_unit": "px",
                "calibration_status": "UNCERTAIN",
                "physical_units_available": False,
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
        "generated_artifacts": {
            "report_batch_report_pdf": "reports/batch_inspection_report.pdf",
        },
        "warnings": [],
        "errors": [],
    }


class _FakeContext:
    def __init__(self, manifest: dict) -> None:
        self._manifest = manifest

    def to_manifest_dict(self) -> dict:
        return self._manifest


class _FakePipeline:
    """Stand-in for the real pipeline: writes a manifest, no image processing."""

    def run(self, image_path, output_dir, batch_id, reference_diameter_mm=None):
        manifest = make_manifest(batch_id)
        manifest["input_metadata"]["reference_diameter_mm"] = reference_diameter_mm
        output_dir = Path(output_dir)
        (output_dir / "batch_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (output_dir / "exports").mkdir(exist_ok=True)
        (output_dir / "exports" / "m6_5_batch_analysis.json").write_text(
            json.dumps({"batch_id": batch_id}), encoding="utf-8"
        )
        (output_dir / "images").mkdir(exist_ok=True)
        for name in ("m6_6_original_image.png", "m6_6_annotated_grain_analysis.png"):
            (output_dir / "images" / name).write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        (output_dir / "exports" / "m6_5_individual_grain_analysis.csv").write_text(
            "candidate_id,measurement_status,major_axis_px,minor_axis_px,aspect_ratio,"
            "area_px,measurement_review_required,is_statistical_outlier\n"
            "GRAIN_001,MEASURED,65.10,17.40,3.74,900.2,False,False\n"
            "GRAIN_002,REVIEW_REQUIRED,54.45,15.56,3.50,596.5,True,False\n",
            encoding="utf-8",
        )
        (output_dir / "reports").mkdir(exist_ok=True)
        (output_dir / "reports" / "batch_inspection_report.md").write_text(
            "# report\n", encoding="utf-8"
        )
        return _FakeContext(manifest)


def make_findings(batch_id: str, mean_px: float = 65.2979) -> dict:
    return {
        "batch_id": batch_id,
        "image_filename": "rice.jpg",
        "original_image": "images/m6_6_original_image.png",
        "annotated_image": "images/m6_6_annotated_grain_analysis.png",
        "findings_board": "images/m6_6_annotated_grain_analysis.png",
        "candidate_counts": make_manifest(batch_id) ["candidate_counts"],
        "length_statistics": {
            "unit": "px",
            "mean_px": mean_px,
            "median_px": 64.8951,
            "std_px": 6.904,
            "cv_percent": 10.5731,
            "min_px": 54.4472,
            "max_px": 83.812,
        },
        "variety": {
            "status": "EXPERIMENTAL_ESTIMATE",
            "dominant_variety": "Basmati",
            "share": 0.95,
            "grains_predicted": 40,
            "mean_confidence": 0.7173,
            "counts": {"Basmati": 38, "Kolam": 2},
            "probe_agreement_rate": 0.9,
            "caveat": "Rice type is an experimental classifier estimate, not a validated identification.",
            "domain_shift": "Domain shift: not validated for batch photographs.",
            "note": "Single-batch experimental consensus across predicted grains.",
        },
        "review_required_grains": ["GRAIN_037"],
        "outlier_grains": ["GRAIN_008"],
        "calibration_status": "UNCERTAIN",
        "validation_status": "VALIDATION_PENDING",
        "categorization_status": "CATEGORIZATION_PENDING",
        "notes": ["Length statistics are in image pixels."],
    }


def seed_batch(
    service: AnalysisService,
    batch_id: str,
    mean_px: float = 65.2979,
    with_findings: bool = True,
) -> None:
    directory = service.store.batch_dir(batch_id)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "batch_manifest.json").write_text(
        json.dumps(make_manifest(batch_id, mean_px)), encoding="utf-8"
    )
    (directory / "exports").mkdir(exist_ok=True)
    (directory / "exports" / "m6_5_batch_analysis.json").write_text(
        json.dumps({"batch_id": batch_id}), encoding="utf-8"
    )
    (directory / "exports" / "m6_5_individual_grain_analysis.csv").write_text(
        "candidate_id,measurement_status,major_axis_px,minor_axis_px,aspect_ratio,"
        "area_px,measurement_review_required,is_statistical_outlier\n"
        "GRAIN_001,MEASURED,65.10,17.40,3.74,900.2,False,False\n"
        "GRAIN_037,REVIEW_REQUIRED,54.45,15.56,3.50,596.5,True,False\n",
        encoding="utf-8",
    )
    (directory / "images").mkdir(exist_ok=True)
    for name in ("m6_6_original_image.png", "m6_6_annotated_grain_analysis.png"):
        (directory / "images" / name).write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    (directory / "reports").mkdir(exist_ok=True)
    (directory / "reports" / "batch_inspection_report.pdf").write_bytes(b"%PDF-1.4")
    if with_findings:
        (directory / "exports" / "findings_summary.json").write_text(
            json.dumps(make_findings(batch_id, mean_px)), encoding="utf-8"
        )


@pytest.fixture
def service(tmp_path):
    svc = AnalysisService(
        store_root=tmp_path / "batches",
        pipeline_factory=lambda: _FakePipeline(),
        variety_enabled=False,
    )
    seed_batch(svc, "BATCH_A", mean_px=65.2979)
    seed_batch(svc, "BATCH_B", mean_px=61.5)
    svc.registry.refresh()
    return svc


@pytest.fixture
def client(service):
    app = create_app(service)
    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


class TestAnalysisService:
    def test_analyze_registers_batch_and_returns_summary(self, service, tmp_path):
        image = tmp_path / "rice_sample.jpg"
        image.write_bytes(JPEG_BYTES)

        result = service.analyze(image, batch_id="BATCH_NEW")
        assert result["batch_id"] == "BATCH_NEW"
        assert result["summary"]["accepted_grains"] == 46
        assert (Path(result["output_dir"]) / "batch_manifest.json").is_file()
        assert service.get_summary("BATCH_NEW") is not None

        # Findings package: images + persisted summary, classifier disabled here.
        findings = result["findings"]
        assert findings["original_image"] == "images/m6_6_original_image.png"
        assert findings["annotated_image"] == "images/m6_6_annotated_grain_analysis.png"
        assert findings["variety"]["status"] in {"DISABLED", "NOT_EVALUABLE"}
        assert (Path(result["output_dir"]) / "exports" / "findings_summary.json").is_file()
        assert service.findings("BATCH_NEW")["batch_id"] == "BATCH_NEW"

    def test_grain_table_merges_variety_predictions(self, service, tmp_path):
        image = tmp_path / "rice_sample.jpg"
        image.write_bytes(JPEG_BYTES)
        result = service.analyze(image, batch_id="BATCH_GRAINS")

        variety_csv = Path(result["output_dir"]) / "exports" / "experimental_variety_predictions.csv"
        variety_csv.write_text(
            "candidate_id,variety,confidence,p_basmati,p_kolam,status,probe_variety,"
            "probe_agreement,latency_ms\n"
            "GRAIN_001,Basmati,0.9300,0.93,0.07,PREDICTED,Basmati,True,31.2\n",
            encoding="utf-8",
        )

        rows = service.grain_table("BATCH_GRAINS")
        assert len(rows) == 2
        assert rows[0]["candidate_id"] == "GRAIN_001"
        assert rows[0]["variety"] == "Basmati"
        assert rows[1]["variety"] == ""
        assert "review" in rows[1]["flags"]

    def test_duplicate_batch_id_gets_a_suffix(self, service, tmp_path):
        image = tmp_path / "rice_sample.jpg"
        image.write_bytes(JPEG_BYTES)

        first = service.analyze(image, batch_id="BATCH_DUP")
        second = service.analyze(image, batch_id="BATCH_DUP")
        assert first["batch_id"] == "BATCH_DUP"
        assert second["batch_id"] == "BATCH_DUP_2"

    def test_reference_diameter_is_passed_through(self, service, tmp_path):
        image = tmp_path / "rice_sample.jpg"
        image.write_bytes(JPEG_BYTES)
        result = service.analyze(image, reference_diameter_mm=24.0, batch_id="BATCH_MM")
        assert result["manifest"]["input_metadata"]["reference_diameter_mm"] == 24.0

    def test_missing_image_is_rejected(self, service, tmp_path):
        with pytest.raises(AnalysisServiceError):
            service.analyze(tmp_path / "absent.jpg")

    def test_unsupported_extension_is_rejected(self, service, tmp_path):
        bad = tmp_path / "notes.txt"
        bad.write_text("text", encoding="utf-8")
        with pytest.raises(AnalysisServiceError):
            service.analyze(bad)

    def test_non_positive_diameter_is_rejected(self, service, tmp_path):
        image = tmp_path / "rice_sample.jpg"
        image.write_bytes(JPEG_BYTES)
        with pytest.raises(AnalysisServiceError):
            service.analyze(image, reference_diameter_mm=-1.0)

    def test_upload_with_wrong_magic_is_rejected(self, service):
        class _Upload:
            filename = "fake.jpg"

            def read(self):
                return b"not an image at all"

        with pytest.raises(AnalysisServiceError):
            service.analyze_upload(_Upload())

    def test_upload_with_unsupported_suffix_is_rejected(self, service):
        class _Upload:
            filename = "fake.gif"

            def read(self):  # pragma: no cover - rejected before reading
                return b"GIF89a"

        with pytest.raises(AnalysisServiceError):
            service.analyze_upload(_Upload())

    def test_variety_classifier_is_disabled(self, service):
        assert service.variety_available() is False


class TestRoutes:
    def test_index_lists_stored_batches(self, client):
        response = client.get("/")
        assert response.status_code == 200
        body = response.get_data(as_text=True)
        assert "BATCH_A" in body and "BATCH_B" in body
        assert "Scientific governance" not in body

    def test_batch_detail_shows_statistics_and_deliverables(self, client):
        response = client.get("/batch/BATCH_A")
        assert response.status_code == 200
        body = response.get_data(as_text=True)
        assert "65.30" in body
        assert "UNCERTAIN" in body
        assert "m6_6_annotated_grain_analysis.png" in body
        assert "batch_inspection_report.pdf" in body

    def test_batch_detail_leads_with_uploaded_and_final_images(self, client):
        body = client.get("/batch/BATCH_A").get_data(as_text=True)
        assert "Uploaded photograph" in body
        assert "Final output" in body
        assert "Rice type (experimental)" in body
        assert "Basmati" in body
        assert "EXPERIMENTAL" in body
        assert "Per-grain findings" in body
        assert "GRAIN_037" in body
        assert "experimental classifier estimate" not in body

    def test_grain_table_shows_measurements_and_flags(self, client):
        body = client.get("/batch/BATCH_A").get_data(as_text=True)
        assert "65.10" in body
        assert "54.45" in body
        assert "review" in body.lower()

    def test_batch_without_findings_renders_an_explanation(self, client, service):
        seed_batch(service, "BATCH_OLD", with_findings=False)
        service.registry.refresh()
        body = client.get("/batch/BATCH_OLD").get_data(as_text=True)
        assert "predates the findings package" in body

    def test_unknown_batch_returns_404(self, client):
        assert client.get("/batch/BATCH_MISSING").status_code == 404

    def test_artifact_is_served(self, client):
        response = client.get("/artifact/BATCH_A/images/m6_6_annotated_grain_analysis.png")
        assert response.status_code == 200

    def test_unknown_artifact_returns_404(self, client):
        assert client.get("/artifact/BATCH_A/images/nope.png").status_code == 404

    def test_compare_page_reports_comparable_batches(self, client):
        response = client.get("/compare?ids=BATCH_A&ids=BATCH_B")
        assert response.status_code == 200
        body = response.get_data(as_text=True)
        assert "COMPARABLE" in body
        assert "Δ mean" in body

    def test_compare_page_explains_single_selection(self, client):
        response = client.get("/compare?ids=BATCH_A")
        body = response.get_data(as_text=True)
        assert "Not comparable" in body

    def test_analyze_without_file_redirects_with_message(self, client):
        response = client.post("/analyze", data={}, follow_redirects=True)
        assert response.status_code == 200
        assert "Select a rice batch photograph" in response.get_data(as_text=True)

    def test_analyze_upload_creates_batch(self, client, service):
        response = client.post(
            "/analyze",
            data={"image": (io.BytesIO(JPEG_BYTES), "rice_sample.jpg"), "batch_id": "BATCH_UPLOAD"},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert response.status_code == 200
        assert "BATCH_UPLOAD" in response.get_data(as_text=True)
        assert service.get_summary("BATCH_UPLOAD") is not None

    def test_analyze_rejects_non_numeric_diameter(self, client):
        response = client.post(
            "/analyze",
            data={
                "image": (io.BytesIO(JPEG_BYTES), "rice_sample.jpg"),
                "reference_diameter_mm": "twenty",
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert "must be a number" in response.get_data(as_text=True)

    def test_health_endpoint(self, client):
        payload = client.get("/health").get_json()
        assert payload["status"] == "ok"
        assert payload["batches"] == 2

    def test_api_lists_batches(self, client):
        payload = client.get("/api/batches").get_json()
        assert {entry["batch_id"] for entry in payload} == {"BATCH_A", "BATCH_B"}

    def test_api_batch_detail_and_missing_batch(self, client):
        assert client.get("/api/batch/BATCH_A").status_code == 200
        assert client.get("/api/batch/BATCH_MISSING").status_code == 404

    def test_api_compare_requires_two_ids(self, client):
        response = client.get("/api/compare?ids=BATCH_A")
        assert response.status_code == 400

    def test_api_compare_returns_result(self, client):
        payload = client.get("/api/compare?ids=BATCH_A&ids=BATCH_B").get_json()
        assert payload["comparison_status"] == "COMPARABLE"
        assert len(payload["deltas"]) == 1
