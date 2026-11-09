"""Phase 6.7.7 — findings package tests (uploaded/annotated images + variety)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.pipeline.findings import (
    FINDINGS_BOARD,
    FINDINGS_JSON,
    VARIETY_TABLE,
    build_findings,
    summarize_variety,
)
from src.variety_classifier.adapter import DEFAULT_CHECKPOINT, DEFAULT_PROBE

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_BATCH = REPO_ROOT / "artifacts" / "phase6" / "phase6_7_2" / "smoke_run"

MODELS_READY = DEFAULT_CHECKPOINT.is_file() and DEFAULT_PROBE.is_file()


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401

        return True
    except Exception:  # pragma: no cover
        return False


def _rows(*varieties_and_status):
    return [
        {
            "candidate_id": f"GRAIN_{index + 1:03d}",
            "variety": variety,
            "confidence": str(confidence),
            "status": status,
            "probe_variety": probe,
            "probe_agreement": agreement,
        }
        for index, (variety, confidence, status, probe, agreement) in enumerate(varieties_and_status)
    ]


class TestVarietySummary:
    def test_empty_rows_are_not_an_estimate(self):
        summary = summarize_variety([])
        assert summary["status"] == "DISABLED"
        assert summary["dominant_variety"] is None
        assert summary["grains_predicted"] == 0
        assert "not a validated" in summary["caveat"].lower()

    def test_status_can_be_overridden_for_unavailable_models(self):
        assert summarize_variety([], status_if_empty="NOT_EVALUABLE")["status"] == "NOT_EVALUABLE"

    def test_majority_vote_and_confidence(self):
        summary = summarize_variety(
            _rows(
                ("Basmati", 0.9, "PREDICTED", "Basmati", "True"),
                ("Basmati", 0.8, "PREDICTED", "Basmati", "True"),
                ("Kolam", 0.7, "PREDICTED", "Basmati", "False"),
                ("Basmati", 0.9, "INSUFFICIENT_CROP", "", ""),
            )
        )
        assert summary["status"] == "EXPERIMENTAL_ESTIMATE"
        assert summary["dominant_variety"] == "Basmati"
        assert summary["grains_predicted"] == 3
        assert summary["share"] == pytest.approx(2 / 3, abs=1e-4)
        assert summary["counts"] == {"Basmati": 2, "Kolam": 1}
        assert summary["mean_confidence"] == pytest.approx(0.8, abs=1e-4)
        assert summary["probe_agreement_rate"] == pytest.approx(2 / 3, abs=1e-4)
        assert summary["domain_shift"]

    def test_non_predicted_rows_are_ignored(self):
        summary = summarize_variety(
            _rows(("Basmati", 0.9, "NOT_EVALUABLE", "", ""))
        )
        assert summary["dominant_variety"] is None


@pytest.fixture(scope="module")
def batch_copy(tmp_path_factory):
    if not SMOKE_BATCH.is_dir():
        pytest.skip("reference batch output unavailable")
    target = tmp_path_factory.mktemp("findings") / "batch"
    shutil.copytree(SMOKE_BATCH, target)
    return target


class TestFindingsPackage:
    def test_disabled_classifier_still_builds_images_and_findings(self, batch_copy, tmp_path):
        manifest = json.loads((batch_copy / "batch_manifest.json").read_text(encoding="utf-8"))
        target = tmp_path / "batch"
        shutil.copytree(batch_copy, target)

        findings = build_findings(target, manifest, variety_enabled=False)

        assert (target / FINDINGS_JSON).is_file()
        board = target / FINDINGS_BOARD
        assert board.is_file()
        assert board.stat().st_size > 10_000
        assert board.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        assert findings["original_image"] == "images/m6_6_original_image.png"
        assert findings["annotated_image"] == "images/m6_6_annotated_grain_analysis.png"
        assert findings["findings_board"] == FINDINGS_BOARD
        assert findings["candidate_counts"]["accepted_grains"] == 46
        assert findings["variety"]["status"] == "DISABLED"
        assert findings["calibration_status"] == "UNCERTAIN"
        assert findings["length_statistics"]["unit"] == "px"
        assert "GRAIN_037" in findings["review_required_grains"]
        assert "GRAIN_008" in findings["outlier_grains"]
        assert not (target / VARIETY_TABLE).exists()

        persisted = json.loads((target / FINDINGS_JSON).read_text(encoding="utf-8"))
        assert persisted["batch_id"] == findings["batch_id"]

    def test_findings_json_records_governance_caveats(self, batch_copy, tmp_path):
        manifest = json.loads((batch_copy / "batch_manifest.json").read_text(encoding="utf-8"))
        target = tmp_path / "batch"
        shutil.copytree(batch_copy, target)
        findings = build_findings(target, manifest, variety_enabled=False)

        assert any("pixel" in note.lower() for note in findings["notes"])
        assert "validated" in findings["variety"]["caveat"].lower()
        assert findings["variety"]["domain_shift"]


@pytest.mark.skipif(
    not (MODELS_READY and _torch_available()),
    reason="frozen variety models or torch unavailable",
)
class TestFindingsWithClassifier:
    def test_enabled_classifier_produces_an_experimental_estimate(
        self, batch_copy, tmp_path
    ):
        manifest = json.loads((batch_copy / "batch_manifest.json").read_text(encoding="utf-8"))
        target = tmp_path / "batch"
        shutil.copytree(batch_copy, target)

        grain_csv = target / "exports" / "m6_5_individual_grain_analysis.csv"
        grain_before = grain_csv.read_bytes()

        findings = build_findings(target, manifest, variety_enabled=True, max_grains=6)

        variety = findings["variety"]
        assert variety["status"] == "EXPERIMENTAL_ESTIMATE"
        assert variety["dominant_variety"] in {"Basmati", "Kolam"}
        assert variety["grains_predicted"] == 6
        assert 0.0 < variety["share"] <= 1.0
        assert variety["mean_confidence"] is not None
        assert (target / VARIETY_TABLE).is_file()

        # The governed measurement table must be byte-identical.
        assert grain_csv.read_bytes() == grain_before

    def test_board_includes_the_rice_type_line(self, batch_copy, tmp_path):
        from src.pipeline.findings import _board_lines

        manifest = json.loads((batch_copy / "batch_manifest.json").read_text(encoding="utf-8"))
        target = tmp_path / "batch"
        shutil.copytree(batch_copy, target)
        findings = build_findings(target, manifest, variety_enabled=True, max_grains=3)

        text = "\n".join(line[0] for line in _board_lines(findings))
        assert "RICE TYPE (experimental)" in text
        assert findings["variety"]["dominant_variety"] in text
        assert "GRAINS:" in text and "LENGTH" in text and "CALIBRATION" in text
        assert "not a validated" in text.lower()
