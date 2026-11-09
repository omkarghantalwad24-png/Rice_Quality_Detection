"""Phase 6.7.6 — optional experimental variety classifier tests.

The classifier must be inert by default and must never touch measurement
outputs. Model-dependent tests are skipped when torch or the frozen Phase 5
artifacts are unavailable.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.variety_classifier.adapter import (
    DEFAULT_CHECKPOINT,
    DEFAULT_PROBE,
    DISABLED,
    INSUFFICIENT_CROP,
    NOT_EVALUABLE,
    PREDICTED,
    VarietyClassifierAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_IMAGE = REPO_ROOT / "Dataset" / "WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg"


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401

        return True
    except Exception:  # pragma: no cover - environment dependent
        return False


MODEL_READY = (
    _torch_available() and DEFAULT_CHECKPOINT.is_file() and DEFAULT_PROBE.is_file()
)
requires_models = pytest.mark.skipif(
    not MODEL_READY, reason="frozen Phase 5 variety models or torch unavailable"
)


class TestGovernance:
    def test_disabled_by_default(self):
        adapter = VarietyClassifierAdapter()
        assert adapter.enabled is False
        assert adapter.available() is False

    def test_governance_record_is_explicit(self):
        governance = VarietyClassifierAdapter().governance()
        assert governance["status"] == "EXPERIMENTAL"
        assert governance["affects_statistics"] is False
        assert governance["affects_categorization"] is False
        assert governance["affects_calibration"] is False
        assert governance["validated_for_batch_photographs"] is False
        assert governance["class_order"] == {"0": "Basmati", "1": "Kolam"}
        assert any("domain shift" in note.lower() for note in governance["notes"])

    def test_disabled_predict_returns_disabled_status(self):
        prediction = VarietyClassifierAdapter().predict(np.zeros((64, 64, 3), dtype=np.uint8))
        assert prediction.status == DISABLED
        assert prediction.variety is None
        assert prediction.probabilities == {}

    def test_enabled_without_models_is_not_evaluable(self, tmp_path):
        adapter = VarietyClassifierAdapter(
            enabled=True,
            checkpoint=tmp_path / "missing.pt",
            probe_path=tmp_path / "missing.joblib",
        )
        assert adapter.available() is False
        prediction = adapter.predict(np.zeros((64, 64, 3), dtype=np.uint8))
        assert prediction.status == NOT_EVALUABLE

    def test_tiny_crop_is_rejected_before_inference(self):
        adapter = VarietyClassifierAdapter(enabled=True)
        prediction = adapter.predict(np.zeros((10, 10, 3), dtype=np.uint8))
        assert prediction.status == INSUFFICIENT_CROP

    def test_empty_crop_is_rejected(self):
        adapter = VarietyClassifierAdapter(enabled=True)
        assert adapter.predict(np.zeros((0, 0, 3), dtype=np.uint8)).status == INSUFFICIENT_CROP


@requires_models
class TestInference:
    def test_predicts_from_a_real_batch_grain_crop(self):
        import cv2

        image = cv2.imread(str(REFERENCE_IMAGE), cv2.IMREAD_COLOR)
        assert image is not None

        adapter = VarietyClassifierAdapter(enabled=True)
        assert adapter.available() is True

        crop = image[158:228, 447:499]  # GRAIN_008 bbox from the frozen reference run
        prediction = adapter.predict(crop)

        assert prediction.status == PREDICTED
        assert prediction.variety in {"Basmati", "Kolam"}
        assert 0.0 <= prediction.confidence <= 1.0
        assert sum(prediction.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
        assert prediction.latency_ms > 0.0
        assert any("domain shift" in note.lower() for note in prediction.notes)

    def test_repeated_inference_is_deterministic(self):
        import cv2

        image = cv2.imread(str(REFERENCE_IMAGE), cv2.IMREAD_COLOR)
        crop = image[158:228, 447:499]
        adapter = VarietyClassifierAdapter(enabled=True)

        first = adapter.predict(crop)
        second = adapter.predict(crop)
        assert first.variety == second.variety
        assert first.confidence == pytest.approx(second.confidence, abs=1e-6)


class TestBatchAttachment:
    def _write_grain_csv(self, path: Path, rows: int = 3) -> None:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["candidate_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "major_axis_px"],
            )
            writer.writeheader()
            for index in range(rows):
                writer.writerow(
                    {
                        "candidate_id": f"GRAIN_{index + 1:03d}",
                        "bbox_x": 440 + index * 10,
                        "bbox_y": 150 + index * 10,
                        "bbox_w": 52,
                        "bbox_h": 70,
                        "major_axis_px": 83.81,
                    }
                )

    def test_disabled_adapter_writes_nothing(self, tmp_path):
        from src.pipeline.variety_adapter import attach_variety_predictions

        grain_csv = tmp_path / "grains.csv"
        self._write_grain_csv(grain_csv)
        output = tmp_path / "variety_predictions.csv"

        summary = attach_variety_predictions(
            REFERENCE_IMAGE,
            grain_csv,
            VarietyClassifierAdapter(enabled=False),
            output,
        )
        assert summary["status"] == DISABLED
        assert summary["predictions_written"] == 0
        assert summary["affects_statistics"] is False
        assert not output.exists()

    @requires_models
    def test_predictions_are_written_separately_and_source_table_is_untouched(self, tmp_path):
        from src.pipeline.variety_adapter import attach_variety_predictions

        grain_csv = tmp_path / "grains.csv"
        self._write_grain_csv(grain_csv, rows=2)
        before = grain_csv.read_bytes()

        output = tmp_path / "variety_predictions.csv"
        summary = attach_variety_predictions(
            REFERENCE_IMAGE,
            grain_csv,
            VarietyClassifierAdapter(enabled=True),
            output,
            max_grains=2,
        )

        assert summary["status"] == "COMPLETED"
        assert summary["predictions_written"] == 2
        assert output.is_file()
        assert grain_csv.read_bytes() == before

        with open(output, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 2
        assert all(row["status"] == PREDICTED for row in rows)
        assert all(row["variety"] in {"Basmati", "Kolam"} for row in rows)

    def test_attach_on_missing_image_is_not_evaluable(self, tmp_path):
        from src.pipeline.variety_adapter import attach_variety_predictions

        grain_csv = tmp_path / "grains.csv"
        self._write_grain_csv(grain_csv)
        adapter = VarietyClassifierAdapter(enabled=True)
        adapter.enabled = True
        adapter.checkpoint = DEFAULT_CHECKPOINT
        adapter.probe_path = DEFAULT_PROBE

        summary = attach_variety_predictions(
            tmp_path / "absent.jpg",
            grain_csv,
            adapter,
            tmp_path / "out.csv",
        )
        assert summary["status"] == NOT_EVALUABLE
        assert summary["predictions_written"] == 0
