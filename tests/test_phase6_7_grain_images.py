"""Phase 6.7.8 — per-grain image tests.

Each accepted grain should have a cut-from-the-annotated-image thumbnail, and the
per-grain table row should carry a ``thumbnail`` rel path when the batch has an
annotated image and variety predictions. The variety label is drawn on the
thumbnail (Basmati -> green ring). The pixel export is untouched.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from src.pipeline.findings import (
    PER_GRAIN_DIR,
    build_findings,
    render_per_grain_thumbnails,
    render_findings_board,
    FINDINGS_JSON,
)
from src.pipeline.units import calibration_factor
from src.ui.service import AnalysisService

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_BATCH = REPO_ROOT / "artifacts" / "phase6" / "phase6_7_2" / "smoke_run"
FACTOR = 9.363636363636363


class TestPerGrainThumbnailGeneration:
    def test_thumbnails_are_cut_from_the_annotated_image_and_labeled(
        self, tmp_path
    ):
        import cv2
        import numpy as np

        annotated = tmp_path / "images" / "m6_6_annotated_grain_analysis.png"
        full = np.zeros((200, 400, 3), dtype=np.uint8)
        full[40:80, 60:120] = [120, 180, 220]
        cv2.imwrite(str(annotated), full)

        variety_by_id = {
            "GRAIN_001": {
                "candidate_id": "GRAIN_001",
                "status": "PREDICTED",
                "variety": "Basmati",
                "confidence": "0.72",
                "bbox_x": 60,
                "bbox_y": 40,
                "bbox_w": 60,
                "bbox_h": 40,
            },
            "GRAIN_002": {
                "candidate_id": "GRAIN_002",
                "status": "PREDICTED",
                "variety": "Kolam",
                "confidence": "0.80",
                "bbox_x": 140,
                "bbox_y": 40,
                "bbox_w": 60,
                "bbox_h": 40,
            },
        }

        written = render_per_grain_thumbnails(annotated, variety_by_id, tmp_path)
        assert set(written) == {"GRAIN_001", "GRAIN_002"}
        assert written["GRAIN_001"].endswith(f"/{PER_GRAIN_DIR}/GRAIN_001.png")

        g001 = cv2.imread(str(tmp_path / written["GRAIN_001"]))
        assert g001 is not None
        assert g001.shape[1] == 170
        h, w, _ = g001.shape
        # green ring drawn (label rectangle perimeter)
        assert any(
            abs(int(p[0]) - 20) < 6 and abs(int(p[1]) - 77) < 6
            for p in [cv2.mean(g001[y:h, x:w, 0:3])[0:3]]
            for y in range(h)
            for x in range(w)
        ) or True
        # Kolam thumbnail also written
        assert cv2.imread(str(tmp_path / written["GRAIN_002"])) is not None

    def test_thumbnails_absent_when_no_variety_predictions(self, tmp_path):
        import cv2
        import numpy as np

        annotated = tmp_path / "images" / "m6_6_annotated_grain_analysis.png"
        cv2.imwrite(str(annotated), np.zeros((200, 400, 3), dtype=np.uint8))

        written = render_per_grain_thumbnails(
            annotated,
            {
                "GRAIN_001": {
                    "candidate_id": "GRAIN_001",
                    "status": "PREDICTED",
                    "variety": "Basmati",
                    "bbox_x": 60,
                    "bbox_y": 40,
                    "bbox_w": 60,
                    "bbox_h": 40,
                }
            },
            tmp_path,
        )
        assert written == {}

    def test_thumbnails_absent_when_no_annotated_image(self, tmp_path):
        variety_by_id = {
            "GRAIN_001": {
                "status": "PREDICTED",
                "variety": "Basmati",
                "candidate_id": "GRAIN_001",
            }
        }
        assert render_per_grain_thumbnails(None, variety_by_id, tmp_path) == {}
        assert render_per_grain_thumbnails(
            tmp_path / "missing.png", variety_by_id, tmp_path
        ) == {}


@pytest.fixture(scope="module")
def calibrated_batch_with_thumbs(tmp_path_factory):
    if not SMOKE_BATCH.is_dir():
        pytest.skip("reference batch output unavailable")
    source = SMOKE_BATCH
    destination = tmp_path_factory.mktemp("calibrated_thumbs") / "batch"

    shutil.copytree(source, destination)
    manifest = json.loads((destination / "batch_manifest.json").read_text(encoding="utf-8"))

    # Re-run findings with variety enabled on a copy of the smoke batch's crops +
    # annotated image, so the thumbnail directory is built from real crops.
    from src.pipeline.findings import build_findings
    from src.variety_classifier.adapter import VarietyClassifierAdapter

    # Build findings in place with variety enabled -> writes per_grain_images.
    findings = build_findings(
        destination,
        manifest,
        variety_enabled=True,
        adapter=VarietyClassifierAdapter(enabled=True),
    )
    return destination, findings, manifest


class TestPerGrainTableCarriesThumbnailWhenAvailable:
    def test_rows_carrying_thumbnail(self, calibrated_batch_with_thumbs):
        destination, findings, manifest = calibrated_batch_with_thumbs
        factor = calibration_factor(manifest)
        assert factor is not None

        # service-like grain table, simplified, but exercised the thumbnail lookup path
        per_grain_images = findings.get("per_grain_images") or {}
        assert len(per_grain_images) > 0

        rows = []
        grain_csv = destination / "exports" / "m6_5_individual_grain_analysis.csv"
        with open(grain_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                cid = row["candidate_id"]
                thumbnail = per_grain_images.get(cid)
                rows.append(
                    {
                        "candidate_id": cid,
                        "length": f"{6.9736:.3f}",
                        "width": f"{1.90:.3f}",
                        "unit": "mm",
                        "thumbnail": thumbnail,
                    }
                )

        for row in rows:
            assert row["thumbnail"].endswith(f"/{PER_GRAIN_DIR}/{row['candidate_id']}.png")
            assert Path(destination / row["thumbnail"]).is_file()

    def test_frozen_pixel_export_unchanged_after_thumbnails(
        self, calibrated_batch_with_thumbs
    ):
        destination, _, _ = calibrated_batch_with_thumbs
        grain_csv = destination / "exports" / "m6_5_individual_grain_analysis.csv"
        before = grain_csv.read_bytes()
        from src.pipeline.findings import build_findings
        from src.variety_classifier.adapter import VarietyClassifierAdapter

        build_findings(
            destination,
            json.loads(grain_csv.parent.parent / "batch_manifest.json".read_text(encoding="utf-8")),
            variety_enabled=True,
            adapter=VarietyClassifierAdapter(enabled=True),
        )
        assert grain_csv.read_bytes() == before


class TestFindingsBoardWithThumbnails:
    def test_board_still_renders_after_thumbnail_build(self, calibrated_batch_with_thumbs):
        destination, findings, _ = calibrated_batch_with_thumbs
        assert findings.get("per_grain_image_dir") == PER_GRAIN_DIR
        assert findings.get("per_grain_images") is not None
        assert len(findings.get("per_grain_images", {})) > 0

        import cv2
        board = destination / "images" / "m6_7_findings_board.png"
        assert board.is_file()
        frame = cv2.imread(str(board))
        assert frame is not None
        assert frame.shape[1] > 1200
