"""Attach experimental variety predictions to a completed batch (Phase 6.7.6).

This module is deliberately outside the analysis pipeline. It reads a finished
batch's grain table, crops each grain from the original photograph, and writes a
*separate* CSV of experimental predictions. It verifies that the source grain
table is untouched before returning; morphology and statistics can therefore
never be influenced by the classifier.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from src.variety_classifier.adapter import (
    DISABLED,
    NOT_EVALUABLE,
    PREDICTED,
    VarietyClassifierAdapter,
)

OUTPUT_COLUMNS = [
    "candidate_id",
    "variety",
    "confidence",
    "p_basmati",
    "p_kolam",
    "status",
    "probe_variety",
    "probe_agreement",
    "latency_ms",
]


def attach_variety_predictions(
    image_path: Path | str,
    grain_csv_path: Path | str,
    adapter: VarietyClassifierAdapter,
    output_csv: Path | str,
    max_grains: Optional[int] = None,
    padding_px: int = 2,
) -> Dict[str, Any]:
    """Write experimental predictions for one batch to ``output_csv``.

    Returns a summary dictionary. When the adapter is disabled or unloadable no
    file is written, so a disabled classifier leaves no artifact behind.
    """
    image_file = Path(image_path)
    grain_file = Path(grain_csv_path)
    output_file = Path(output_csv)

    base_summary: Dict[str, Any] = {
        "module": "variety_adapter",
        "governance": adapter.governance(),
        "source_grain_table": str(grain_file),
        "output": str(output_file),
        "predictions_written": 0,
        "affects_statistics": False,
    }

    if not adapter.available():
        base_summary["status"] = DISABLED if not adapter.enabled else NOT_EVALUABLE
        base_summary["notes"] = [
            "Experimental variety classifier is disabled or its model files are "
            "absent; no predictions were produced and no artifact was written."
        ]
        return base_summary

    if not image_file.is_file():
        base_summary["status"] = NOT_EVALUABLE
        base_summary["notes"] = [f"Source photograph not found: {image_file}"]
        return base_summary
    if not grain_file.is_file():
        base_summary["status"] = NOT_EVALUABLE
        base_summary["notes"] = [f"Grain table not found: {grain_file}"]
        return base_summary

    before = (grain_file.stat().st_size, grain_file.stat().st_mtime_ns)

    image = cv2.imread(str(image_file), cv2.IMREAD_COLOR)
    if image is None:
        base_summary["status"] = NOT_EVALUABLE
        base_summary["notes"] = [f"Unreadable photograph: {image_file}"]
        return base_summary

    rows: List[Dict[str, Any]] = []
    with open(grain_file, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if max_grains is not None and len(rows) >= max_grains:
                break
            candidate_id = row.get("candidate_id", "")
            try:
                x = int(float(row.get("bbox_x", 0))) - padding_px
                y = int(float(row.get("bbox_y", 0))) - padding_px
                w = int(float(row.get("bbox_w", 0))) + 2 * padding_px
                h = int(float(row.get("bbox_h", 0))) + 2 * padding_px
            except (TypeError, ValueError):
                rows.append(
                    {**{c: "" for c in OUTPUT_COLUMNS}, "candidate_id": candidate_id, "status": NOT_EVALUABLE}
                )
                continue

            height, width = image.shape[:2]
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(width, x + w), min(height, y + h)
            crop = image[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None

            prediction = adapter.predict(crop) if crop is not None else None
            if prediction is None:
                rows.append(
                    {**{c: "" for c in OUTPUT_COLUMNS}, "candidate_id": candidate_id, "status": NOT_EVALUABLE}
                )
                continue

            rows.append({"candidate_id": candidate_id, **prediction.to_row()})

    # Governance guard: the measurement table must be byte-identical afterwards.
    after = (grain_file.stat().st_size, grain_file.stat().st_mtime_ns)
    if before != after:  # pragma: no cover - defensive invariant
        raise RuntimeError(
            "Grain measurement table changed during variety inference; aborting."
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    predicted = [r for r in rows if r.get("status") == PREDICTED]
    latencies = [float(r.get("latency_ms") or 0.0) for r in predicted]
    agreements = [
        r.get("probe_agreement")
        for r in predicted
        if str(r.get("probe_agreement")) in {"True", "False"}
    ]
    agreement_rate = (
        sum(1 for value in agreements if str(value) == "True") / len(agreements)
        if agreements
        else None
    )

    base_summary.update(
        {
            "status": "COMPLETED",
            "predictions_written": len(rows),
            "predicted": len(predicted),
            "counts_by_variety": {
                label: sum(1 for r in predicted if r.get("variety") == label)
                for label in ("Basmati", "Kolam")
            },
            "mean_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "probe_agreement_rate": agreement_rate,
            "notes": [
                "Experimental predictions only; morphology, statistics, calibration, "
                "validation and categorization are unaffected.",
                "Not validated for batch photographs (see domain-shift note in governance).",
            ],
        }
    )
    return base_summary
