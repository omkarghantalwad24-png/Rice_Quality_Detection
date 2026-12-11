"""Phase 6.7.7 — operator findings package: uploaded/annotated images, experimental variety estimate, findings board PNG and JSON summary.

Governance: the variety estimate is computed *after* the pipeline has finished,
from a separate CSV, and is labelled experimental everywhere. It never enters the
morphology or statistics path, and no reported status is upgraded.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.pipeline.units import (
    calibration_factor,
    convert_grain_rows,
    convert_length_statistics,
    format_mm_table,
    mm_value,
    PER_GRAIN_DIR,
)

from src.variety_classifier.adapter import (
    DISABLED,
    DOMAIN_SHIFT_NOTE,
    NOT_EVALUABLE,
    PREDICTED,
    VarietyClassifierAdapter,
)

ORIGINAL_CANDIDATES = (
    "images/m6_6_original_image.png",
    "images/original_image.png",
)
ANNOTATED_CANDIDATES = (
    "images/m6_6_annotated_grain_analysis.png",
    "images/annotated_grain_analysis.png",
)
GRAIN_TABLE = "exports/m6_5_individual_grain_analysis.csv"
VARIETY_TABLE = "exports/experimental_variety_predictions.csv"
MM_TABLE = "exports/per_grain_measurements_mm.csv"
PER_GRAIN_DIR = "per_grain_images"
FINDINGS_JSON = "exports/findings_summary.json"
FINDINGS_BOARD = "images/m6_7_findings_board.png"

MM_TABLE_HEADER = (
    "candidate_id",
    "length_mm",
    "width_mm",
    "area_mm2",
    "perimeter_mm",
    "aspect_ratio",
    "measurement_status",
)

VARIETY_CAVEAT = (
    "Rice type is an experimental classifier estimate, not a validated "
    "identification: the Phase 5 models were trained on close-up 224x224 crops "
    "and have not been validated for batch photographs."
)


def _first_existing(base: Path, candidates) -> Optional[Path]:
    for relative in candidates:
        path = base / relative
        if path.is_file():
            return path
    return None


def _relative(base: Path, path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return str(path)


def _read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _as_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_true(value: Any) -> bool:
    return str(value).strip().lower() == "true"


def _write_csv_rows(
    path: Path,
    fieldnames: Iterable[str],
    rows: Iterable[Dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(list(rows))


# ------------------------------------------------------------ variety summary
def summarize_variety(
    rows: List[Dict[str, str]], status_if_empty: str = DISABLED
) -> Dict[str, Any]:
    """Aggregate per-grain predictions into a single experimental estimate."""
    predicted = [
        row
        for row in rows
        if str(row.get("status", "")).upper() == PREDICTED
        and row.get("variety")
    ]

    summary: Dict[str, Any] = {
        "status": status_if_empty,
        "dominant_variety": None,
        "share": None,
        "counts": {},
        "mean_confidence": None,
        "probe_agreement_rate": None,
        "grains_predicted": 0,
        "caveat": VARIETY_CAVEAT,
        "domain_shift": DOMAIN_SHIFT_NOTE,
        "note": "No per-grain variety predictions were available.",
    }
    if not predicted:
        return summary

    counts = Counter(str(row["variety"]) for row in predicted)
    dominant, dominant_count = counts.most_common(1)[0]

    confidences = [
        c for c in (_as_float(row.get("confidence")) for row in predicted) if c is not None
    ]
    agreements = [
        str(row.get("probe_agreement")).strip().lower()
        for row in predicted
        if str(row.get("probe_agreement")).strip().lower() in {"true", "false"}
    ]

    summary.update(
        {
            "status": "EXPERIMENTAL_ESTIMATE",
            "dominant_variety": dominant,
            "share": round(dominant_count / len(predicted), 4),
            "counts": dict(counts),
            "mean_confidence": (
                round(sum(confidences) / len(confidences), 4) if confidences else None
            ),
            "probe_agreement_rate": (
                round(sum(1 for a in agreements if a == "true") / len(agreements), 4)
                if agreements
                else None
            ),
            "grains_predicted": len(predicted),
            "note": "Single-batch experimental consensus across predicted grains.",
        }
    )
    return summary


# ------------------------------------------------------------------- grain thumbnails
def _draw_label_on_thumb(
    image_rgb: Any,
    label: str,
    confidence: Optional[float],
    *,
    font_scale: float = 0.55,
    thickness: int = 2,
) -> Any:
    """Draw a variety + confidence label on a RGB thumb and return a BGR frame."""
    import cv2

    frame = cv2.cvtColor(__import__("numpy").asarray(image_rgb), cv2.COLOR_RGB2BGR)
    h, w = frame.shape[:2]
    label_text = str(label)
    if confidence is not None:
        try:
            label_text = f"{label} ({float(confidence):.2f})"
        except (TypeError, ValueError):
            pass

    (t_width, t_height), baseline = cv2.getTextSize(
        label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    pad_x = 6
    pad_y = 4
    box_h = t_height + pad_y * 2 + (baseline if baseline else 0)
    x0 = 6
    y0 = h - box_h
    if y0 < 0:
        y0 = 0

    cv2.rectangle(
        frame,
        (x0, y0),
        (x0 + t_width + pad_x * 2, y0 + box_h + pad_y),
        (244, 247, 252),
        thickness=cv2.FILLED,
    )
    cv2.rectangle(
        frame,
        (x0, y0),
        (x0 + t_width + pad_x * 2, y0 + box_h + pad_y),
        (36, 130, 97),
        thickness=1,
    )
    cv2.putText(
        frame,
        label_text,
        (x0 + pad_x, y0 + t_height + pad_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (20, 107, 77),
        thickness=thickness,
    )
    return frame


def render_per_grain_thumbnails(
    annotated_path: Optional[Path],
    variety_by_id: Dict[str, Dict[str, str]],
    base: Path,
    *,
    out_dir_name: str = PER_GRAIN_DIR,
    thumb_width: int = 170,
) -> Dict[str, str]:
    """Cut one thumbnail per labelled grain from the annotated output and label it.

    Returns ``{candidate_id: relative_path}`` for the thumbnails that were written.
    
    The bbox is taken from ``variety_by_id`` when present; otherwise it is read from the
    per-grain measurement CSV (``GRAIN_TABLE``) by candidate id, which always carries the
    segmentation bbox.
    """
    out_dir = base / out_dir_name
    thumbnails: Dict[str, str] = {}

    if annotated_path is None or not annotated_path.is_file():
        return thumbnails

    import csv
    import cv2
    import numpy as np

    full = cv2.imread(str(annotated_path), cv2.IMREAD_COLOR)
    if full is None:
        return thumbnails
    h, w = full.shape[:2]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional bbox lookup from the grain measurement table when the variety map has none.
    grain_bbox_by_id: Dict[str, Dict[str, int]] = {}
    grain_table_path = base / GRAIN_TABLE
    if grain_table_path.is_file():
        try:
            with grain_table_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for g_row in reader:
                    cid = str(g_row.get("candidate_id", ""))
                    try:
                        grain_bbox_by_id[cid] = {
                            "bbox_x": int(round(float(g_row.get("bbox_x", 0)))),
                            "bbox_y": int(round(float(g_row.get("bbox_y", 0)))),
                            "bbox_w": max(1, int(round(float(g_row.get("bbox_w", 1))))),
                            "bbox_h": max(1, int(round(float(g_row.get("bbox_h", 1))))),
                        }
                    except (TypeError, ValueError):
                        continue
        except Exception:
            grain_bbox_by_id = None

    for candidate_id, row in sorted(variety_by_id.items()):
        if str(row.get("status", "")).upper() != PREDICTED and not row.get("variety"):
            continue

        # Prefer bbox in the variety map; fall back to the grain measurement table.
        try:
            if row.get("bbox_x") is not None and str(row.get("bbox_x", "")).strip() != "":
                x = max(0, int(round(float(row.get("bbox_x", 0)))))
                y = max(0, int(round(float(row.get("bbox_y", 0)))))
                bw = max(1, int(round(float(row.get("bbox_w", 1)))))
                bh = max(1, int(round(float(row.get("bbox_h", 1)))))
            elif grain_bbox_by_id and candidate_id in grain_bbox_by_id:
                gb = grain_bbox_by_id[candidate_id]
                x, y, bw, bh = gb["bbox_x"], gb["bbox_y"], gb["bbox_w"], gb["bbox_h"]
            else:
                continue
        except (TypeError, ValueError):
            continue

        x1 = min(w, x + bw)
        y1 = min(h, y + bh)
        crop = full[y:y1, x:x1]
        if crop.size == 0:
            continue

        scale = thumb_width / max(1, crop.shape[1])
        thumb_h = max(1, int(round(crop.shape[0] * scale)))
        thumb = cv2.resize(crop, (thumb_width, thumb_h), interpolation=cv2.INTER_AREA)

        confidence: Optional[float] = None
        try:
            confidence = float(row.get("confidence"))
        except (TypeError, ValueError):
            confidence = None

        labeled = _draw_label_on_thumb(
            cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB),
            row.get("variety", ""),
            confidence,
        )

        dest = out_dir / f"{candidate_id}.png"
        cv2.imwrite(str(dest), labeled)
        if dest.is_file():
            thumbnails[candidate_id] = f"{out_dir_name}/{dest.name}"

    return thumbnails


# ------------------------------------------------------------------- board art
def _load_rgb(path: Optional[Path]):
    """Load an image as RGB for display, or ``None`` when unreadable."""
    if path is None or not Path(path).is_file():
        return None
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _board_lines(findings: Dict[str, Any]) -> List[tuple]:
    """(text, fontsize, colour) rows drawn on the findings board."""
    counts = findings.get("candidate_counts") or {}
    stats = findings.get("length_statistics") or {}
    mm_stats = findings.get("length_statistics_mm") or {}
    variety = findings.get("variety") or {}
    unit = mm_stats.get("unit") or stats.get("unit") or "px"

    if unit == "mm" and mm_stats:
        stats = {
            "mean_px": mm_stats.get("mean_mm"),
            "median_px": mm_stats.get("median_mm"),
            "std_px": mm_stats.get("std_mm"),
            "cv_percent": mm_stats.get("cv_percent"),
            "min_px": mm_stats.get("min_mm"),
            "max_px": mm_stats.get("max_mm"),
        }
    else:
        unit = stats.get("unit") or "px"

    if variety.get("dominant_variety"):
        variety_line = (
            f"RICE TYPE (experimental): {variety['dominant_variety']}   "
            f"|   {round((variety.get('share', 0) or 0) * 100)}% of "
            f"{variety.get('grains_predicted', 0)} grains   "
            f"|   mean confidence {variety.get('mean_confidence')}"
        )
    else:
        variety_line = f"RICE TYPE (experimental): not available ({variety.get('status', 'DISABLED')})"

    def num(value, digits=2):
        return "—" if value is None else f"{float(value):.{digits}f}"

    return [
        (
            f"GRAINS:  {counts.get('total_candidates', 0)} detected  |  "
            f"{counts.get('accepted_grains', 0)} accepted  |  "
            f"{counts.get('rejected_candidates', 0)} rejected (too small)  |  "
            f"{counts.get('measured_grains', 0)} measured  |  "
            f"{counts.get('review_required_grains', 0)} need review  |  "
            f"{counts.get('outlier_grains', 0)} outlier",
            10.5,
            "#14201c",
        ),
        (
            f"LENGTH ({unit}):  mean {num(stats.get('mean_px'))}  |  median {num(stats.get('median_px'))}"
            f"  |  SD {num(stats.get('std_px'))}  |  CV {num(stats.get('cv_percent'))}%"
            f"  |  range {num(stats.get('min_px'))}-{num(stats.get('max_px'))}",
            10.5,
            "#14201c",
        ),
        (
            f"CALIBRATION: {findings.get('calibration_status')}  |  "
            f"VALIDATION: {findings.get('validation_status')}  |  "
            f"CATEGORIZATION: {findings.get('categorization_status')}",
            10.5,
            "#4b5f57",
        ),
        (variety_line, 10.5, "#1f6b4d"),
        (VARIETY_CAVEAT, 8.6, "#8a5a00"),
        (
            "Pixel units unless a user-confirmed coin diameter was supplied. No commercial grading, "
            "no defect claims, no status upgrades.",
            8.6,
            "#4b5f57",
        ),
    ]


def render_findings_board(
    findings: Dict[str, Any],
    original_path: Optional[Path],
    annotated_path: Optional[Path],
    destination: Path,
    dpi: int = 140,
) -> Path:
    """Render the combined findings board PNG (photograph + result + findings)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    import numpy as np

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    figure = Figure(figsize=(13.5, 9.2), dpi=dpi, facecolor="white")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 2, height_ratios=(3.0, 1.75), hspace=0.16, wspace=0.05)

    panels = (
        (grid[0, 0], _load_rgb(original_path), "Uploaded photograph"),
        (grid[0, 1], _load_rgb(annotated_path), "Final output — detected grains & measurements"),
    )
    for spec, image, title in panels:
        axis = figure.add_subplot(spec)
        axis.set_facecolor("#eef2ef")
        axis.set_title(title, fontsize=12, color="#14201c", pad=8, fontweight="bold")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#d9e2dc")
        if image is not None:
            axis.imshow(image)
        else:
            axis.text(
                0.5,
                0.5,
                "image unavailable",
                ha="center",
                va="center",
                fontsize=10,
                color="#4b5f57",
                transform=axis.transAxes,
            )

    text_axis = figure.add_subplot(grid[1, :])
    text_axis.axis("off")
    text_axis.set_xlim(0, 1)
    text_axis.set_ylim(0, 1)
    text_axis.add_patch(
        Rectangle((0, 0), 1, 1, facecolor="#f7faf8", edgecolor="#d9e2dc")
    )

    cursor = 0.93
    for text, size, colour in _board_lines(findings):
        text_axis.text(
            0.012,
            cursor,
            text,
            fontsize=size,
            color=colour,
            va="top",
            ha="left",
            transform=text_axis.transAxes,
        )
        cursor -= 0.165

    figure.text(
        0.012,
        0.975,
        f"Batch findings — {findings.get('batch_id', '')}",
        fontsize=15,
        fontweight="bold",
        color="#14201c",
    )
    figure.text(
        0.012,
        0.955,
        f"Photograph: {findings.get('image_filename', '')}",
        fontsize=9,
        color="#4b5f57",
    )

    figure.savefig(destination, dpi=dpi, facecolor="white", bbox_inches="tight")
    return destination


# ------------------------------------------------------------------- assembly
def build_findings(
    output_dir: Path | str,
    manifest: Dict[str, Any],
    variety_enabled: bool = True,
    adapter: Optional[VarietyClassifierAdapter] = None,
    max_grains: Optional[int] = None,
    render_board: bool = True,
) -> Dict[str, Any]:
    """Assemble, persist and return the findings package for one batch."""
    from src.pipeline.variety_adapter import attach_variety_predictions

    base = Path(output_dir)
    counts = manifest.get("candidate_counts") or {}
    governance = manifest.get("governance_statuses") or {}
    population_a = (manifest.get("population_statistics") or {}).get("population_a") or {}
    statistics = dict(population_a.get("statistics") or {})
    statistics.setdefault("unit", population_a.get("measurement_unit", "px"))

    grain_rows = _read_rows(base / GRAIN_TABLE)

    # Millimetre view: available only with an explicit, recorded calibration.
    factor = calibration_factor(manifest)
    mm_table_path: Optional[Path] = None
    mm_rows: List[Dict[str, Any]] = []
    if factor is not None:
        mm_rows = format_mm_table(convert_grain_rows(grain_rows, factor))
        mm_table_path = base / MM_TABLE
        _write_csv_rows(mm_table_path, list(mm_rows[0].keys()) if mm_rows else list(MM_TABLE_HEADER), mm_rows)

    review_grains = [
        row.get("candidate_id", "")
        for row in grain_rows
        if _is_true(row.get("measurement_review_required"))
    ]
    outlier_grains = [
        row.get("candidate_id", "")
        for row in grain_rows
        if _is_true(row.get("is_statistical_outlier"))
    ]

    original_path = _first_existing(base, ORIGINAL_CANDIDATES)
    annotated_path = _first_existing(base, ANNOTATED_CANDIDATES)

    # Per-grain labeled thumbnails: cut from the annotated output image, with the
    # estimated variety + confidence taped on. Available only when the annotated
    # image and per-grain variety predictions both exist.
    variety_by_id: Dict[str, Dict[str, str]] = {}
    if variety_enabled:
        active_adapter = adapter or VarietyClassifierAdapter(enabled=True)
        if active_adapter.available() and original_path is not None:
            try:
                attachment = attach_variety_predictions(
                    image_path=original_path,
                    grain_csv_path=base / GRAIN_TABLE,
                    adapter=active_adapter,
                    output_csv=base / VARIETY_TABLE,
                    max_grains=max_grains,
                )
                variety_rows = _read_rows(base / VARIETY_TABLE)
                variety_by_id = {
                    row["candidate_id"]: row
                    for row in variety_rows
                    if row.get("candidate_id")
                }
                variety = summarize_variety(variety_rows)
                variety["attachment"] = attachment
            except Exception as exc:  # pragma: no cover - defensive
                variety = summarize_variety([], status_if_empty=NOT_EVALUABLE)
                variety["note"] = f"Variety inference failed: {exc}"
        else:
            variety = summarize_variety([], status_if_empty=NOT_EVALUABLE)
            variety["note"] = (
                "Classifier enabled but its model files (or the photograph copy) "
                "are unavailable; no estimate was produced."
            )
    else:
        variety = summarize_variety([], status_if_empty=DISABLED)

    per_grain_images: Dict[str, str] = {}
    if annotated_path is not None and variety_by_id:
        try:
            per_grain_images = render_per_grain_thumbnails(annotated_path, variety_by_id, base)
        except Exception as exc:  # pragma: no cover - defensive
            # Thumbnails are an additive artifact; a failure here must not lose the rest
            # of the findings package.
            per_grain_images = {}
            variety.setdefault("note", "").rstrip()
            variety["note"] = (variety.get("note") or "") + f" | Per-grain thumbnail render failed: {exc}"

    findings: Dict[str, Any] = {
        "batch_id": manifest.get("batch_id", ""),
        "image_filename": (manifest.get("input_metadata") or {}).get("filename", ""),
        "original_image": _relative(base, original_path),
        "annotated_image": _relative(base, annotated_path),
        "findings_board": None,
        "candidate_counts": counts,
        "length_statistics": statistics,
        "length_statistics_mm": convert_length_statistics(statistics, factor),
        "length_statistics_mm_population_b": convert_length_statistics(
            ((manifest.get("population_statistics") or {}).get("population_b") or {}).get(
                "statistics"
            )
            or {},
            factor,
        ),
        "measurement_unit": "mm" if factor is not None else "px",
        "pixels_per_mm": round(factor, 6) if factor is not None else None,
        "per_grain_mm_table": _relative(base, mm_table_path) if mm_table_path else None,
        "per_grain_image_dir": PER_GRAIN_DIR if per_grain_images else None,
        "per_grain_images": per_grain_images,
        "variety": variety,
        "review_required_grains": review_grains,
        "outlier_grains": outlier_grains,
        "calibration_status": governance.get("calibration_status"),
        "validation_status": governance.get("empirical_validation_status"),
        "categorization_status": governance.get("categorization_status"),
        "notes": [
            "Length statistics are in image pixels unless a user-confirmed coin "
            "diameter was supplied.",
            "The variety estimate is experimental and is not part of the batch "
            "statistics, which are identical whether it is enabled or not.",
        ],
    }

    if render_board:
        try:
            board_path = render_findings_board(
                findings, original_path, annotated_path, base / FINDINGS_BOARD
            )
            findings["findings_board"] = _relative(base, board_path)
        except Exception as exc:  # pragma: no cover - defensive
            findings["board_error"] = str(exc)

    (base / FINDINGS_JSON).parent.mkdir(parents=True, exist_ok=True)
    (base / FINDINGS_JSON).write_text(
        json.dumps(findings, indent=2, default=str), encoding="utf-8"
    )
    return findings
