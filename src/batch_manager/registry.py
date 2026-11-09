"""Batch registry: a JSON index built by scanning stored manifests (Phase 6.7.4).

The index is a cache for fast listing, not a source of truth. ``refresh()``
always re-reads the manifests on disk, so a manually copied batch directory or
a deleted batch is reflected without any migration step.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .store import BatchStore

SCHEMA_VERSION = "6.7.4"


@dataclass
class BatchSummary:
    """Flat, display-ready view of one completed batch."""

    batch_id: str
    created_at: str
    image_filename: str
    image_sha256: str
    total_candidates: int
    accepted_grains: int
    rejected_candidates: int
    measured_grains: int
    review_required_grains: int
    outlier_grains: int
    mean_px: Optional[float]
    median_px: Optional[float]
    std_px: Optional[float]
    cv_percent: Optional[float]
    min_px: Optional[float]
    max_px: Optional[float]
    measurement_unit: str
    calibration_status: str
    physical_units_available: bool
    validation_status: str
    categorization_status: str
    category_id: str
    overall_status: str
    duration_seconds: Optional[float]
    reference_diameter_mm: Optional[float] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _get(mapping: Any, *keys: str, default: Any = None) -> Any:
    """Read the first present key from a mapping."""
    if not isinstance(mapping, dict):
        return default
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def summarize_manifest(manifest: Dict[str, Any]) -> BatchSummary:
    """Convert a pipeline manifest into a :class:`BatchSummary`."""
    counts = manifest.get("candidate_counts") or {}
    governance = manifest.get("governance_statuses") or {}
    input_meta = manifest.get("input_metadata") or {}
    population_a = (manifest.get("population_statistics") or {}).get("population_a") or {}
    stats = population_a.get("statistics") or {}

    return BatchSummary(
        batch_id=str(manifest.get("batch_id", "")),
        created_at=str(
            _get(manifest, "completion_timestamp", "execution_timestamp", default="")
        ),
        image_filename=str(input_meta.get("filename", "")),
        image_sha256=str(input_meta.get("sha256", "")),
        total_candidates=int(_get(counts, "total_candidates", default=0)),
        accepted_grains=int(_get(counts, "accepted_grains", default=0)),
        rejected_candidates=int(_get(counts, "rejected_candidates", default=0)),
        measured_grains=int(_get(counts, "measured_grains", default=0)),
        review_required_grains=int(_get(counts, "review_required_grains", default=0)),
        outlier_grains=int(_get(counts, "outlier_grains", default=0)),
        mean_px=_as_float(_get(stats, "mean_px", "mean")),
        median_px=_as_float(_get(stats, "median_px", "median")),
        std_px=_as_float(_get(stats, "std_px", "sample_std_px")),
        cv_percent=_as_float(_get(stats, "cv_percent")),
        min_px=_as_float(_get(stats, "min_px", "min")),
        max_px=_as_float(_get(stats, "max_px", "max")),
        measurement_unit=str(_get(population_a, "measurement_unit", default="px")),
        calibration_status=str(governance.get("calibration_status", "UNCERTAIN")),
        physical_units_available=bool(governance.get("physical_units_available", False)),
        validation_status=str(
            governance.get("empirical_validation_status", "VALIDATION_PENDING")
        ),
        categorization_status=str(
            governance.get("categorization_status", "CATEGORIZATION_PENDING")
        ),
        category_id=str(governance.get("assigned_category_id", "UNASSIGNED")),
        overall_status=str(manifest.get("overall_status", "UNKNOWN")),
        duration_seconds=_as_float(manifest.get("total_duration_seconds")),
        reference_diameter_mm=_as_float(input_meta.get("reference_diameter_mm")),
        warnings=list(manifest.get("warnings") or []),
    )


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class BatchRegistry:
    """Scans the store and maintains ``index.json``."""

    def __init__(self, store: BatchStore) -> None:
        self.store = store

    @property
    def index_path(self) -> Path:
        return self.store.index_path

    def refresh(self) -> List[BatchSummary]:
        """Rebuild the summary list from disk and rewrite the index file."""
        summaries: List[BatchSummary] = []
        for batch_id in self.store.completed_batch_ids():
            try:
                manifest = self.store.load_manifest(batch_id)
            except (OSError, ValueError):
                continue
            summary = summarize_manifest(manifest)
            if not summary.batch_id:
                summary.batch_id = batch_id
            summaries.append(summary)

        summaries.sort(key=lambda s: s.created_at, reverse=True)
        self._write_index(summaries)
        return summaries

    def summaries(self) -> List[BatchSummary]:
        """Return summaries from the cache, refreshing when it is absent/stale."""
        cached = self._read_index()
        if cached is not None:
            on_disk = set(self.store.completed_batch_ids())
            if {s.batch_id for s in cached} == on_disk:
                return cached
        return self.refresh()

    def get(self, batch_id: str) -> Optional[BatchSummary]:
        for summary in self.summaries():
            if summary.batch_id == batch_id:
                return summary
        return None

    # ------------------------------------------------------------- index i/o
    def _write_index(self, summaries: List[BatchSummary]) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "batch_count": len(summaries),
            "batches": [summary.to_dict() for summary in summaries],
        }
        self.index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _read_index(self) -> Optional[List[BatchSummary]]:
        if not self.index_path.is_file():
            return None
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if payload.get("schema_version") != SCHEMA_VERSION:
            return None

        summaries: List[BatchSummary] = []
        for entry in payload.get("batches", []):
            known = {f for f in BatchSummary.__dataclass_fields__}  # type: ignore[attr-defined]
            filtered = {key: value for key, value in entry.items() if key in known}
            try:
                summaries.append(BatchSummary(**filtered))
            except TypeError:
                return None
        return summaries
