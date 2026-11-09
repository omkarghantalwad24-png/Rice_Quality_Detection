"""Application service layer shared by the web interface and the CLI.

This module owns the only mutable state in the local application: where batches
live on disk and which worker thread is currently running the pipeline.
Matplotlib is not thread-safe, so every pipeline execution is serialised behind
a single process-wide lock.

Governance: nothing here recomputes, smooths, imputes or re-classifies results.
It executes the frozen Phase 6 pipeline and presents what the pipeline wrote.
"""

from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Headless matplotlib configuration must precede any matplotlib import.
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

from src.batch_manager.compare import ComparisonResult, compare_batches
from src.batch_manager.registry import BatchRegistry, BatchSummary
from src.batch_manager.store import BatchStore, BatchStoreError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE_ROOT = REPO_ROOT / "artifacts" / "batches"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MiB

GOVERNANCE_BANNER = (
    "Measurements are expressed in image pixels unless a user-confirmed coin "
    "diameter is supplied. Calibration, empirical validation and categorization "
    "statuses are reported as PENDING / UNCERTAIN and are never upgraded by this "
    "application. No commercial grading and no defect claims are produced."
)

_IMAGE_MAGIC = (
    (b"\xff\xd8\xff", "JPEG"),
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"BM", "BMP"),
    (b"II*\x00", "TIFF"),
    (b"MM\x00*", "TIFF"),
)


class AnalysisServiceError(Exception):
    """Raised when a request cannot be turned into a valid analysis run."""


class AnalysisService:
    """Coordinates storage, the pipeline and the registry."""

    _execution_lock = threading.Lock()

    def __init__(
        self,
        store_root: Path | str | None = None,
        config_path: str | None = None,
        pipeline_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.store = BatchStore(store_root or DEFAULT_STORE_ROOT)
        self.registry = BatchRegistry(self.store)
        self.config_path = config_path
        self._pipeline_factory = pipeline_factory or self._default_pipeline_factory

    # ------------------------------------------------------------------ setup
    def _default_pipeline_factory(self):
        from src.pipeline.batch_pipeline import BatchAnalysisPipeline

        return BatchAnalysisPipeline(config_path=self.config_path)

    # --------------------------------------------------------------- queries
    def list_batches(self) -> List[BatchSummary]:
        return self.registry.summaries()

    def get_summary(self, batch_id: str) -> Optional[BatchSummary]:
        return self.registry.get(batch_id)

    def batch_detail(self, batch_id: str) -> Dict[str, Any]:
        """Everything the detail page needs, read straight from the batch dir."""
        manifest = self.store.load_manifest(batch_id)
        summary = self.get_summary(batch_id)
        export = self.store.load_export_json(batch_id)
        return {
            "batch_id": batch_id,
            "summary": summary.to_dict() if summary else None,
            "manifest": manifest,
            "governance": manifest.get("governance_statuses", {}),
            "candidate_counts": manifest.get("candidate_counts", {}),
            "population_statistics": manifest.get("population_statistics", {}),
            "export": export,
            "artifacts": self.list_artifacts(batch_id),
            "warnings": manifest.get("warnings", []),
            "errors": manifest.get("errors", []),
        }

    def list_artifacts(self, batch_id: str) -> List[Dict[str, Any]]:
        """Enumerate produced files, grouped for presentation."""
        base = self.store.batch_dir(batch_id)
        if not base.is_dir():
            return []

        groups = {
            "images": "Annotated images",
            "charts": "Statistical charts",
            "exports": "Data exports",
            "reports": "Reports",
        }
        artifacts: List[Dict[str, Any]] = []
        for directory, label in groups.items():
            folder = base / directory
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.is_file():
                    artifacts.append(
                        {
                            "group": label,
                            "name": path.name,
                            "rel_path": f"{directory}/{path.name}",
                            "size_kb": round(path.stat().st_size / 1024.0, 1),
                            "is_image": path.suffix.lower() in {".png", ".jpg", ".jpeg"},
                            "is_html": path.suffix.lower() == ".html",
                        }
                    )
        return artifacts

    def compare(self, batch_ids: List[str], baseline_id: Optional[str] = None) -> ComparisonResult:
        summaries: List[BatchSummary] = []
        for batch_id in batch_ids:
            summary = self.get_summary(batch_id)
            if summary is not None:
                summaries.append(summary)
        return compare_batches(summaries, baseline_id=baseline_id)

    def artifact_file(self, batch_id: str, relative_path: str) -> Path:
        path = self.store.artifact_path(batch_id, relative_path)
        if not path.is_file():
            raise AnalysisServiceError(f"Artifact not found: {relative_path}")
        return path

    # -------------------------------------------------------------- execution
    def analyze(
        self,
        image_path: Path | str,
        reference_diameter_mm: Optional[float] = None,
        batch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the unified pipeline once and register the resulting batch."""
        image = Path(image_path).resolve()
        if not image.is_file():
            raise AnalysisServiceError(f"Input photograph does not exist: {image}")
        if image.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise AnalysisServiceError(
                f"Unsupported image type '{image.suffix}'. "
                f"Supported: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            )
        if reference_diameter_mm is not None:
            try:
                reference_diameter_mm = float(reference_diameter_mm)
            except (TypeError, ValueError) as exc:
                raise AnalysisServiceError("Reference diameter must be numeric.") from exc
            if reference_diameter_mm <= 0:
                raise AnalysisServiceError(
                    "Reference diameter must be strictly positive when supplied."
                )

        base_id = batch_id or f"BATCH_{image.stem}"
        from src.batch_manager.store import BatchStoreError as _StoreErr  # local import keeps API flat

        try:
            resolved_id = self.store.unique_batch_id(base_id)
        except _StoreErr as exc:
            raise AnalysisServiceError(str(exc)) from exc

        output_dir = self.store.batch_dir(resolved_id)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Serialise pipeline runs: matplotlib is not thread-safe.
        with self._execution_lock:
            pipeline = self._pipeline_factory()
            context = pipeline.run(
                image_path=image,
                output_dir=output_dir,
                batch_id=resolved_id,
                reference_diameter_mm=reference_diameter_mm,
            )
            manifest = context.to_manifest_dict()

        summaries = self.registry.refresh()
        summary = next((s for s in summaries if s.batch_id == resolved_id), None)
        return {
            "batch_id": resolved_id,
            "output_dir": str(output_dir),
            "summary": summary.to_dict() if summary else None,
            "manifest": manifest,
        }

    def analyze_upload(
        self,
        file_storage: Any,
        reference_diameter_mm: Optional[float] = None,
        batch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate and persist an uploaded photograph, then analyse it."""
        filename = getattr(file_storage, "filename", "") or "upload"
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise AnalysisServiceError(
                f"Unsupported upload type '{suffix or 'unknown'}'. "
                f"Supported: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            )

        data = file_storage.read()
        if not data:
            raise AnalysisServiceError("The uploaded file is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise AnalysisServiceError(
                f"Upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit."
            )
        if not any(data.startswith(magic) for magic, _ in _IMAGE_MAGIC):
            raise AnalysisServiceError(
                "The uploaded file is not a recognised JPEG/PNG/BMP/TIFF image."
            )

        stored = self.store.store_upload(filename, data)
        return self.analyze(
            image_path=stored,
            reference_diameter_mm=reference_diameter_mm,
            batch_id=batch_id or f"BATCH_{Path(filename).stem}",
        )

    # --------------------------------------------------------------- variety
    def variety_available(self) -> bool:
        """The experimental variety classifier is disabled unless configured."""
        return False
