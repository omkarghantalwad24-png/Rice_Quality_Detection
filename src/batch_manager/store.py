"""Directory-backed storage for completed batch analyses (Phase 6.7.4).

Layout (every path is inside ``root``)::

    <root>/<BATCH_ID>/batch_manifest.json
    <root>/<BATCH_ID>/exports/...
    <root>/<BATCH_ID>/images/...
    <root>/<BATCH_ID>/charts/...
    <root>/<BATCH_ID>/reports/...
    <root>/index.json            <- registry cache (see registry.py)
    <root>/uploads/<file>        <- optional retained source photographs

The store treats ``batch_manifest.json`` as the authoritative record of a
completed batch, exactly as written by the pipeline. Nothing in this module
computes or alters measurement values.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

MANIFEST_FILENAME = "batch_manifest.json"
INDEX_FILENAME = "index.json"
UPLOADS_DIRNAME = "_uploads"

_BATCH_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")


class BatchStoreError(Exception):
    """Raised for invalid batch identifiers or out-of-root path access."""


def validate_batch_id(batch_id: str) -> str:
    """Return a validated batch identifier or raise."""
    if not isinstance(batch_id, str) or not _BATCH_ID_PATTERN.match(batch_id):
        raise BatchStoreError(
            f"Invalid batch identifier {batch_id!r}: expected 1-64 characters of "
            "letters, digits, underscore or hyphen."
        )
    return batch_id


class BatchStore:
    """Owns the on-disk location of every analysed batch."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths
    def batch_dir(self, batch_id: str) -> Path:
        """Absolute directory for a batch (not created here)."""
        return self.root / validate_batch_id(batch_id)

    def manifest_path(self, batch_id: str) -> Path:
        return self.batch_dir(batch_id) / MANIFEST_FILENAME

    @property
    def index_path(self) -> Path:
        return self.root / INDEX_FILENAME

    @property
    def uploads_dir(self) -> Path:
        path = self.root / UPLOADS_DIRNAME
        path.mkdir(parents=True, exist_ok=True)
        return path

    def artifact_path(self, batch_id: str, relative_path: str) -> Path:
        """Resolve an artifact inside a batch, refusing anything outside it."""
        base = self.batch_dir(batch_id)
        candidate = (base / relative_path).resolve()
        try:
            candidate.relative_to(base.resolve())
        except ValueError as exc:
            raise BatchStoreError(
                f"Artifact path escapes the batch directory: {relative_path!r}"
            ) from exc
        return candidate

    # ------------------------------------------------------------------ state
    def exists(self, batch_id: str) -> bool:
        return self.manifest_path(batch_id).is_file()

    def completed_batch_ids(self) -> List[str]:
        """Batch identifiers that have a manifest on disk, newest first."""
        found = []
        for entry in self.root.iterdir():
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            if (entry / MANIFEST_FILENAME).is_file():
                found.append(entry.name)
        return sorted(found, key=self._manifest_mtime, reverse=True)

    def _manifest_mtime(self, batch_id: str) -> float:
        try:
            return self.manifest_path(batch_id).stat().st_mtime
        except OSError:
            return 0.0

    def load_manifest(self, batch_id: str) -> Dict[str, Any]:
        path = self.manifest_path(batch_id)
        if not path.is_file():
            raise BatchStoreError(f"No completed batch manifest found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def load_export_json(self, batch_id: str) -> Optional[Dict[str, Any]]:
        """Return the full analysis export when present (else ``None``)."""
        path = self.artifact_path(batch_id, "exports/m6_5_batch_analysis.json")
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    # ----------------------------------------------------------------- naming
    def unique_batch_id(self, base: str) -> str:
        """Return ``base`` or ``base_2``, ``base_3``… so existing batches survive."""
        cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", base).strip("_-") or "BATCH"
        cleaned = cleaned[:64]
        if not self.exists(cleaned):
            return cleaned
        for suffix in range(2, 1000):
            candidate = f"{cleaned[:60]}_{suffix}"
            if not self.exists(candidate):
                return candidate
        raise BatchStoreError(f"Unable to derive a unique batch id from {base!r}")

    # ---------------------------------------------------------------- uploads
    def store_upload(self, filename: str, data: bytes) -> Path:
        """Persist an uploaded photograph under ``_uploads`` with a timestamp."""
        safe_name = re.sub(r"[^A-Za-z0-9._\-]+", "_", Path(filename).name) or "input.jpg"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        prefix = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
        target = self.uploads_dir / f"{prefix}_{safe_name}"
        target.write_bytes(data)
        _ = stamp  # timestamp retained in filename for traceability
        return target

    def clear_batch(self, batch_id: str) -> None:
        """Delete a single batch directory (opt-in maintenance helper)."""
        target = self.batch_dir(batch_id)
        if target.is_dir():
            shutil.rmtree(target)
