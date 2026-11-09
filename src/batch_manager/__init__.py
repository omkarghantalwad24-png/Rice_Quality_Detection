"""File-based batch persistence for DhanyaDrishti AI (Phase 6.7.4).

No database is used anywhere in this project. Each analysed batch is a
directory holding the pipeline's own deliverables, and the registry index is a
plain JSON file rebuilt by scanning those directories. The pipeline output
remains the single source of truth: this package never copies or rewrites
measurement data.
"""

from __future__ import annotations

from .compare import ComparisonResult, ComparisonRow, compare_batches
from .registry import BatchRegistry, BatchSummary
from .store import BatchStore, BatchStoreError

__all__ = [
    "BatchRegistry",
    "BatchStore",
    "BatchStoreError",
    "BatchSummary",
    "ComparisonResult",
    "ComparisonRow",
    "compare_batches",
]
