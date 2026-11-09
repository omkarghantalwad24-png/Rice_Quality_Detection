"""Stage execution status definitions for the DhanyaDrishti AI pipeline.

Defines the StageStatus enum and StageResult record used to track stage-level
execution, runtimes, warnings, and errors.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class StageStatus(str, Enum):
    """Execution status for an individual pipeline stage."""
    NOT_STARTED = "NOT_STARTED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_WARNINGS = "COMPLETED_WITH_WARNINGS"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


@dataclass
class StageResult:
    """Execution outcome for a single pipeline stage."""
    stage_name: str
    status: StageStatus = StageStatus.NOT_STARTED
    duration_seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to serializable dictionary."""
        return {
            "stage_name": self.stage_name,
            "status": self.status.value,
            "duration_seconds": round(self.duration_seconds, 4),
            "warnings": self.warnings,
            "error_message": self.error_message,
            "metadata": self.metadata,
        }

