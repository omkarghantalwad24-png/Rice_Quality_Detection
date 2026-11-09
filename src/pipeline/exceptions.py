"""Exception hierarchy for the DhanyaDrishti AI pipeline.

Defines dedicated exceptions for pipeline orchestrator, input validation,
stage execution, and interface adapter failures.
"""

from typing import Optional


class PipelineError(Exception):
    """Base exception for all pipeline errors."""
    def __init__(self, message: str, stage_name: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.stage_name = stage_name


class InputValidationError(PipelineError):
    """Raised when an input image or parameter fails validation."""
    def __init__(self, message: str):
        super().__init__(message, stage_name="input_validation")


class StageExecutionError(PipelineError):
    """Raised when a specific pipeline stage encounters an unrecoverable failure."""
    def __init__(self, message: str, stage_name: str, original_exception: Optional[Exception] = None):
        super().__init__(f"Stage '{stage_name}' failed: {message}", stage_name=stage_name)
        self.original_exception = original_exception


class AdapterError(PipelineError):
    """Raised when an interface adapter fails to transform data contracts."""
    def __init__(self, message: str, adapter_name: str):
        super().__init__(f"Adapter '{adapter_name}' error: {message}", stage_name="adapter")
        self.adapter_name = adapter_name

