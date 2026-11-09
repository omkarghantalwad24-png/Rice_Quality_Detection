"""Phase 6.5 — Batch Categorization Engine Package."""

from src.categorization.config import (
    MANDATORY_DISCLAIMER,
    CandidateThreshold,
    CategorizationConfig,
    CategoryDefinition,
    CategoryRule,
    ExportSettings,
    SampleRequirements,
    load_categorization_config,
)
from src.categorization.categorizer import (
    BatchCategorizationEngine,
    BatchCategorizationResult,
    RuleEvaluationDetail,
)

__all__ = [
    "MANDATORY_DISCLAIMER",
    "CandidateThreshold",
    "CategorizationConfig",
    "CategoryDefinition",
    "CategoryRule",
    "ExportSettings",
    "SampleRequirements",
    "load_categorization_config",
    "BatchCategorizationEngine",
    "BatchCategorizationResult",
    "RuleEvaluationDetail",
]
