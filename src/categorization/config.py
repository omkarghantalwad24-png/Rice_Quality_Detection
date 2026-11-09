"""Phase 6.5 — Centralized Categorization Configuration Schema & Loader.

Manages descriptive category definitions, candidate threshold specifications,
sample size policies, and export locations. Enforces strict governance:
unapproved thresholds remain in PENDING_APPROVAL status.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import yaml


MANDATORY_DISCLAIMER = (
    "This system reports image-derived morphological measurements and within-batch consistency. "
    "It does not provide certified commercial rice grades or determine moisture, aroma, "
    "cooking quality, nutritional value or chemical safety."
)


@dataclass
class CandidateThreshold:
    """Documented threshold candidate with explicit approval tracking."""

    key: str
    name: str
    metric: str
    value: float
    operator: str
    unit: str
    status: str  # "PROPOSED_UNAPPROVED", "APPROVED", "REJECTED"
    source: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "metric": self.metric,
            "value": self.value,
            "operator": self.operator,
            "unit": self.unit,
            "status": self.status,
            "source": self.source,
        }


@dataclass
class CategoryRule:
    """Atomic rule condition mapping an observed metric against a threshold."""

    metric: str
    operator: str  # "<=", ">=", "<", ">", "==", "!="
    threshold_ref: Optional[str] = None
    threshold_value: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "operator": self.operator,
            "threshold_ref": self.threshold_ref,
            "threshold_value": self.threshold_value,
        }


@dataclass
class CategoryDefinition:
    """Descriptive category specification."""

    id: str
    display_name: str
    description: str
    rules: List[CategoryRule] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "description": self.description,
            "rules": [r.to_dict() for r in self.rules],
        }


@dataclass
class SampleRequirements:
    """Batch sample requirements for evaluation."""

    min_batch_sample_size: int = 30
    require_valid_calibration_for_physical_units: bool = True
    allow_pixel_only_categorization: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_batch_sample_size": self.min_batch_sample_size,
            "require_valid_calibration_for_physical_units": self.require_valid_calibration_for_physical_units,
            "allow_pixel_only_categorization": self.allow_pixel_only_categorization,
        }


@dataclass
class ExportSettings:
    """File and directory paths for exported artifacts."""

    output_dir: str = "artifacts/phase6/m6_5_outputs"
    reports_dir: str = "artifacts/phase6/reports"
    batch_summary_csv: str = "m6_5_batch_summary.csv"
    individual_grain_csv: str = "m6_5_individual_grain_analysis.csv"
    grain_review_flags_csv: str = "m6_5_grain_review_flags.csv"
    category_assignment_csv: str = "m6_5_category_assignment.csv"
    batch_analysis_json: str = "m6_5_batch_analysis.json"
    batch_report_md: str = "m6_5_batch_analysis_report.md"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "reports_dir": self.reports_dir,
            "batch_summary_csv": self.batch_summary_csv,
            "individual_grain_csv": self.individual_grain_csv,
            "grain_review_flags_csv": self.grain_review_flags_csv,
            "category_assignment_csv": self.category_assignment_csv,
            "batch_analysis_json": self.batch_analysis_json,
            "batch_report_md": self.batch_report_md,
        }


@dataclass
class CategorizationConfig:
    """Master configuration container for Phase 6.5."""

    version: str = "1.0.0"
    milestone: str = "6.5"
    configuration_status: str = "PENDING_APPROVAL"  # "PENDING_APPROVAL" or "APPROVED"
    sample_requirements: SampleRequirements = field(default_factory=SampleRequirements)
    candidate_thresholds: Dict[str, CandidateThreshold] = field(default_factory=dict)
    category_definitions: List[CategoryDefinition] = field(default_factory=list)
    export_settings: ExportSettings = field(default_factory=ExportSettings)
    mandatory_disclaimer: str = MANDATORY_DISCLAIMER

    @property
    def is_approved(self) -> bool:
        """Returns True only when the configuration status is explicitly APPROVED."""
        return self.configuration_status == "APPROVED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "milestone": self.milestone,
            "configuration_status": self.configuration_status,
            "is_approved": self.is_approved,
            "sample_requirements": self.sample_requirements.to_dict(),
            "candidate_thresholds": {k: v.to_dict() for k, v in self.candidate_thresholds.items()},
            "category_definitions": [c.to_dict() for c in self.category_definitions],
            "export_settings": self.export_settings.to_dict(),
            "mandatory_disclaimer": self.mandatory_disclaimer,
        }


def load_categorization_config(config_path: Optional[pathlib.Path | str] = None) -> CategorizationConfig:
    """Load and parse the Phase 6.5 categorization YAML configuration.

    If path is None or file not found, returns a safe default configuration
    with status PENDING_APPROVAL.
    """
    if config_path is None:
        # Check standard default paths
        candidates = [
            pathlib.Path("configs/phase6_5_categorization_config.yaml"),
            pathlib.Path("d:/GrainIQ/configs/phase6_5_categorization_config.yaml"),
            pathlib.Path("E:/Grain_quality/configs/phase6_5_categorization_config.yaml"),
        ]
        for c in candidates:
            if c.exists():
                config_path = c
                break

    if config_path is None or not pathlib.Path(config_path).exists():
        return _build_default_config()

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception:
        return _build_default_config()

    version = str(raw.get("version", "1.0.0"))
    milestone = str(raw.get("milestone", "6.5"))
    status = str(raw.get("configuration_status", "PENDING_APPROVAL")).strip()

    # Parse sample requirements
    req_raw = raw.get("sample_requirements", {})
    sample_req = SampleRequirements(
        min_batch_sample_size=int(req_raw.get("min_batch_sample_size", 30)),
        require_valid_calibration_for_physical_units=bool(
            req_raw.get("require_valid_calibration_for_physical_units", True)
        ),
        allow_pixel_only_categorization=bool(req_raw.get("allow_pixel_only_categorization", True)),
    )

    # Parse candidate thresholds
    thresholds: Dict[str, CandidateThreshold] = {}
    for key, t_data in raw.get("candidate_thresholds", {}).items():
        thresholds[key] = CandidateThreshold(
            key=key,
            name=str(t_data.get("name", key)),
            metric=str(t_data.get("metric", "")),
            value=float(t_data.get("value", 0.0)),
            operator=str(t_data.get("operator", "<=")),
            unit=str(t_data.get("unit", "")),
            status=str(t_data.get("status", "PROPOSED_UNAPPROVED")),
            source=str(t_data.get("source", "")),
        )

    # Parse category definitions
    categories: List[CategoryDefinition] = []
    for cat_data in raw.get("category_definitions", []):
        rules: List[CategoryRule] = []
        for r_data in cat_data.get("required_rules", []):
            rules.append(
                CategoryRule(
                    metric=str(r_data.get("metric", "")),
                    operator=str(r_data.get("operator", "==")),
                    threshold_ref=r_data.get("threshold_ref"),
                    threshold_value=(
                        float(r_data["threshold_value"]) if "threshold_value" in r_data else None
                    ),
                )
            )
        categories.append(
            CategoryDefinition(
                id=str(cat_data.get("id", "")),
                display_name=str(cat_data.get("display_name", "")),
                description=str(cat_data.get("description", "")),
                rules=rules,
            )
        )

    # Parse export settings
    exp_raw = raw.get("export_settings", {})
    export_settings = ExportSettings(
        output_dir=str(exp_raw.get("output_dir", "artifacts/phase6/m6_5_outputs")),
        reports_dir=str(exp_raw.get("reports_dir", "artifacts/phase6/reports")),
        batch_summary_csv=str(exp_raw.get("batch_summary_csv", "m6_5_batch_summary.csv")),
        individual_grain_csv=str(exp_raw.get("individual_grain_csv", "m6_5_individual_grain_analysis.csv")),
        grain_review_flags_csv=str(exp_raw.get("grain_review_flags_csv", "m6_5_grain_review_flags.csv")),
        category_assignment_csv=str(exp_raw.get("category_assignment_csv", "m6_5_category_assignment.csv")),
        batch_analysis_json=str(exp_raw.get("batch_analysis_json", "m6_5_batch_analysis.json")),
        batch_report_md=str(exp_raw.get("batch_report_md", "m6_5_batch_analysis_report.md")),
    )

    disclaimer = str(raw.get("mandatory_disclaimer", MANDATORY_DISCLAIMER)).strip()

    return CategorizationConfig(
        version=version,
        milestone=milestone,
        configuration_status=status,
        sample_requirements=sample_req,
        candidate_thresholds=thresholds,
        category_definitions=categories,
        export_settings=export_settings,
        mandatory_disclaimer=disclaimer,
    )


def _build_default_config() -> CategorizationConfig:
    """Safe fallback configuration with unapproved status."""
    return CategorizationConfig(
        version="1.0.0",
        milestone="6.5",
        configuration_status="PENDING_APPROVAL",
        sample_requirements=SampleRequirements(),
        candidate_thresholds={},
        category_definitions=[],
        export_settings=ExportSettings(),
        mandatory_disclaimer=MANDATORY_DISCLAIMER,
    )
