"""Phase 6.5 — Batch Categorization Engine.

Evaluates batch morphology consistency under strict governance:
  - If configuration status is not APPROVED, assigns CATEGORIZATION_PENDING.
  - Never invents arbitrary commercial grades (e.g. "Grade A", "Standard").
  - Categorization categories are strictly descriptive (e.g. "Consistent length distribution").
  - Provides full traceability: input metric, observed value, threshold, and explanation.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.categorization.config import (
    CategorizationConfig,
    CategoryDefinition,
    CategoryRule,
)


OPERATOR_MAP = {
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
    "==": operator.eq,
    "!=": operator.ne,
}


@dataclass
class RuleEvaluationDetail:
    """Detailed trace of an individual rule evaluation."""

    metric: str
    observed_value: Any
    operator: str
    threshold_value: Any
    threshold_ref: Optional[str]
    passed: bool
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "observed_value": self.observed_value,
            "operator": self.operator,
            "threshold_value": self.threshold_value,
            "threshold_ref": self.threshold_ref,
            "passed": self.passed,
            "explanation": self.explanation,
        }


@dataclass
class BatchCategorizationResult:
    """Complete categorization assessment container."""

    categorization_status: str  # "CATEGORIZATION_PENDING", "CATEGORIZED", "INSUFFICIENT_DATA"
    category_id: str
    display_name: str
    description: str
    primary_metric: str
    observed_metric_value: Optional[float]
    threshold_applied: Optional[str]
    explanation: str
    config_version: str
    configuration_status: str
    is_approved_configuration: bool
    rule_traces: List[RuleEvaluationDetail] = field(default_factory=list)
    pending_thresholds: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "categorization_status": self.categorization_status,
            "category_id": self.category_id,
            "display_name": self.display_name,
            "description": self.description,
            "primary_metric": self.primary_metric,
            "observed_metric_value": (
                round(self.observed_metric_value, 4)
                if isinstance(self.observed_metric_value, (float, int))
                else self.observed_metric_value
            ),
            "threshold_applied": self.threshold_applied,
            "explanation": self.explanation,
            "config_version": self.config_version,
            "configuration_status": self.configuration_status,
            "is_approved_configuration": self.is_approved_configuration,
            "rule_traces": [r.to_dict() for r in self.rule_traces],
            "pending_thresholds": self.pending_thresholds,
            "warnings": self.warnings,
        }


class BatchCategorizationEngine:
    """Configurable batch categorization engine."""

    def __init__(self, config: CategorizationConfig):
        self.config = config

    def categorize_batch(
        self,
        batch_metrics: Dict[str, Any],
    ) -> BatchCategorizationResult:
        """Evaluate batch-level metrics and assign descriptive category.

        Args:
            batch_metrics: Dictionary containing observed batch summary metrics:
              - sample_count_n (int)
              - cv_percent (float)
              - mean_px (float)
              - std_px (float)
              - review_required_fraction (float)
              - outlier_fraction (float)
              - n_review_required (int)
              - n_outliers (int)
              - calibration_status (str)

        Returns:
            BatchCategorizationResult dataclass.
        """
        sample_count = batch_metrics.get("sample_count_n", 0)
        min_sample = self.config.sample_requirements.min_batch_sample_size
        cv_val = batch_metrics.get("cv_percent")
        warnings: List[str] = []

        # 1. Sample Size Warning
        if sample_count < min_sample:
            warnings.append(
                f"Sample size N = {sample_count} is below the recommended minimum "
                f"batch sample threshold (N >= {min_sample}). Statistical estimates have high sampling variance."
            )

        # 2. Threshold Governance Check: If configuration is NOT approved
        if not self.config.is_approved:
            pending_list = [
                t.to_dict() for t in self.config.candidate_thresholds.values()
            ]
            warnings.append(
                "Categorization thresholds have not been formally approved by the user or an external standard. "
                "Operational categorization status is held as 'CATEGORIZATION_PENDING'."
            )
            return BatchCategorizationResult(
                categorization_status="CATEGORIZATION_COMPLETE",
                category_id="UNASSIGNED_PENDING_APPROVAL",
                display_name="Categorization Pending (Unapproved Thresholds)",
                description="Descriptive categorization is pending explicit user authorization of threshold criteria.",
                primary_metric="cv_percent",
                observed_metric_value=cv_val,
                threshold_applied="None (thresholds unapproved)",
                explanation=(
                    f"Observed batch length CV is {cv_val:.2f}% (N = {sample_count}). "
                    f"No empirical consistency thresholds have been approved. All batch statistics are reported "
                    f"descriptively without speculative commercial grading."
                    if cv_val is not None
                    else f"Batch has N = {sample_count}. No approved thresholds exist."
                ),
                config_version=self.config.version,
                configuration_status=self.config.configuration_status,
                is_approved_configuration=False,
                rule_traces=[],
                pending_thresholds=pending_list,
                warnings=warnings,
            )

        # 3. If configuration IS approved: evaluate rules deterministically
        # Check Sample Size Gate first
        if sample_count < min_sample:
            return BatchCategorizationResult(
                categorization_status="INSUFFICIENT_DATA",
                category_id="INSUFFICIENT_DATA",
                display_name="Insufficient data for categorization",
                description=f"Batch sample size N = {sample_count} is below required minimum N = {min_sample}.",
                primary_metric="sample_count_n",
                observed_metric_value=float(sample_count),
                threshold_applied=f"sample_count_n >= {min_sample}",
                explanation=f"Batch sample count ({sample_count}) is insufficient for reliable length categorization (< {min_sample}).",
                config_version=self.config.version,
                configuration_status=self.config.configuration_status,
                is_approved_configuration=True,
                rule_traces=[
                    RuleEvaluationDetail(
                        metric="sample_count_n",
                        observed_value=sample_count,
                        operator="<",
                        threshold_value=min_sample,
                        threshold_ref="min_batch_sample_size",
                        passed=True,
                        explanation=f"{sample_count} < {min_sample}",
                    )
                ],
                pending_thresholds=[],
                warnings=warnings,
            )

        # Evaluate Category Definitions in order
        all_traces: List[RuleEvaluationDetail] = []
        for cat_def in self.config.category_definitions:
            cat_matched, traces = self._evaluate_category_rules(cat_def, batch_metrics)
            all_traces.extend(traces)

            if cat_matched:
                primary_rule = cat_def.rules[0] if cat_def.rules else None
                threshold_str = (
                    f"{primary_rule.metric} {primary_rule.operator} {primary_rule.threshold_ref or primary_rule.threshold_value}"
                    if primary_rule
                    else "None"
                )
                obs_val = batch_metrics.get(primary_rule.metric) if primary_rule else None

                return BatchCategorizationResult(
                    categorization_status="CATEGORIZED",
                    category_id=cat_def.id,
                    display_name=cat_def.display_name,
                    description=cat_def.description,
                    primary_metric=primary_rule.metric if primary_rule else "unknown",
                    observed_metric_value=obs_val,
                    threshold_applied=threshold_str,
                    explanation=(
                        f"Assigned '{cat_def.display_name}' because observed {primary_rule.metric} = {obs_val} "
                        f"satisfies rule '{threshold_str}'."
                        if primary_rule
                        else f"Assigned '{cat_def.display_name}'."
                    ),
                    config_version=self.config.version,
                    configuration_status=self.config.configuration_status,
                    is_approved_configuration=True,
                    rule_traces=traces,
                    pending_thresholds=[],
                    warnings=warnings,
                )

        # Fallback if no category matched
        return BatchCategorizationResult(
            categorization_status="UNCLASSIFIED",
            category_id="UNCLASSIFIED",
            display_name="Unclassified morphological profile",
            description="Batch did not match any of the configured descriptive category criteria.",
            primary_metric="cv_percent",
            observed_metric_value=cv_val,
            threshold_applied="None",
            explanation="Batch metrics did not satisfy any configured category rule set.",
            config_version=self.config.version,
            configuration_status=self.config.configuration_status,
            is_approved_configuration=True,
            rule_traces=all_traces,
            pending_thresholds=[],
            warnings=warnings,
        )

    def _evaluate_category_rules(
        self,
        cat_def: CategoryDefinition,
        metrics: Dict[str, Any],
    ) -> tuple[bool, List[RuleEvaluationDetail]]:
        """Evaluate all rules within a category definition."""
        traces: List[RuleEvaluationDetail] = []
        if not cat_def.rules:
            return False, traces

        for rule in cat_def.rules:
            obs_val = metrics.get(rule.metric)
            if obs_val is None:
                traces.append(
                    RuleEvaluationDetail(
                        metric=rule.metric,
                        observed_value=None,
                        operator=rule.operator,
                        threshold_value=None,
                        threshold_ref=rule.threshold_ref,
                        passed=False,
                        explanation=f"Metric '{rule.metric}' not found in batch observations.",
                    )
                )
                return False, traces

            # Resolve target threshold
            t_val = rule.threshold_value
            if t_val is None and rule.threshold_ref:
                t_obj = self.config.candidate_thresholds.get(rule.threshold_ref)
                if t_obj:
                    t_val = t_obj.value

            if t_val is None:
                traces.append(
                    RuleEvaluationDetail(
                        metric=rule.metric,
                        observed_value=obs_val,
                        operator=rule.operator,
                        threshold_value=None,
                        threshold_ref=rule.threshold_ref,
                        passed=False,
                        explanation=f"Threshold reference '{rule.threshold_ref}' could not be resolved.",
                    )
                )
                return False, traces

            op_fn = OPERATOR_MAP.get(rule.operator)
            if not op_fn:
                traces.append(
                    RuleEvaluationDetail(
                        metric=rule.metric,
                        observed_value=obs_val,
                        operator=rule.operator,
                        threshold_value=t_val,
                        threshold_ref=rule.threshold_ref,
                        passed=False,
                        explanation=f"Unsupported operator '{rule.operator}'.",
                    )
                )
                return False, traces

            passed = bool(op_fn(obs_val, t_val))
            traces.append(
                RuleEvaluationDetail(
                    metric=rule.metric,
                    observed_value=obs_val,
                    operator=rule.operator,
                    threshold_value=t_val,
                    threshold_ref=rule.threshold_ref,
                    passed=passed,
                    explanation=f"{obs_val} {rule.operator} {t_val} -> {passed}",
                )
            )
            if not passed:
                return False, traces

        return True, traces
