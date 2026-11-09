"""Metrological validation metrics engine for DhanyaDrishti AI (Phase 6.4).

Computes rigorous grain-level measurement accuracy metrics and confidence intervals
benchmarking automated vision measurements against manual digital vernier caliper ground truth:
  - Grain-level Mean Absolute Error (MAE)
  - Grain-level Median Absolute Error
  - Grain-level Root Mean Square Error (RMSE)
  - Grain-level Mean Signed Error (Systematic Bias: automated - mean manual)
  - Sample Standard Deviation of Grain Signed Errors (Bessel-corrected, ddof=1, df = K - 1)
  - 95% Confidence Interval on Bias (Student's t-distribution on K independent grains)
  - Replicate-level manual measurement variability reported separately (degrees-of-freedom pooled)
  - Error distribution quantiles and provisional target evaluation
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import stats


PROVISIONAL_MAE_TARGET_MM = 0.35
RECOMMENDED_MIN_SAMPLE_SIZE = 30
MANDATORY_PROVISIONAL_TARGET_DISCLAIMER = (
    "The 0.35 mm MAE target is explicitly provisional. Meeting this numerical target "
    "does not independently establish certified metrological accuracy, which requires "
    "verified optical resolution, known imaging distortion bounds, and certified physical calibration."
)


@dataclass
class PairedObservation:
    """A single paired measurement between automated vision and manual caliper ground truth."""

    image_id: str
    grain_id: str
    automated_mm: float
    manual_mm: float
    dimension: str = "length"             # "length" or "width"
    replicate_index: int = 1
    operator: Optional[str] = None
    caliper_id: Optional[str] = None
    notes: Optional[str] = None
    error_mm: float = field(init=False)

    def __post_init__(self):
        if not math.isfinite(self.automated_mm) or self.automated_mm <= 0:
            raise ValueError(f"automated_mm must be a positive finite float, got {self.automated_mm}")
        if not math.isfinite(self.manual_mm) or self.manual_mm <= 0:
            raise ValueError(f"manual_mm must be a positive finite float, got {self.manual_mm}")
        self.error_mm = float(self.automated_mm - self.manual_mm)


@dataclass
class MetrologicalMetrics:
    """Comprehensive metrological validation metrics calculated on independent grains."""

    dimension: str                        # "length" or "width"
    n_pairs: int                          # Total raw paired observations (including replicates)
    n_unique_grains: int                  # Number of distinct physical grains (K)
    n_replicates: int                     # Number of duplicate/replicate observations (n_pairs - K)
    mae_mm: float                         # Grain-level Mean Absolute Error
    median_ae_mm: float                   # Grain-level Median Absolute Error
    rmse_mm: float                        # Grain-level Root Mean Square Error
    mean_signed_error_mm: float           # Grain-level Systematic bias (automated - mean manual)
    std_signed_error_mm: Optional[float]  # Sample standard deviation across grains (ddof=1, df = K - 1)
    ci_95_lower_mm: Optional[float]       # Student's t 95% CI lower bound on grain bias
    ci_95_upper_mm: Optional[float]       # Student's t 95% CI upper bound on grain bias
    ci_method: str
    provisional_target_met: bool          # MAE <= 0.35 mm
    provisional_target_threshold_mm: float
    provisional_target_disclaimer: str
    error_quantiles: Dict[str, float]     # min, p25, median, p75, max, iqr on grain errors
    replicate_variability_mm: Optional[Dict[str, Any]] = None  # Separate replicate-level summary
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to a JSON-safe dictionary."""
        return {
            "dimension": self.dimension,
            "sample_counts": {
                "n_pairs": self.n_pairs,
                "n_unique_grains": self.n_unique_grains,
                "n_replicates": self.n_replicates,
            },
            "error_metrics_mm": {
                "mae": round(self.mae_mm, 4),
                "median_ae": round(self.median_ae_mm, 4),
                "rmse": round(self.rmse_mm, 4),
                "mean_signed_error_bias": round(self.mean_signed_error_mm, 4),
                "std_signed_error": (
                    round(self.std_signed_error_mm, 4)
                    if self.std_signed_error_mm is not None
                    else None
                ),
                "ci_95": {
                    "lower": (
                        round(self.ci_95_lower_mm, 4)
                        if self.ci_95_lower_mm is not None
                        else None
                    ),
                    "upper": (
                        round(self.ci_95_upper_mm, 4)
                        if self.ci_95_upper_mm is not None
                        else None
                    ),
                    "method": self.ci_method,
                },
            },
            "error_distribution_mm": {
                k: round(v, 4) for k, v in self.error_quantiles.items()
            },
            "replicate_variability": self.replicate_variability_mm,
            "provisional_benchmark": {
                "target_threshold_mm": self.provisional_target_threshold_mm,
                "target_met": self.provisional_target_met,
                "disclaimer": self.provisional_target_disclaimer,
            },
            "warnings": self.warnings,
        }


def compute_metrological_metrics(
    pairs: List[PairedObservation],
    dimension: str = "length",
    provisional_target_mm: float = PROVISIONAL_MAE_TARGET_MM,
    alpha: float = 0.05,
) -> MetrologicalMetrics:
    """Calculate metrological validation metrics from a list of PairedObservation objects.

    Primary accuracy metrics and confidence intervals are computed at the grain level
    (aggregating replicates per grain into an unbiased mean manual ground truth),
    ensuring that repeated measurements from the same grain are not treated as independent
    observations. Replicate-level variability is reported separately.

    Args:
        pairs: List of PairedObservation instances.
        dimension: "length" or "width".
        provisional_target_mm: Threshold for provisional validation target (default: 0.35 mm).
        alpha: Significance level for two-sided confidence interval (default: 0.05 for 95% CI).

    Returns:
        MetrologicalMetrics dataclass.

    Raises:
        ValueError: If pairs is empty or contains inconsistent dimensions.
    """
    if not pairs:
        raise ValueError("Cannot compute metrological metrics on an empty list of paired observations.")

    # Filter to requested dimension
    dim_pairs = [p for p in pairs if p.dimension == dimension]
    if not dim_pairs:
        raise ValueError(f"No paired observations found matching dimension='{dimension}'.")

    warnings: List[str] = []
    n_raw = len(dim_pairs)

    # 1. Group observations by unique grain (image_id, grain_id)
    # This prevents pseudoreplication and supports unequal replicate counts.
    grain_groups: Dict[Tuple[str, str], List[PairedObservation]] = defaultdict(list)
    for p in dim_pairs:
        grain_groups[(p.image_id, p.grain_id)].append(p)

    k_grains = len(grain_groups)
    n_excess_replicates = n_raw - k_grains

    if k_grains < RECOMMENDED_MIN_SAMPLE_SIZE:
        warnings.append(
            f"Unique grain count K = {k_grains} is below the recommended minimum threshold of "
            f"{RECOMMENDED_MIN_SAMPLE_SIZE} for formal metrological validation."
        )

    # 2. Compute grain-level error summaries and collect replicate statistics
    grain_errors = []
    grain_abs_errors = []
    sum_df_rep = 0
    sum_ss_rep = 0.0
    grains_with_reps = 0

    for (img_id, g_id), obs_list in grain_groups.items():
        # Automated measurement is constant for this grain
        auto_val = obs_list[0].automated_mm
        manual_vals = [o.manual_mm for o in obs_list]
        n_k = len(manual_vals)

        # Grain-level manual truth is the mean of replicates
        mean_manual = float(np.mean(manual_vals))
        grain_err = float(auto_val - mean_manual)
        grain_errors.append(grain_err)
        grain_abs_errors.append(abs(grain_err))

        # Within-grain replicate variance (if replicate count > 1)
        if n_k > 1:
            grains_with_reps += 1
            df_k = n_k - 1
            var_k = float(np.var(manual_vals, ddof=1))
            sum_df_rep += df_k
            sum_ss_rep += df_k * var_k

    errors = np.array(grain_errors, dtype=np.float64)
    abs_errors = np.array(grain_abs_errors, dtype=np.float64)

    # Replicate variability summary
    if n_excess_replicates > 0:
        pooled_rep_std = float(math.sqrt(sum_ss_rep / sum_df_rep)) if sum_df_rep > 0 else None
        replicate_summary: Optional[Dict[str, Any]] = {
            "n_replicate_records": n_raw,
            "n_unique_grains": k_grains,
            "n_excess_replicates": n_excess_replicates,
            "grains_with_multiple_replicates": grains_with_reps,
            "pooled_repeatability_std_mm": round(pooled_rep_std, 4) if pooled_rep_std is not None else None,
            "repeatability_degrees_of_freedom": sum_df_rep,
        }
        warnings.append(
            f"Dataset contains {n_excess_replicates} replicate measurement(s) across {grains_with_reps} grain(s). "
            f"Primary accuracy metrics are evaluated at the grain level (K = {k_grains}), with "
            f"degrees-of-freedom-weighted repeatability standard deviation reported separately."
        )
    else:
        replicate_summary = None

    # 3. Primary Grain-Level Metrics
    mae = float(np.mean(abs_errors))
    median_ae = float(np.median(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mean_signed_error = float(np.mean(errors))

    # Grain-level Standard deviation and Student's t Confidence Interval (df = K - 1)
    if k_grains >= 2:
        std_signed_error = float(np.std(errors, ddof=1))
        df = k_grains - 1
        se = std_signed_error / math.sqrt(k_grains)
        t_crit = float(stats.t.ppf(1.0 - (alpha / 2.0), df=df))
        ci_lower = float(mean_signed_error - t_crit * se)
        ci_upper = float(mean_signed_error + t_crit * se)
        ci_method = f"Student's t-distribution on independent grain means (K = {k_grains}, df = {df}, alpha = {alpha})"
    else:
        std_signed_error = None
        ci_lower = None
        ci_upper = None
        ci_method = f"Insufficient sample size for inferential variance (K = {k_grains} < 2)"
        warnings.append("Sample standard deviation and confidence intervals require K >= 2 unique grains.")

    # Quantiles of grain signed errors
    q25, q50, q75 = np.percentile(errors, [25, 50, 75])
    error_quantiles = {
        "min": float(np.min(errors)),
        "p25": float(q25),
        "median": float(q50),
        "p75": float(q75),
        "max": float(np.max(errors)),
        "iqr": float(q75 - q25),
    }

    provisional_met = bool(mae <= provisional_target_mm)

    return MetrologicalMetrics(
        dimension=dimension,
        n_pairs=n_raw,
        n_unique_grains=k_grains,
        n_replicates=n_excess_replicates,
        mae_mm=mae,
        median_ae_mm=median_ae,
        rmse_mm=rmse,
        mean_signed_error_mm=mean_signed_error,
        std_signed_error_mm=std_signed_error,
        ci_95_lower_mm=ci_lower,
        ci_95_upper_mm=ci_upper,
        ci_method=ci_method,
        provisional_target_met=provisional_met,
        provisional_target_threshold_mm=provisional_target_mm,
        provisional_target_disclaimer=MANDATORY_PROVISIONAL_TARGET_DISCLAIMER,
        error_quantiles=error_quantiles,
        replicate_variability_mm=replicate_summary,
        warnings=warnings,
    )
