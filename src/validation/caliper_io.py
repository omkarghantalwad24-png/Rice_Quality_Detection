"""Manual digital vernier caliper CSV ingestion and schema validation service.

Strictly validates input data protocol for Phase 6.4:
  - Enforces required columns: image_id, grain_id, manual_length_mm, manual_width_mm.
  - Accepts recommended metadata: caliper_id, caliper_resolution_mm, measurement_operator,
    measurement_replicate, measurement_date, measurement_notes.
  - Validates positive finite dimensions, flags invalid/null values, and checks length >= width.
  - Preserves repeated/replicate measurements and quantifies intra-grain repeatability.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "image_id",
    "grain_id",
    "manual_length_mm",
    "manual_width_mm",
]

RECOMMENDED_COLUMNS = [
    "caliper_id",
    "caliper_resolution_mm",
    "measurement_operator",
    "measurement_replicate",
    "measurement_date",
    "measurement_notes",
]


@dataclass
class CaliperDataset:
    """Validated manual caliper ground-truth dataset container."""

    df: pd.DataFrame
    total_records: int
    unique_grains: int
    unique_images: int
    replicate_records: int
    repeatability_std_length_mm: Optional[float]
    repeatability_std_width_mm: Optional[float]
    validation_issues: List[str] = field(default_factory=list)
    is_valid: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert dataset summary to a JSON-safe dictionary."""
        return {
            "is_valid": self.is_valid,
            "total_records": self.total_records,
            "unique_grains": self.unique_grains,
            "unique_images": self.unique_images,
            "replicate_records": self.replicate_records,
            "repeatability_std_length_mm": (
                round(self.repeatability_std_length_mm, 4)
                if self.repeatability_std_length_mm is not None
                else None
            ),
            "repeatability_std_width_mm": (
                round(self.repeatability_std_width_mm, 4)
                if self.repeatability_std_width_mm is not None
                else None
            ),
            "validation_issues": self.validation_issues,
        }


def load_and_validate_caliper_csv(csv_path: pathlib.Path | str) -> CaliperDataset:
    """Load and strictly validate a manual caliper measurements CSV.

    Args:
        csv_path: Path to CSV file.

    Returns:
        CaliperDataset dataclass.

    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If file is empty or cannot be read.
    """
    path = pathlib.Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Caliper measurement CSV not found: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return CaliperDataset(
            df=pd.DataFrame(),
            total_records=0,
            unique_grains=0,
            unique_images=0,
            replicate_records=0,
            repeatability_std_length_mm=None,
            repeatability_std_width_mm=None,
            validation_issues=["Caliper CSV file is empty."],
            is_valid=False,
        )
    except Exception as e:
        raise ValueError(f"Failed to parse caliper CSV: {e}") from e

    if len(df) == 0:
        return CaliperDataset(
            df=df,
            total_records=0,
            unique_grains=0,
            unique_images=0,
            replicate_records=0,
            repeatability_std_length_mm=None,
            repeatability_std_width_mm=None,
            validation_issues=["Caliper CSV file is empty."],
            is_valid=False,
        )

    issues: List[str] = []

    # 1. Schema Check
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        return CaliperDataset(
            df=df,
            total_records=len(df),
            unique_grains=0,
            unique_images=0,
            replicate_records=0,
            repeatability_std_length_mm=None,
            repeatability_std_width_mm=None,
            validation_issues=[f"Missing mandatory column(s): {', '.join(missing_cols)}"],
            is_valid=False,
        )

    # 2. Type & Value Validation
    clean_rows = []
    for idx, row in df.iterrows():
        row_id = f"Row {idx + 1}"
        img_id = str(row["image_id"]).strip()
        grain_id = str(row["grain_id"]).strip()

        if not img_id or img_id.lower() == "nan":
            issues.append(f"{row_id}: Missing or empty image_id.")
            continue
        if not grain_id or grain_id.lower() == "nan":
            issues.append(f"{row_id}: Missing or empty grain_id.")
            continue

        try:
            length_mm = float(row["manual_length_mm"])
            width_mm = float(row["manual_width_mm"])
        except (ValueError, TypeError):
            issues.append(f"{row_id} ({img_id}:{grain_id}): Non-numeric length or width values.")
            continue

        if not (np.isfinite(length_mm) and length_mm > 0):
            issues.append(f"{row_id} ({img_id}:{grain_id}): Invalid manual_length_mm={length_mm} (must be > 0).")
            continue
        if not (np.isfinite(width_mm) and width_mm > 0):
            issues.append(f"{row_id} ({img_id}:{grain_id}): Invalid manual_width_mm={width_mm} (must be > 0).")
            continue

        if width_mm > length_mm:
            issues.append(
                f"{row_id} ({img_id}:{grain_id}): manual_width_mm ({width_mm:.2f}) > manual_length_mm ({length_mm:.2f}). "
                f"Dimensions may be inverted."
            )

        clean_row = {
            "image_id": img_id,
            "grain_id": grain_id,
            "manual_length_mm": length_mm,
            "manual_width_mm": width_mm,
        }

        # Transfer optional columns
        for col in RECOMMENDED_COLUMNS:
            clean_row[col] = row[col] if col in df.columns else None

        clean_rows.append(clean_row)

    if not clean_rows:
        return CaliperDataset(
            df=pd.DataFrame(),
            total_records=0,
            unique_grains=0,
            unique_images=0,
            replicate_records=0,
            repeatability_std_length_mm=None,
            repeatability_std_width_mm=None,
            validation_issues=issues or ["No valid measurement records found."],
            is_valid=False,
        )

    valid_df = pd.DataFrame(clean_rows)

    # 3. Replicate Analysis: Degrees-of-Freedom Weighted Pooled Repeatability
    grouped = valid_df.groupby(["image_id", "grain_id"])
    n_unique_grains = len(grouped)
    total_records = len(valid_df)
    n_replicates = total_records - n_unique_grains

    sum_df_len = 0
    sum_ss_len = 0.0
    sum_df_wid = 0
    sum_ss_wid = 0.0

    for (_, _), group in grouped:
        n_k = len(group)
        if n_k > 1:
            df_k = n_k - 1

            # Length repeatability variance
            vals_len = group["manual_length_mm"].to_numpy(dtype=np.float64)
            s_len = float(np.std(vals_len, ddof=1))
            if np.isfinite(s_len):
                sum_df_len += df_k
                sum_ss_len += df_k * (s_len ** 2)

            # Width repeatability variance
            vals_wid = group["manual_width_mm"].to_numpy(dtype=np.float64)
            s_wid = float(np.std(vals_wid, ddof=1))
            if np.isfinite(s_wid):
                sum_df_wid += df_k
                sum_ss_wid += df_k * (s_wid ** 2)

    pooled_std_len = float(np.sqrt(sum_ss_len / sum_df_len)) if sum_df_len > 0 else None
    pooled_std_wid = float(np.sqrt(sum_ss_wid / sum_df_wid)) if sum_df_wid > 0 else None

    # Overall dataset validity: valid if required columns are present and clean records exist
    is_valid = len(valid_df) > 0 and len([i for i in issues if "Missing mandatory" in i]) == 0

    return CaliperDataset(
        df=valid_df,
        total_records=total_records,
        unique_grains=n_unique_grains,
        unique_images=len(valid_df["image_id"].unique()),
        replicate_records=n_replicates,
        repeatability_std_length_mm=pooled_std_len,
        repeatability_std_width_mm=pooled_std_wid,
        validation_issues=issues,
        is_valid=is_valid,
    )
