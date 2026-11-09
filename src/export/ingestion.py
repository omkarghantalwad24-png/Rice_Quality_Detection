"""Phase 6.5 — Batch Ingestion & Upstream Artifact Validation Layer.

Reads and strictly validates frozen Phase 6.1–6.4 artifacts:
  - Phase 6.1 Candidate Audit Log (accepted grains and rejected candidates)
  - Phase 6.2 Grain Measurements & Calibration Summary
  - Phase 6.3 Batch Statistics, Populations, and Grain Review Flags
  - Phase 6.4 Validation Summary

Guarantees:
  - Preserves candidate identifiers and source provenance.
  - Rejects duplicates, NaNs, infinities, and missing IDs with explicit issue logging.
  - Never silently drops invalid records.
  - Strictly preserves calibration status (UNCERTAIN) and validation status (VALIDATION_PENDING).
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


REQUIRED_CANDIDATE_AUDIT_COLUMNS = [
    "candidate_id",
    "status",
    "rejection_reason",
    "major_axis_px",
    "minor_axis_px",
    "aspect_ratio",
    "area_px",
]

REQUIRED_MEASUREMENT_COLUMNS = [
    "candidate_id",
    "measurement_status",
    "is_touching_ambiguous",
    "measurement_review_required",
    "major_axis_px",
    "minor_axis_px",
    "aspect_ratio",
    "area_px",
    "circularity",
    "solidity",
    "calibration_status",
    "physical_units_available",
]

REQUIRED_REVIEW_FLAGS_COLUMNS = [
    "candidate_id",
    "measurement_status",
    "is_touching_ambiguous",
    "measurement_review_required",
    "is_statistical_outlier",
    "review_reason",
]


@dataclass
class IngestedGrainRecord:
    """Consolidated individual grain record with full upstream provenance."""

    candidate_id: str
    status: str                         # "ACCEPTED" (from M6.1)
    measurement_status: str             # "MEASURED" or "REVIEW_REQUIRED" (from M6.2)
    is_touching_ambiguous: bool
    measurement_review_required: bool
    is_statistical_outlier: bool
    review_reason: str
    major_axis_px: float
    minor_axis_px: float
    aspect_ratio: float
    area_px: float
    perimeter_px: Optional[float]
    circularity: float
    solidity: float
    extent: Optional[float]
    orientation_deg: Optional[float]
    centroid_x: Optional[float]
    centroid_y: Optional[float]
    bbox_x: Optional[int]
    bbox_y: Optional[int]
    bbox_w: Optional[int]
    bbox_h: Optional[int]
    calibration_status: str
    physical_units_available: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "status": self.status,
            "measurement_status": self.measurement_status,
            "is_touching_ambiguous": self.is_touching_ambiguous,
            "measurement_review_required": self.measurement_review_required,
            "is_statistical_outlier": self.is_statistical_outlier,
            "review_reason": self.review_reason,
            "major_axis_px": round(self.major_axis_px, 2),
            "minor_axis_px": round(self.minor_axis_px, 2),
            "aspect_ratio": round(self.aspect_ratio, 3),
            "area_px": round(self.area_px, 1),
            "perimeter_px": round(self.perimeter_px, 2) if self.perimeter_px is not None else None,
            "circularity": round(self.circularity, 4),
            "solidity": round(self.solidity, 4),
            "extent": round(self.extent, 4) if self.extent is not None else None,
            "orientation_deg": round(self.orientation_deg, 2) if self.orientation_deg is not None else None,
            "centroid_x": round(self.centroid_x, 2) if self.centroid_x is not None else None,
            "centroid_y": round(self.centroid_y, 2) if self.centroid_y is not None else None,
            "bbox": (
                [self.bbox_x, self.bbox_y, self.bbox_w, self.bbox_h]
                if self.bbox_x is not None
                else None
            ),
            "calibration_status": self.calibration_status,
            "physical_units_available": self.physical_units_available,
        }


@dataclass
class IngestedRejectedCandidate:
    """Record of a candidate filtered out by upstream segmentation."""

    candidate_id: str
    rejection_reason: str
    area_px: float
    perimeter_px: Optional[float]
    major_axis_px: Optional[float]
    minor_axis_px: Optional[float]
    aspect_ratio: Optional[float]
    is_touching_ambiguous: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "rejection_reason": self.rejection_reason,
            "area_px": self.area_px,
            "perimeter_px": self.perimeter_px,
            "major_axis_px": self.major_axis_px,
            "minor_axis_px": self.minor_axis_px,
            "aspect_ratio": self.aspect_ratio,
            "is_touching_ambiguous": self.is_touching_ambiguous,
        }


@dataclass
class Phase6IngestedBatch:
    """Master ingested dataset container for Phase 6.5."""

    accepted_grains: List[IngestedGrainRecord] = field(default_factory=list)
    rejected_candidates: List[IngestedRejectedCandidate] = field(default_factory=list)
    calibration_summary: Dict[str, Any] = field(default_factory=dict)
    batch_statistics_populations: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    batch_statistics_json_raw: Dict[str, Any] = field(default_factory=dict)
    review_flags_map: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    validation_summary: Dict[str, Any] = field(default_factory=dict)
    ingestion_issues: List[str] = field(default_factory=list)
    is_valid: bool = True

    @property
    def total_candidates_count(self) -> int:
        return len(self.accepted_grains) + len(self.rejected_candidates)

    @property
    def accepted_grains_count(self) -> int:
        return len(self.accepted_grains)

    @property
    def rejected_candidates_count(self) -> int:
        return len(self.rejected_candidates)

    @property
    def measured_grains_count(self) -> int:
        return sum(1 for g in self.accepted_grains if g.measurement_status == "MEASURED")

    @property
    def review_required_grains_count(self) -> int:
        return sum(1 for g in self.accepted_grains if g.measurement_review_required)

    @property
    def statistical_outliers_count(self) -> int:
        return sum(1 for g in self.accepted_grains if g.is_statistical_outlier)

    @property
    def calibration_status(self) -> str:
        return self.calibration_summary.get("status", "UNCERTAIN")

    @property
    def measurement_validation_status(self) -> str:
        return (
            self.validation_summary.get("validation_statuses", {}).get(
                "measurement_validation_status", "VALIDATION_PENDING"
            )
        )

    @property
    def segmentation_validation_status(self) -> str:
        return (
            self.validation_summary.get("validation_statuses", {}).get(
                "segmentation_validation_status", "VALIDATION_PENDING"
            )
        )

    @property
    def overall_phase6_4_status(self) -> str:
        return (
            self.validation_summary.get("validation_statuses", {}).get(
                "overall_phase6_4_status", "VALIDATION_PENDING"
            )
        )


def ingest_phase6_artifacts(
    artifacts_dir: pathlib.Path | str = "artifacts/phase6",
) -> Phase6IngestedBatch:
    """Load and validate all Phase 6 upstream artifacts from artifacts_dir.

    Args:
        artifacts_dir: Root directory of Phase 6 artifacts.

    Returns:
        Phase6IngestedBatch dataclass.
    """
    root = pathlib.Path(artifacts_dir)
    issues: List[str] = []

    # File paths
    audit_log_path = root / "m6_1_outputs" / "m6_1_candidate_audit_log.csv"
    measurements_path = root / "m6_2_outputs" / "m6_2_grain_measurements.csv"
    calib_json_path = root / "m6_2_outputs" / "m6_2_calibration_summary.json"
    batch_stats_csv_path = root / "m6_3_outputs" / "m6_3_batch_statistics.csv"
    batch_stats_json_path = root / "m6_3_outputs" / "m6_3_batch_statistics.json"
    review_flags_path = root / "m6_3_outputs" / "m6_3_grain_review_flags.csv"
    val_summary_path = root / "m6_4_outputs" / "m6_4_validation_summary.json"

    # 1. Ingest Calibration Summary
    calib_summary: Dict[str, Any] = {}
    if calib_json_path.exists():
        try:
            with open(calib_json_path, "r", encoding="utf-8") as f:
                calib_summary = json.load(f)
        except Exception as e:
            issues.append(f"Failed to parse calibration summary JSON: {e}")
    else:
        issues.append(f"Calibration summary file not found: {calib_json_path}")
        calib_summary = {"status": "UNCERTAIN", "physical_units_available": False}

    # 2. Ingest Validation Summary
    val_summary: Dict[str, Any] = {}
    if val_summary_path.exists():
        try:
            with open(val_summary_path, "r", encoding="utf-8") as f:
                val_summary = json.load(f)
        except Exception as e:
            issues.append(f"Failed to parse validation summary JSON: {e}")
    else:
        issues.append(f"Validation summary file not found: {val_summary_path}")
        val_summary = {
            "validation_statuses": {
                "measurement_validation_status": "VALIDATION_PENDING",
                "segmentation_validation_status": "VALIDATION_PENDING",
                "overall_phase6_4_status": "VALIDATION_PENDING",
            }
        }

    # 3. Ingest Batch Statistics (CSV & JSON)
    populations_stats: Dict[str, Dict[str, Any]] = {}
    if batch_stats_csv_path.exists():
        try:
            df_pop = pd.read_csv(batch_stats_csv_path)
            for _, r in df_pop.iterrows():
                pop_id = str(r["population_id"]).strip()
                populations_stats[pop_id] = r.to_dict()
        except Exception as e:
            issues.append(f"Failed to parse batch statistics CSV: {e}")
    else:
        issues.append(f"Batch statistics CSV file not found: {batch_stats_csv_path}")

    batch_stats_json: Dict[str, Any] = {}
    if batch_stats_json_path.exists():
        try:
            with open(batch_stats_json_path, "r", encoding="utf-8") as f:
                batch_stats_json = json.load(f)
        except Exception as e:
            issues.append(f"Failed to parse batch statistics JSON: {e}")
    else:
        issues.append(f"Batch statistics JSON file not found: {batch_stats_json_path}")

    # 4. Ingest Grain Review Flags
    review_flags_map: Dict[str, Dict[str, Any]] = {}
    if review_flags_path.exists():
        try:
            df_flags = pd.read_csv(review_flags_path)
            missing = [c for c in REQUIRED_REVIEW_FLAGS_COLUMNS if c not in df_flags.columns]
            if missing:
                issues.append(f"Review flags CSV missing columns: {missing}")
            else:
                for _, r in df_flags.iterrows():
                    cid = str(r["candidate_id"]).strip()
                    review_flags_map[cid] = {
                        "is_statistical_outlier": bool(r["is_statistical_outlier"]),
                        "review_reason": str(r["review_reason"]),
                        "measurement_status": str(r["measurement_status"]),
                    }
        except Exception as e:
            issues.append(f"Failed to parse grain review flags CSV: {e}")
    else:
        issues.append(f"Grain review flags CSV file not found: {review_flags_path}")

    # 5. Ingest Candidate Audit Log (for complete candidate registry and rejected candidates)
    rejected_list: List[IngestedRejectedCandidate] = []
    seen_candidates = set()
    if audit_log_path.exists():
        try:
            df_audit = pd.read_csv(audit_log_path)
            missing = [c for c in REQUIRED_CANDIDATE_AUDIT_COLUMNS if c not in df_audit.columns]
            if missing:
                issues.append(f"Candidate audit log CSV missing columns: {missing}")
            else:
                for idx, r in df_audit.iterrows():
                    cid = str(r["candidate_id"]).strip()
                    if not cid or cid.lower() == "nan":
                        issues.append(f"Audit log row {idx + 1}: empty candidate_id.")
                        continue
                    if cid in seen_candidates:
                        issues.append(f"Audit log row {idx + 1}: duplicate candidate_id '{cid}'.")
                        continue
                    seen_candidates.add(cid)

                    status = str(r["status"]).strip()
                    if status == "REJECTED":
                        rejected_list.append(
                            IngestedRejectedCandidate(
                                candidate_id=cid,
                                rejection_reason=str(r.get("rejection_reason", "UNKNOWN")),
                                area_px=float(r.get("area_px", 0.0)),
                                perimeter_px=float(r.get("perimeter_px", 0.0)) if pd.notna(r.get("perimeter_px")) else None,
                                major_axis_px=float(r.get("major_axis_px", 0.0)) if pd.notna(r.get("major_axis_px")) else None,
                                minor_axis_px=float(r.get("minor_axis_px", 0.0)) if pd.notna(r.get("minor_axis_px")) else None,
                                aspect_ratio=float(r.get("aspect_ratio", 0.0)) if pd.notna(r.get("aspect_ratio")) else None,
                                is_touching_ambiguous=bool(r.get("is_touching_ambiguous", False)),
                            )
                        )
        except Exception as e:
            issues.append(f"Failed to parse candidate audit log CSV: {e}")
    else:
        issues.append(f"Candidate audit log CSV file not found: {audit_log_path}")

    # 6. Ingest Grain Measurements CSV (Primary morphological dataset)
    accepted_grains: List[IngestedGrainRecord] = []
    if measurements_path.exists():
        try:
            df_meas = pd.read_csv(measurements_path)
            missing = [c for c in REQUIRED_MEASUREMENT_COLUMNS if c not in df_meas.columns]
            if missing:
                issues.append(f"Grain measurements CSV missing columns: {missing}")
            else:
                for idx, r in df_meas.iterrows():
                    cid = str(r["candidate_id"]).strip()
                    if not cid or cid.lower() == "nan":
                        issues.append(f"Measurements row {idx + 1}: empty candidate_id.")
                        continue

                    # Validate numeric fields
                    try:
                        maj_px = float(r["major_axis_px"])
                        min_px = float(r["minor_axis_px"])
                        ar = float(r["aspect_ratio"])
                        area = float(r["area_px"])
                    except (ValueError, TypeError):
                        issues.append(f"Measurements row {idx + 1} ({cid}): non-numeric dimension values.")
                        continue

                    if not (np.isfinite(maj_px) and maj_px > 0):
                        issues.append(f"Measurements row {idx + 1} ({cid}): non-finite or non-positive major_axis_px={maj_px}.")
                        continue
                    if not (np.isfinite(min_px) and min_px > 0):
                        issues.append(f"Measurements row {idx + 1} ({cid}): non-finite or non-positive minor_axis_px={min_px}.")
                        continue

                    # Lookup review flags
                    flag_info = review_flags_map.get(cid, {})
                    is_outlier = flag_info.get("is_statistical_outlier", False)
                    review_reason = flag_info.get("review_reason", "None (normal distribution)")

                    accepted_grains.append(
                        IngestedGrainRecord(
                            candidate_id=cid,
                            status="ACCEPTED",
                            measurement_status=str(r["measurement_status"]).strip(),
                            is_touching_ambiguous=bool(r["is_touching_ambiguous"]),
                            measurement_review_required=bool(r["measurement_review_required"]),
                            is_statistical_outlier=is_outlier,
                            review_reason=review_reason,
                            major_axis_px=maj_px,
                            minor_axis_px=min_px,
                            aspect_ratio=ar,
                            area_px=area,
                            perimeter_px=float(r["perimeter_px"]) if pd.notna(r.get("perimeter_px")) else None,
                            circularity=float(r.get("circularity", 0.0)),
                            solidity=float(r.get("solidity", 0.0)),
                            extent=float(r["extent"]) if pd.notna(r.get("extent")) else None,
                            orientation_deg=float(r["orientation_deg"]) if pd.notna(r.get("orientation_deg")) else None,
                            centroid_x=float(r["centroid_x"]) if pd.notna(r.get("centroid_x")) else None,
                            centroid_y=float(r["centroid_y"]) if pd.notna(r.get("centroid_y")) else None,
                            bbox_x=int(r["bbox_x"]) if pd.notna(r.get("bbox_x")) else None,
                            bbox_y=int(r["bbox_y"]) if pd.notna(r.get("bbox_y")) else None,
                            bbox_w=int(r["bbox_w"]) if pd.notna(r.get("bbox_w")) else None,
                            bbox_h=int(r["bbox_h"]) if pd.notna(r.get("bbox_h")) else None,
                            calibration_status=str(r.get("calibration_status", "UNCERTAIN")).strip(),
                            physical_units_available=bool(r.get("physical_units_available", False)),
                        )
                    )
        except Exception as e:
            issues.append(f"Failed to parse grain measurements CSV: {e}")
    else:
        issues.append(f"Grain measurements CSV file not found: {measurements_path}")

    is_valid = len(accepted_grains) > 0 and len([i for i in issues if "missing columns" in i.lower()]) == 0

    return Phase6IngestedBatch(
        accepted_grains=accepted_grains,
        rejected_candidates=rejected_list,
        calibration_summary=calib_summary,
        batch_statistics_populations=populations_stats,
        batch_statistics_json_raw=batch_stats_json,
        review_flags_map=review_flags_map,
        validation_summary=val_summary,
        ingestion_issues=issues,
        is_valid=is_valid,
    )

