"""Phase 6.5 — Batch Quality Categorization & Export Engine CLI Driver.

Executes the Phase 6.5 pipeline:
  1. Ingests frozen outputs from Phase 6.1, 6.2, 6.3, and 6.4.
  2. Runs transparent batch categorization under strict threshold governance.
  3. Exports 4 CSV deliverables, structured JSON report, and Markdown analysis report.
"""

from __future__ import annotations

import pathlib
import sys

# Ensure repository root is on sys.path
repo_root = pathlib.Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.categorization.config import load_categorization_config
from src.export.batch_exporter import BatchExportEngine
from src.export.ingestion import ingest_phase6_artifacts


def main() -> int:
    print("=== DhanyaDrishti AI — Phase 6.5 Batch Categorization & Export Engine ===")
    config_path = repo_root / "configs" / "phase6_5_categorization_config.yaml"
    artifacts_dir = repo_root / "artifacts" / "phase6"

    print(f"Loading configuration from: {config_path}")
    config = load_categorization_config(config_path)
    print(f"  Configuration Status : {config.configuration_status}")
    print(f"  Is Approved          : {config.is_approved}")

    print(f"Ingesting Phase 6 artifacts from: {artifacts_dir}")
    batch = ingest_phase6_artifacts(artifacts_dir)

    print(f"  Total Candidates     : {batch.total_candidates_count}")
    print(f"  Accepted Grains      : {batch.accepted_grains_count}")
    print(f"  Rejected Candidates  : {batch.rejected_candidates_count}")
    print(f"  Measured Grains      : {batch.measured_grains_count}")
    print(f"  Review-Required      : {batch.review_required_grains_count}")
    print(f"  Statistical Outliers : {batch.statistical_outliers_count}")
    print(f"  Calibration Status   : {batch.calibration_status}")
    print(f"  Validation Status    : {batch.overall_phase6_4_status}")

    if not batch.is_valid:
        print("ERROR: Ingested batch data failed validation checks!")
        for issue in batch.ingestion_issues:
            print(f"  - {issue}")
        return 1

    print("\nExecuting Batch Categorization & Export Engine...")
    engine = BatchExportEngine(
        config=config,
        output_dir=artifacts_dir / "m6_5_outputs",
        reports_dir=artifacts_dir / "reports",
    )
    summary = engine.execute_export(batch, batch_id="BATCH_20260922_DEV_IMAGE")

    print(f"  Categorization Status: {summary.categorization_status}")
    print(f"  Assigned Category    : {summary.assigned_category}")
    print(f"  Export Summary:")
    print(f"    - Batch Summary CSV        : {summary.batch_summary_csv}")
    print(f"    - Individual Grain CSV     : {summary.individual_grain_csv}")
    print(f"    - Grain Review Flags CSV   : {summary.grain_review_flags_csv}")
    print(f"    - Category Assignment CSV  : {summary.category_assignment_csv}")
    print(f"    - Batch Analysis JSON      : {summary.batch_analysis_json}")
    print(f"    - Batch Report Markdown    : {summary.batch_report_md}")

    print("\nPhase 6.5 export executed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

