#!/usr/bin/env python3
"""DhanyaDrishti AI — Unified Batch Analysis CLI Entry Point.

Executes the complete rice batch morphology, statistics, categorization, and reporting
pipeline through a single command-line interface.

Usage:
    python run_batch_analysis.py --image path/to/image.jpg --output-dir path/to/output [--batch-id BATCH_001]
    python run_batch_analysis.py --image path/to/image.jpg --output-dir path/to/output --reference-diameter-mm 25.0
"""

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Tuple

# Set MPLCONFIGDIR for headless execution on Windows before any matplotlib import
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline.batch_pipeline import BatchAnalysisPipeline
from src.pipeline.exceptions import InputValidationError, PipelineError


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_arguments() -> argparse.Namespace:
    """Parse and validate command line arguments."""
    parser = argparse.ArgumentParser(
        description="DhanyaDrishti AI — Unified Rice Batch Morphology & Quality Analysis Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-i",
        "--image",
        type=str,
        required=True,
        help="Path to input rice batch photograph (.jpg, .jpeg, .png, etc.)",
    )

    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        required=True,
        help="Destination directory for batch analysis deliverables",
    )

    parser.add_argument(
        "-b",
        "--batch-id",
        type=str,
        default=None,
        help="Optional custom batch identifier (alphanumeric and underscores only)",
    )

    parser.add_argument(
        "--reference-diameter-mm",
        type=float,
        default=None,
        help="Optional user-confirmed reference coin diameter in millimeters. "
             "If omitted, calibration remains UNCERTAIN and measurements are in pixels.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to custom YAML configuration file",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output directory",
    )

    parser.add_argument(
        "--no-variety",
        action="store_true",
        help="Skip the experimental rice-type estimate and the combined findings board",
    )

    return parser.parse_args()


def validate_inputs(args: argparse.Namespace) -> Tuple[Path, Path, str]:
    """Validate argument values and paths."""
    image_path = Path(args.image).resolve()
    if not image_path.exists():
        raise InputValidationError(f"Input image file does not exist: {image_path}")

    if not image_path.is_file():
        raise InputValidationError(f"Input image path is not a regular file: {image_path}")

    if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise InputValidationError(
            f"Unsupported image extension '{image_path.suffix}'. "
            f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    output_dir = Path(args.output_dir).resolve()
    manifest_file = output_dir / "batch_manifest.json"
    if manifest_file.exists() and not args.overwrite:
        raise InputValidationError(
            f"Output directory already contains a completed batch manifest: {output_dir}\n"
            "Use a different output directory or supply --overwrite to re-run."
        )

    batch_id = args.batch_id
    if batch_id:
        if not re.match(r"^[A-Za-z0-9_\-]+$", batch_id):
            raise InputValidationError(
                f"Invalid batch ID '{batch_id}'. Must contain only alphanumeric characters, underscores, or hyphens."
            )
    else:
        # Sanitize image stem for batch ID
        clean_stem = re.sub(r"[^A-Za-z0-9_]+", "_", image_path.stem).strip("_")
        batch_id = f"BATCH_{clean_stem.upper()}"

    if args.reference_diameter_mm is not None:
        if args.reference_diameter_mm <= 0:
            raise InputValidationError(
                f"Reference coin diameter must be strictly positive, got: {args.reference_diameter_mm}"
            )

    return image_path, output_dir, batch_id


def print_banner() -> None:
    """Print standard execution banner."""
    print("=" * 78)
    print(" DhanyaDrishti AI — Unified Rice Batch Analysis Pipeline (Phase 6.7.2)")
    print("=" * 78)


def _population_block(label: str, pop: dict) -> None:
    """Render one population statistics block, tolerating both recorded schemas."""
    if not pop:
        return
    nested = pop.get("statistics") or {}

    def _get(*keys):
        for key in keys:
            if pop.get(key) is not None:
                return pop[key]
            if nested.get(key) is not None:
                return nested[key]
        return None

    n = _get("sample_count_n", "n_included_in_stats", "n_total_accepted") or 0
    unit = _get("unit", "measurement_unit") or "px"
    mean = _get("mean_px")
    median = _get("median_px")
    std = _get("sample_std_px", "std_px")
    cv = _get("cv_percent")
    min_px = _get("min_px")
    max_px = _get("max_px")

    print(f"   {label} ({n} Grains):")
    if mean is not None and median is not None:
        print(f"     Mean Length:          {mean:.2f} {unit} (Median: {median:.2f} {unit})")
    if std is not None and cv is not None:
        print(f"     Std Dev / CV:         {std:.2f} {unit} / {cv:.2f}%")
    if min_px is not None and max_px is not None:
        print(f"     Range [Min, Max]:     [{min_px:.2f}, {max_px:.2f}] {unit}")


def print_summary(context) -> None:
    """Print execution summary to console."""
    manifest = context.to_manifest_dict()
    counts = manifest["candidate_counts"]
    gov = manifest["governance_statuses"]
    pop_a = manifest["population_statistics"]["population_a"]
    pop_b = manifest["population_statistics"]["population_b"]

    print("\n" + "=" * 78)
    print(f" PIPELINE EXECUTION SUMMARY: {context.batch_id}")
    print("=" * 78)
    print(f" Overall Status:           {context.overall_status.value}")
    print(f" Total Duration:           {context.total_duration_seconds:.2f} seconds")
    print(f" Output Directory:         {context.output_dir}")
    print("-" * 78)
    print(" CANDIDATE INVENTORY:")
    print(f"   Total Detected:         {counts['total_candidates']}")
    print(f"   Accepted Grains:        {counts['accepted_grains']}")
    print(f"   Rejected Candidates:    {counts['rejected_candidates']} (REJECT_TOO_SMALL)")
    print(f"   Measured Grains:        {counts['measured_grains']}")
    print(f"   Review Required:        {counts['review_required_grains']} (Boundary Proximity)")
    print(f"   Statistical Outliers:   {counts['outlier_grains']} (Length > 2.5 sigma)")
    print("-" * 78)
    print(" POPULATION STATISTICS:")
    _population_block("Population A — All Accepted", pop_a)
    _population_block("Population B — Measured Only (sensitivity)", pop_b)
    print("-" * 78)
    print(" OPERATIONAL GOVERNANCE STATUSES:")
    print(f"   Calibration State:      {gov['calibration_status']} (Physical Units: {gov['physical_units_available']})")
    print(f"   Empirical Validation:   {gov['empirical_validation_status']}")
    print(f"   Quality Categorization: {gov['categorization_status']} (ID: {gov['assigned_category_id']})")
    print("-" * 78)
    print(" KEY DELIVERABLES GENERATED:")
    for key, rel_path in sorted(manifest["generated_artifacts"].items()):
        print(f"   - {key:<24}: {rel_path}")
    print("=" * 78 + "\n")


def build_and_print_findings(context, variety_enabled: bool) -> None:
    """Assemble the findings package and print where the images and estimate are."""
    try:
        from src.pipeline.findings import build_findings

        findings = build_findings(
            output_dir=context.output_dir,
            manifest=context.to_manifest_dict(),
            variety_enabled=variety_enabled,
        )
    except Exception as exc:  # findings are supplementary, never fatal
        print(f"[warning] findings package could not be generated: {exc}")
        return

    def _absolute(relative):
        return str((context.output_dir / relative).resolve()) if relative else "not available"

    variety = findings.get("variety") or {}
    print(" " + "-" * 78)
    print(" FINDINGS PACKAGE:")
    print(f"   Uploaded photograph:      {_absolute(findings.get('original_image'))}")
    print(f"   Final annotated output:   {_absolute(findings.get('annotated_image'))}")
    print(f"   Combined findings board:  {_absolute(findings.get('findings_board'))}")
    mm_stats = findings.get("length_statistics_mm")
    if mm_stats:
        print(
            f"   Length (mm):              mean {mm_stats['mean_mm']:.2f} | "
            f"median {mm_stats['median_mm']:.2f} | SD {mm_stats['std_mm']:.2f} | "
            f"CV {mm_stats['cv_percent']:.2f}% | px/mm {mm_stats['pixels_per_mm']:.4f}"
        )
        print(f"   Per-grain mm table:       {_absolute(findings.get('per_grain_mm_table'))}")
    else:
        print(
            "   Length (mm):              not available - supply --reference-diameter-mm "
            "with the measured coin diameter to calibrate"
        )
    if variety.get("dominant_variety"):
        print(
            f"   Rice type (experimental): {variety['dominant_variety']} "
            f"({round((variety.get('share') or 0) * 100)}% of "
            f"{variety.get('grains_predicted', 0)} grains, "
            f"mean confidence {variety.get('mean_confidence')})"
        )
        print("   Variety caveat:           experimental, not validated for batch photographs")
    else:
        print(f"   Rice type (experimental): not available ({variety.get('status', 'DISABLED')})")
    print(" " + "-" * 78)


def main() -> int:
    """CLI execution entry point."""
    print_banner()
    args = parse_arguments()

    try:
        image_path, output_dir, batch_id = validate_inputs(args)
    except InputValidationError as err:
        print(f"\n[ERROR: INPUT VALIDATION FAILED] {err}\n", file=sys.stderr)
        return 1

    print(f"[*] Batch Identifier:       {batch_id}")
    print(f"[*] Input Photograph:       {image_path}")
    print(f"[*] Destination Directory:  {output_dir}")
    if args.reference_diameter_mm:
        print(f"[*] Reference Diameter:     {args.reference_diameter_mm:.2f} mm (User-Confirmed)")
    else:
        print("[*] Reference Diameter:     None provided (Operating in strict pixel units)")

    try:
        pipeline = BatchAnalysisPipeline(config_path=args.config)
        context = pipeline.run(
            image_path=image_path,
            output_dir=output_dir,
            batch_id=batch_id,
            reference_diameter_mm=args.reference_diameter_mm,
        )
        print_summary(context)
        build_and_print_findings(context, variety_enabled=not args.no_variety)
        return 0

    except PipelineError as p_err:
        print(f"\n[ERROR: PIPELINE EXECUTION FAILED] {p_err}\n", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"\n[CRITICAL UNEXPECTED FAILURE] {exc}\n", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())

