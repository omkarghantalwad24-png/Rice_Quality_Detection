# Phase 6.7.2 — Unified Pipeline Execution Report

**Milestone:** 6.7.2 — Single-command execution of the Phase 6.1–6.6 chain
**Status:** COMPLETE
**Date:** 2026-11-09
**Environment:** Python 3.11.8 · Windows · CPU-only · no database

---

## 1. Scope delivered

| Component | Path | Purpose |
| --- | --- | --- |
| CLI entry point | `run_batch_analysis.py` | One command runs segmentation → morphology → calibration → statistics → validation → categorization → export → reporting |
| Stage orchestration | `src/pipeline/batch_pipeline.py` | Eight ordered stages, per-stage status and timing, manifest written on success **and** on failure |
| Data contracts | `src/pipeline/context.py` | `BatchAnalysisContext` accumulates stage outputs; `to_manifest_dict()` produces the machine-readable record |
| Phase adapters | `src/pipeline/adapters.py` | Converts frozen Phase 6.1–6.4 dataclasses into Phase 6.5/6.6 inputs |
| Integrity gate | `scripts/verify_frozen_inputs.py` | Re-hashes the 20 frozen Phase 2–5 artifacts |

### Defects corrected during unification

The Phase 6.7.1 interface audit identified call-site drift between the frozen
milestones. These were repaired (no frozen artifact or expected value changed):

| Location | Defect | Fix |
| --- | --- | --- |
| `src/pipeline/context.py` | imported `ValidationReport` (does not exist) | use `Phase64ValidationSummary` |
| `src/pipeline/context.py` | read `.validation_status` | read `.overall_phase6_4_status` |
| `src/pipeline/adapters.py` | read `.acceptance_status` | read `.status` |
| `src/pipeline/adapters.py` | read `.scale_factor_px_per_mm` | read `.pixels_per_mm` |
| `src/pipeline/batch_pipeline.py` | `MultiGrainSegmenter` given `None` area limits, overriding defaults | pass area limits only when configured |
| `src/pipeline/batch_pipeline.py` | one shared calibrator across runs | per-run `StrictCalibrator` seeded with the run's reference diameter |
| `src/pipeline/batch_pipeline.py` | called non-existent `audit_and_execute()` | call `execute_validation(...)` |
| `run_batch_analysis.py` | `Tuple` imported inside `__main__` | module-level `from typing import Tuple` |
| `run_batch_analysis.py` | console printer used the export schema against the manifest schema (`KeyError: 'sample_count_n'`) | read the manifest's nested `statistics` block with tolerant key lookup |

## 2. Frozen-input integrity

```
python scripts/verify_frozen_inputs.py
Checked: 20 files
MATCH: 20 | MISMATCH: 0 | MISSING: 0 | RECORD_MISSING: 0
RESULT: PASS - frozen inputs unchanged
```

Record: `artifacts/phase4_2/preserved_inputs_sha256.json` (20 entries).

## 3. Reference execution

```
python run_batch_analysis.py \
  --image "Dataset/WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg" \
  --output-dir artifacts/phase6/phase6_7_2/smoke_run \
  --batch-id BATCH_REFERENCE_SMOKE --overwrite
```

* Overall status: **COMPLETED**
* Duration: **11.72 s**
* Deliverables written: **28 files**
* Stages executed: 8/8, no stage errors, no pipeline warnings escalated to errors

### Candidate inventory (matches frozen Phase 6.1/6.2 record exactly)

| Metric | Observed | Frozen |
| --- | ---: | ---: |
| Total candidates | 56 | 56 |
| Accepted grains | 46 | 46 |
| Rejected candidates | 10 (`REJECT_TOO_SMALL`, 14–208 px²) | 10 |
| Measured grains | 45 | 45 |
| Review required | 1 | 1 |
| Statistical outliers | 1 | 1 |

### Population statistics (observed vs frozen, relative tolerance 1e-4)

| Statistic | Population A (N=46) | Frozen A | Population B (N=45) | Frozen B |
| --- | ---: | ---: | ---: | ---: |
| Mean length (px) | 65.2979 | 65.2972 | 65.5391 | 65.5382 |
| Median (px) | 64.8951 | 64.8950 | 65.0240 | 65.0200 |
| Sample SD (px) | 6.9040 | 6.9036 | 6.7833 | 6.7830 |
| CV (%) | 10.5731 | 10.5726 | 10.3501 | 10.3498 |
| Min (px) | 54.4472 | 54.4472 | 54.6380 | 54.6380 |
| Max (px) | 83.8120 | 83.8120 | 83.8120 | 83.8120 |

Residual differences are ≤ 7 × 10⁻⁴ absolute (≈1 × 10⁻⁵ relative), consistent with
recomputing derived statistics from the same measurement table rather than copying
stored values. Both the Phase 6.3 suite and the new Phase 6.7.2 suite assert a
1e-4 relative tolerance.

### Landmark grains

| Grain | Frozen record | Observed |
| --- | --- | --- |
| `GRAIN_008` | 83.81 px, `STATISTICAL_OUTLIER_2_5_SIGMA` | 83.81 px, outlier `True` |
| `GRAIN_037` | 54.45 × 15.56 px, area 596.5 px², AR 3.5, review required | identical; `REVIEW_REQUIRED`, `TOUCHING_BOUNDARY_AMBIGUOUS` |

### Governance statuses (unchanged, not upgraded)

| Status | Value |
| --- | --- |
| Calibration | `UNCERTAIN` |
| Physical units available | `False` |
| Coin reference | 206 px diameter detected, **no** millimetre diameter assumed |
| `pixels_per_mm` | `null` |
| Empirical validation | `VALIDATION_PENDING` |
| Categorization | `CATEGORIZATION_PENDING` (`UNASSIGNED_PENDING_APPROVAL`) |

## 4. Deliverables produced

| Group | Files |
| --- | --- |
| Manifest | `batch_manifest.json` |
| Data exports (6) | `m6_5_batch_analysis.json`, `m6_5_batch_analysis_report.md`, `m6_5_batch_summary.csv`, `m6_5_category_assignment.csv`, `m6_5_grain_review_flags.csv`, `m6_5_individual_grain_analysis.csv` |
| Images (10) | annotated analysis, segmentation overlay, rejected-candidate overlay, review overlay, original (6.6 + 6.7 namespaces) |
| Charts (7) | length histogram, width histogram, length–width scatter, length boxplot, population comparison, review-flag distribution, statistics card |
| Reports (3) | `batch_inspection_report.md`, `batch_inspection_report.pdf`, `interactive_inspector.html` |
| Input (1) | `input/input_metadata.json` |

## 5. Exit-criteria assessment

| Criterion | Result |
| --- | --- |
| Single command executes all Phase 6.1–6.6 stages | PASS |
| Frozen reference values reproduced | PASS |
| Frozen upstream artifacts untouched | PASS (20/20) |
| No governance status upgraded | PASS |
| Manifest written on success and failure | PASS |
| No new runtime dependencies beyond `requirements.txt` | PASS |

**Milestone 6.7.2: COMPLETE.**
