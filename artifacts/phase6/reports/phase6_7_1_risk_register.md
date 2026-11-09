# DhanyaDrishti AI — Phase 6.7.1 Risk Register & Pre-Integration Safeguards

**Milestone:** Phase 6.7.1 — Pre-Integration Audit & System Architecture Discovery  
**Audit Date:** 2026-11-07  
**Governance Authority:** Approved Phase 6 Plan Version 2.2; Phase 6.6 Final Reconciliation and Freeze  
**Operating Mode:** STRICT READ-ONLY AUDIT  
**Workspaces:** `D:\GrainIQ` (Primary), `E:\Grain_quality` (Secondary)

---

## 1. Executive Summary

This risk register systematically identifies, categorizes, and provides actionable mitigations for potential technical, scientific, operational, and performance risks associated with integrating Phases 6.1 through 6.6 into the unified Phase 6.7 pipeline.

A total of **10 critical risks** have been identified across 5 risk categories:
- **Scientific Governance & Metrological Integrity** (3 risks)
- **Data Flow & Interface Integrity** (2 risks)
- **Deep Learning & Variety Classifier Integration** (2 risks)
- **Environment & Dependency Management** (2 risks)
- **Workspace Parity & Operational Execution** (1 risk)

---

## 2. Comprehensive Risk Matrix

| Risk ID | Category | Severity | Likelihood | Risk Description | Primary Mitigation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **R-01** | Scientific Governance | **CRITICAL** | Medium | Premature or speculative commercial rice grading. | Hard-coded governance gate: `CATEGORIZATION_PENDING` strictly enforced when thresholds unapproved. |
| **R-02** | Scientific Governance | **CRITICAL** | High | Physical unit hallucination ($mm$) under unconfirmed calibration. | Strict calibration gate: mm values set to `None`/`NaN`; all metrics explicitly labeled `px`. |
| **R-03** | Scientific Governance | **HIGH** | Medium | Misinterpreting rejected candidates as physically broken grains. | Strict terminology enforcement: label as `rejected segmentation candidates` (`REJECT_TOO_SMALL`). |
| **R-04** | Deep Learning / AI | **HIGH** | High | Unvalidated variety predictions due to domain shift on batch photos. | Isolate variety classification as optional experimental branch (`--enable-variety-classifier`). |
| **R-05** | Deep Learning / AI | **MEDIUM** | Medium | Missing model weights crashing the batch pipeline. | Graceful degradation: wrap model loading in fallback checking both `D:` and `E:`. |
| **R-06** | Data Flow | **HIGH** | Low | Silent loss or dropping of boundary-touching grains (`GRAIN_037`). | Mandate dual-population reporting (Pop A with all 46 grains, Pop B with 45 grains). |
| **R-07** | Data Flow | **MEDIUM** | Low | Contour resolution loss during mask transfer. | In-memory preservation of raw OpenCV `(N, 1, 2)` contours inside `CandidateRecord`. |
| **R-08** | Environment | **MEDIUM** | High | Legacy `loguru` dependency crashing `pytest` runs. | Document and enforce test invocation: `python -m pytest -o addopts="" --noconftest ...`. |
| **R-09** | Environment | **LOW** | Medium | Matplotlib cache permission warnings on Windows. | Programmatically configure `MPLCONFIGDIR` to `%TEMP%` before importing matplotlib. |
| **R-10** | Workspace Parity | **MEDIUM** | Medium | Workspace divergence between `D:\GrainIQ` and `E:\Grain_quality`. | Maintain dual-root parity by synchronizing reports and verifying SHA-256 manifests. |

---

## 3. Deep-Dive Risk Analysis & Actionable Safeguards

### Risk R-01: Premature or Speculative Commercial Grading
- **Category:** Scientific Governance & Metrological Integrity
- **Severity:** **CRITICAL** | **Likelihood:** Medium
- **Description:** An integrated pipeline might attempt to categorize rice batches into commercial grades (e.g. "Grade A", "Export Quality") without authorized calibration and formal standardization.
- **Root Cause:** Hard-coded heuristics or default acceptance of experimental threshold proposals.
- **Mitigation & Safeguard:**
  1. The pipeline must read `configs/phase6_5_categorization_config.yaml`.
  2. Because `thresholds_approved: false`, `BatchCategorizationEngine` strictly assigns `CATEGORIZATION_PENDING` and `UNASSIGNED_PENDING_APPROVAL`.
  3. No commercial grading terms may appear in any UI card, report, or export schema.
- **Verification Method:** Unit test `test_unapproved_config_strictly_returns_categorization_pending` asserts status immutability.

---

### Risk R-02: Physical Unit Hallucination Under Unconfirmed Calibration
- **Category:** Scientific Governance & Metrological Integrity
- **Severity:** **CRITICAL** | **Likelihood:** High
- **Description:** Generating physical dimensions in millimeters when coin detection is ambiguous or the coin diameter is unknown.
- **Root Cause:** Assuming a default millimeter scale factor (e.g. 10 px/mm) in the absence of verified reference objects.
- **Mitigation & Safeguard:**
  1. `StrictCalibrator` strictly sets `CalibrationState.UNCERTAIN` unless a confirmed reference coin with known physical diameter is detected.
  2. When uncertain, all millimeter attributes (`major_axis_mm`, etc.) are hard-coded to `None` or `NaN`.
  3. All downstream charts, annotations, and CSV columns must explicitly state units as `px` or `px²`.
- **Verification Method:** Assert that every `major_axis_mm` field in `individual_grains.csv` is null and `measurement_unit` is `"px"`.

---

### Risk R-03: Misinterpreting Rejected Candidates as Broken Grains
- **Category:** Scientific Governance & Metrological Integrity
- **Severity:** **HIGH** | **Likelihood:** Medium
- **Description:** Segmentation candidates with area $< 300\text{ px}^2$ being reported as "broken rice grains" or "defective fragments".
- **Root Cause:** Informal labeling in early code versions.
- **Mitigation & Safeguard:**
  1. Adhere to Phase 6.5 and Phase 6.6 reconciliation: all rejected candidates are strictly labeled "rejected segmentation candidates".
  2. Rejection reason is recorded as the algorithmic rule triggered (`REJECT_TOO_SMALL`).
  3. No claims regarding physical grain breakage are permitted.
- **Verification Method:** Automated text scanning of JSON, CSV, and markdown reports ensuring zero occurrences of "broken grains".

---

### Risk R-04: Unvalidated Variety Predictions Due to Severe Domain Shift
- **Category:** Deep Learning / AI Generalization
- **Severity:** **HIGH** | **Likelihood:** High
- **Description:** Phase 5 ResNet50 variety classifier was trained on single-grain laboratory images ($200\text{ px}$ length, uniform dark background). Applying it directly to multi-grain smartphone photography ($70\text{ px}$ length, lighting gradients, compression artifacts) risks generating spurious variety claims.
- **Root Cause:** Distribution shift between training domain and deployment domain.
- **Mitigation & Safeguard:**
  1. Gated behind an explicit CLI opt-in flag: `--enable-variety-classifier` (default `False`).
  2. When enabled, predictions are explicitly isolated in an experimental subsection and carry prominent scientific disclaimers.
  3. Variety classification must never modify or gate morphology measurements.
- **Verification Method:** Validate that default pipeline execution does not invoke PyTorch variety inference.

---

### Risk R-05: Missing Model Weights Crashing Pipeline
- **Category:** Deep Learning / AI Execution
- **Severity:** **MEDIUM** | **Likelihood:** Medium
- **Description:** `finetune_seed42.pt` is located on `E:\Grain_quality`. If executed in an environment without `E:`, the pipeline could crash with `FileNotFoundError`.
- **Root Cause:** Dual-root workspace topology where weights reside only on secondary drive.
- **Mitigation & Safeguard:**
  1. Implement path resolution checking:
     - Passed CLI argument `--model-checkpoint`.
     - Local directory `artifacts/phase5/models/`.
     - Secondary workspace `E:\Grain_quality\artifacts\phase5\models\`.
  2. If absent, emit warning: `Phase 5 model weights not found; skipping experimental variety classification`.
- **Verification Method:** Run pipeline without model weights present; verify clean execution of Stages 1–6.

---

### Risk R-06: Silent Dropping of Touching Grains (`GRAIN_037`)
- **Category:** Data Flow & Interface Integrity
- **Severity:** **HIGH** | **Likelihood:** Low
- **Description:** A candidate touching the image border or another grain might be silently discarded during data passing.
- **Root Cause:** Filtering out non-standard items in intermediate loops.
- **Mitigation & Safeguard:**
  1. All 46 accepted grains must be preserved in `SingleGrainRecord`.
  2. `GRAIN_037` is flagged with `measurement_status = "REVIEW_REQUIRED"` and `measurement_review_required = True`.
  3. The statistics engine computes both Population A ($N=46$) and Population B ($N=45$) transparently.
- **Verification Method:** Test `test_grain_037_never_silently_dropped` ensures count remains exactly 46.

---

### Risk R-07: Contour Resolution Loss During Mask Transfer
- **Category:** Data Flow & Interface Integrity
- **Severity:** **MEDIUM** | **Likelihood:** Low
- **Description:** Rasterizing contours to bounding-box masks and re-extracting contours introduces pixel quantization error and morphological distortion.
- **Mitigation & Safeguard:**
  1. The raw OpenCV contour `(N, 1, 2)` produced by Phase 6.1 is stored directly in `CandidateRecord.contour`.
  2. Phase 6.2 receives this object directly in memory. Zero intermediate rasterization or re-vectorization occurs.
- **Verification Method:** Verify contour object identity (`record.contour is candidate.contour`).

---

### Risk R-08: Legacy `loguru` Dependency Crashing Pytest
- **Category:** Environment & Dependency Management
- **Severity:** **MEDIUM** | **Likelihood:** High
- **Description:** Running bare `pytest` triggers `tests/conftest.py`, which imports legacy `config_loader.py` requiring `loguru`.
- **Mitigation & Safeguard:**
  1. Execute tests using `python -m pytest -o addopts="" --noconftest tests/test_phase6*.py`.
  2. In Phase 6.7 integration tests, create a dedicated `tests/test_phase6_7_pipeline.py` that operates independently of legacy fixtures.
- **Verification Method:** Automated test execution script passes 100% of tests.

---

### Risk R-09: Matplotlib Cache Permission Warnings
- **Category:** Environment & Dependency Management
- **Severity:** **LOW** | **Likelihood:** Medium
- **Description:** Matplotlib issues a stderr warning when user `.matplotlib` directory is not writable.
- **Mitigation & Safeguard:**
  1. Set `MPLCONFIGDIR` to a writable system temp directory prior to importing `matplotlib.pyplot`.
- **Verification Method:** Inspect console logs during figure generation to confirm absence of warning.

---

### Risk R-10: Workspace Parity Drift Between `D:` and `E:`
- **Category:** Workspace Parity & Operational Execution
- **Severity:** **MEDIUM** | **Likelihood:** Medium
- **Description:** Delivering reports or outputs to `D:\GrainIQ` without mirroring to `E:\Grain_quality` causes version desynchronization.
- **Mitigation & Safeguard:**
  1. Mandatory mirroring step: all deliverables written to `D:\GrainIQ\artifacts\phase6\reports\` are copied to `E:\Grain_quality\artifacts\phase6\reports\`.
  2. Cryptographic checksum verification across both directories.
- **Verification Method:** Automated SHA-256 hash comparison between D: and E: report directories.
