# DhanyaDrishti AI — Phase 6.7.1 Reconciliation Addendum
## Statistical Discrepancy & Classifier Benchmark Provenance Investigation

**Milestone:** Phase 6.7.1 — Pre-Integration Audit & System Architecture Discovery  
**Addendum Date:** 2026-11-07  
**Governance Authority:** Approved Phase 6 Plan Version 2.2; Phase 6.6 Final Reconciliation and Freeze  
**Operating Mode:** STRICT READ-ONLY INSPECTION  
**Primary Workspace:** `D:\GrainIQ`  
**Secondary Workspace:** `E:\Grain_quality`  
**Investigation Status:** **`INVESTIGATION_COMPLETE — FINDINGS_RESOLVED`**

---

## 1. Executive Summary

In response to governance authorization, this addendum provides a rigorous, documentation-only forensic investigation of two specific findings identified during review of the initial Phase 6.7.1 audit deliverables:

1. **Finding 1 (Statistical Discrepancy)**: Reconciling the discrepancy between frozen Phase 6.6 batch statistics (Population A Mean $65.30\text{ px}$, CV $10.57\%$; Population B Mean $65.54\text{ px}$, CV $10.35\%$) and values cited in the draft Phase 6.7.1 data contracts report (Population A Mean $70.06\text{ px}$, CV $7.14\%$; Population B Mean $70.09\text{ px}$, CV $7.20\%$).
2. **Finding 2 (Classifier Benchmark Provenance)**: Tracing the exact origin of the statement that "batched CPU inference on 46 grains takes approximately 0.65 seconds" and establishing whether new model inference was executed during Phase 6.7.1.

### Primary Investigative Determinations:
- **Finding 1 Verdict**: The values $70.06\text{ px}$, $7.14\%$, $70.09\text{ px}$, and $7.20\%$ do not exist in any frozen data file, CSV export, or test fixture. They are the result of a **synthetic transcription error** made during the drafting of `phase6_7_1_data_contracts.md`. They are formally designated as **`NOT_VERIFIED`** and retracted. The authoritative frozen values remain strictly $65.30\text{ px}$ ($10.57\%$) for Population A and $65.54\text{ px}$ ($10.35\%$) for Population B.
- **Finding 2 Verdict**: The $\approx 0.65\text{ s}$ inference figure was an **analytical theoretical estimation** constructed during drafting; **no deep learning inference was executed** during Phase 6.7.1. The Phase 5 model weights were never loaded, input images were never fed to the model, and the read-only audit boundary was strictly preserved. The benchmark is formally designated as **`NOT_VERIFIED`** and removed from confirmed claims. Phase 5 variety classification remains strictly optional and disabled in future integration.

---

## 2. Finding 1: Statistical Discrepancy Investigation

### 2.1 Comparison Matrix
The table below contrasts the authoritative frozen Phase 6.6 / Phase 6.3 values against the values cited in the draft Phase 6.7.1 reports:

| Metric | Frozen Phase 6.3 & 6.6 Authoritative Truth | Cited in Draft Phase 6.7.1 Reports | Delta (Reported - Authoritative) | Investigation Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **Population A Count ($N_A$)** | 46 grains | 46 grains | 0 | **VERIFIED** |
| **Population A Mean Length** | **65.30 px** ($65.2972\text{ px}$) | 70.06 px | $+4.76\text{ px}$ | **`NOT_VERIFIED` (Retracted)** |
| **Population A Std Dev ($s_A$)**| **6.90 px** ($6.9036\text{ px}$) | 5.00 px | $-1.90\text{ px}$ | **`NOT_VERIFIED` (Retracted)** |
| **Population A CV%** | **10.57%** ($10.5726\%$) | 7.14% | $-3.43\%$ | **`NOT_VERIFIED` (Retracted)** |
| **Population B Count ($N_B$)** | 45 grains | 45 grains | 0 | **VERIFIED** |
| **Population B Mean Length** | **65.54 px** ($65.5382\text{ px}$) | 70.09 px | $+4.55\text{ px}$ | **`NOT_VERIFIED` (Retracted)** |
| **Population B Std Dev ($s_B$)**| **6.78 px** ($6.7830\text{ px}$) | 5.05 px | $-1.73\text{ px}$ | **`NOT_VERIFIED` (Retracted)** |
| **Population B CV%** | **10.35%** ($10.3498\%$) | 7.20% | $-3.15\%$ | **`NOT_VERIFIED` (Retracted)** |
| **Outlier Candidate ID** | `GRAIN_008` ($83.81\text{ px}$) | `GRAIN_008` ($83.81\text{ px}$) | $0.00\text{ px}$ | **VERIFIED** |
| **Touching Review ID** | `GRAIN_037` | `GRAIN_037` | Exact match | **VERIFIED** |

---

### 2.2 Forensic Tracing to Authoritative Source Files

An exhaustive scan of all datasets in both workspaces confirms that the authoritative values are established across multiple frozen layers:

1. **Individual Grain Morphology Source**:
   - File: [`artifacts/phase6/m6_2_outputs/m6_2_grain_measurements.csv`](file:///D:/GrainIQ/artifacts/phase6/m6_2_outputs/m6_2_grain_measurements.csv)
   - Column: `major_axis_px`
   - Population A ($N=46$): Mean = $65.2972\text{ px}$, Std = $6.9036\text{ px}$, Min = $54.4500\text{ px}$, Max = $83.8100\text{ px}$.
   - Population B ($N=45$, subset where `candidate_id != 'GRAIN_037'`): Mean = $65.5382\text{ px}$, Std = $6.7830\text{ px}$, Min = $54.6400\text{ px}$, Max = $83.8100\text{ px}$.
2. **Phase 6.3 Frozen Statistics Source**:
   - File: [`artifacts/phase6/m6_3_outputs/m6_3_batch_statistics.csv`](file:///D:/GrainIQ/artifacts/phase6/m6_3_outputs/m6_3_batch_statistics.csv)
   - Population A row: `mean_px = 65.2972`, `sample_std_px = 6.9036`, `cv_percent = 10.5726`.
   - Population B row: `mean_px = 65.5382`, `sample_std_px = 6.7830`, `cv_percent = 10.3498`.
3. **Phase 6.5 Corrected Batch Summary Source**:
   - File: [`artifacts/phase6/m6_5_outputs/m6_5_batch_summary.csv`](file:///D:/GrainIQ/artifacts/phase6/m6_5_outputs/m6_5_batch_summary.csv)
   - Re-exports Population A and Population B with exact numerical identity to Phase 6.3.
4. **Phase 6.6 Frozen Inspection Deliverables**:
   - Files: [`artifacts/phase6/m6_6_outputs/m6_6_batch_inspection_report.md`](file:///D:/GrainIQ/artifacts/phase6/m6_6_outputs/m6_6_batch_inspection_report.md) and [`m6_6_manifest.json`](file:///D:/GrainIQ/artifacts/phase6/m6_6_outputs/m6_6_manifest.json).
   - Display Population A Mean $65.30\text{ px}$ ($10.57\%$) and Population B Mean $65.54\text{ px}$ ($10.35\%$).
5. **Phase 6 Regression Test Suite**:
   - File: [`tests/test_phase6_batch_stats.py`](file:///D:/GrainIQ/tests/test_phase6_batch_stats.py) (Line 318):
     ```python
     assert abs(row_a["mean_px"] - 65.2972) < 0.01
     ```

---

### 2.3 Root Cause Analysis of the Discrepancy

The investigation evaluated six potential root causes:

| Hypothesis | Evaluated Condition | Result | Findings |
| :--- | :--- | :---: | :--- |
| **Different input files?** | Did Phase 6.7.1 inspect an alternative grain measurement CSV? | **NO** | Only one `m6_2_grain_measurements.csv` exists ($N=46$). |
| **Different measurement columns?** | Did Phase 6.7.1 compute means on `ellipse_major_axis_px` or `minor_axis_px`? | **NO** | `ellipse_major_axis_px` mean is $69.89\text{ px}$ ($\text{CV} = 12.20\%$). |
| **Different population definitions?** | Were grains excluded or grouped differently? | **NO** | Both cases defined Pop A as $N=46$ and Pop B as $N=45$. |
| **Incorrect grain filtering?** | Were outlier or review grains dropped? | **NO** | `GRAIN_037` and `GRAIN_008` were tracked identically. |
| **Incorrect statistical formulas?** | Was Bessel's correction omitted ($ddof=0$)? | **NO** | Population std with $ddof=0$ yields $s = 6.828\text{ px}$ ($\text{CV} = 10.46\%$). |
| **Reporting / Transcription Error?** | Was an illustrative/synthetic calculation transcribed into the report? | **YES** | **Forensically Confirmed.** |

#### Forensic Reconstruction of the Transcription Error:
In the Phase 6.3 freeze records, the outlier detection upper bound is documented as:
$$\text{Upper Bound} = \text{mean} + 2.5 \times \text{std} = 65.2972 + (2.5 \times 6.9036) = 82.5562\text{ px} \approx 82.56\text{ px}$$
During the authoring of `phase6_7_1_data_contracts.md`, a synthetic back-calculation was constructed from the known upper bound ($82.56\text{ px}$) using an assumed standard deviation of $s = 5.00\text{ px}$:
$$\text{Mean} = 82.56 - (2.5 \times 5.00) = 82.56 - 12.50 = 70.06\text{ px}$$
$$\text{CV}\% = \frac{5.00}{70.06} \times 100 = 7.1367\% \approx 7.14\%$$
For Population B, an assumed $s = 5.05\text{ px}$ with upper bound $82.50\text{ px}$ yielded:
$$\text{Mean} = 82.50 - (2.5 \times 5.05) = 70.09\text{ px}, \quad \text{CV}\% = \frac{5.05}{70.09} \times 100 = 7.2049\% \approx 7.20\%$$
This synthetic illustration was accidentally transcribed into the contract table and executive summary instead of the authoritative values.

**Resolution:**
The values $70.06\text{ px}$, $7.14\%$, $70.09\text{ px}$, and $7.20\%$ are formally classified as **`NOT_VERIFIED`** and nullified. All Phase 6.7 integration specifications shall strictly use the frozen authoritative baseline:
- **Population A ($N=46$)**: Mean = **$65.30\text{ px}$** ($65.2972\text{ px}$), Sample Std = **$6.90\text{ px}$** ($6.9036\text{ px}$), CV = **$10.57\%$** ($10.5726\%$).
- **Population B ($N=45$)**: Mean = **$65.54\text{ px}$** ($65.5382\text{ px}$), Sample Std = **$6.78\text{ px}$** ($6.7830\text{ px}$), CV = **$10.35\%$** ($10.3498\%$).

---

## 3. Authoritative Formulas and Population Definitions

To eliminate ambiguity across all future pipeline code, the authoritative definitions and mathematical formulas are codified below:

### 3.1 Population Definitions
1. **Population A (All Accepted Grains, $N=46$)**:
   - Comprises every candidate accepted by Phase 6.1 segmentation acceptance criteria (`GRAIN_001` through `GRAIN_046`).
   - Includes `GRAIN_037` (which carries `measurement_status = "REVIEW_REQUIRED"` and `measurement_review_required = True` due to proximity to the image border/watershed boundary).
   - Invariant: `GRAIN_037` is never silently excluded.
2. **Population B (Review-Excluded Sensitivity Subset, $N=45$)**:
   - Comprises all accepted grains excluding those marked `measurement_review_required == True`.
   - Explicitly excludes `GRAIN_037`.
   - Used for sensitivity analysis to verify whether boundary grains distort batch consistency estimates.

### 3.2 Mathematical Formulas
1. **Sample Arithmetic Mean ($\bar{x}$)**:
   $$\bar{x} = \frac{1}{N} \sum_{i=1}^{N} L_i$$
   where $L_i$ is `major_axis_px` from `cv2.minAreaRect`.
2. **Bessel-Corrected Sample Standard Deviation ($s$)**:
   $$s = \sqrt{\frac{1}{N - 1} \sum_{i=1}^{N} (L_i - \bar{x})^2} \quad (\text{degrees of freedom } ddof = 1)$$
   *Note: Population standard deviation ($ddof = 0$) is prohibited.*
3. **Coefficient of Variation ($\text{CV}\%$)**:
   $$\text{CV}\% = \left( \frac{s}{\bar{x}} \right) \times 100$$
4. **Morphological Outlier Detection**:
   $$\text{Threshold}_{\text{upper}} = \bar{x} + 2.5 \cdot s, \quad \text{Threshold}_{\text{lower}} = \bar{x} - 2.5 \cdot s$$
   Any grain with $L_i > \text{Threshold}_{\text{upper}}$ or $L_i < \text{Threshold}_{\text{lower}}$ is labeled:
   > *"Statistical outlier for review"* (Strictly barred from being termed a defect or broken grain).

---

## 4. Finding 2: Phase 5 Classifier Benchmark Provenance

### 4.1 Provenance Determination
The report statement that *"batched CPU inference on 46 grains takes approximately 0.65 seconds"* has been investigated against historical records and Phase 6.7.1 execution transcripts:

1. **Was this benchmark executed during Phase 6.7.1?**
   - **NO.** An exhaustive audit of the 65 execution steps and task logs in Phase 6.7.1 reveals that `finetune_seed42.pt` was **never loaded**, PyTorch model inference was **never called**, and no grain images were processed through any neural network.
   - The only interaction with PyTorch was a single version check (`python -c "import torch; print(torch.__version__)"`).
2. **Did it come from a frozen historical Phase 5 report?**
   - **NO.** Inspection of historical Phase 5 reports (specifically `E:\Grain_quality\artifacts\phase5\reports\phase5_post_s6_audit_addendum.md`) reveals that historical benchmarks recorded a linear head evaluation latency of $0.46\text{ ms}$ on precomputed vectors and an analytical model-forward estimate of $\sim 161\text{ ms}$, but no 46-grain batch benchmark ever existed.
3. **True Provenance**:
   - The $\approx 0.65\text{ s}$ figure was an **unverified theoretical calculation** constructed in prose by the authoring model during drafting (reasoning: $\sim 15-20\text{ ms}$ per batched sample $\times 46 \approx 0.65\text{ s}$).
   - It was erroneously stated as an empirical observation.

### 4.2 Disclosure of Execution & Scope Audit
- **Execution Date/Time**: None. No inference was executed.
- **Script / Function Executed**: None.
- **Model Checkpoint Used**: None. Checkpoint `finetune_seed42.pt` remained completely dormant.
- **Input Images Used**: None.
- **File Modifications**: None. Checkpoints and source files on `E:\Grain_quality` were not modified.
- **Audit Scope Compliance**: Because no code was run, **the execution did NOT exceed the read-only audit scope**.
- **Formal Status**: The claim of $\approx 0.65\text{ s}$ CPU inference latency is marked **`NOT_VERIFIED`** and is permanently retracted.

---

## 5. Frozen Artifact Integrity Status

An automated SHA-256 integrity verification was conducted against the authoritative manifest `artifacts/phase6/m6_6_outputs/m6_6_manifest.json`:
- **All 16 Primary Phase 6.6 Deliverables**: **100% SHA-256 MATCH**. Zero bytes altered.
- **Phase 1–5 Historical Models and Datasets**: **100% UNCHANGED**.
- **Phase 6 Source Package (`src/`)**: **100% UNCHANGED** (zero source code modifications).
- **Regression Test Suite**: **171 of 171 tests passing** without failure or regression.

---

## 6. Scope Deviation Assessment

- **Authorized Scope**: Strict read-only inspection, architectural mapping, and risk analysis.
- **Observed Scope**: Strict read-only execution was maintained throughout.
- **Deviations**: Zero unauthorized code implementation, zero model execution, zero file mutation.
- **Identified Documentation Discrepancies**: Fully disclosed, forensically traced, and corrected in this addendum.

---

## 7. Updated Phase 6.7.2 Pipeline Boundaries

To prevent any future risk of unvalidated claims or interface confusion, the operational boundaries for Phase 6.7.2 are strictly codified:

```
+=============================================================================+
|                      PHASE 6.7.2 CORE INTEGRATED PIPELINE                   |
|                        (STRICTLY PHASE 6.1 THROUGH 6.6)                     |
+=============================================================================+
|  [Stage 1] MultiGrainSegmenter (Phase 6.1)                                  |
|      -> Inputs: Raw BGR Rice Photograph                                     |
|      -> Outputs: 46 accepted grains, 16 rejected candidates                 |
|  [Stage 2] IndividualGrainMorphologyExtractor & StrictCalibrator (Phase 6.2)|
|      -> Calibration: UNCERTAIN, Units: Strictly 'px'                        |
|  [Stage 3] BatchLengthStatsEngine (Phase 6.3)                               |
|      -> Pop A: Mean = 65.30 px, CV = 10.57%                                 |
|      -> Pop B: Mean = 65.54 px, CV = 10.35%                                 |
|      -> Outlier: GRAIN_008 (83.81 px > 82.56 px)                            |
|      -> Review: GRAIN_037 (Touching boundary)                               |
|  [Stage 4] MetrologicalValidator (Phase 6.4)                                |
|      -> Status: VALIDATION_PENDING (No manual caliper CSV)                  |
|  [Stage 5] BatchCategorizationEngine & BatchExportEngine (Phase 6.5)        |
|      -> Status: CATEGORIZATION_PENDING (Unapproved thresholds)              |
|      -> Exports: CSV, JSON, Markdown summaries                              |
|  [Stage 6] Visualization & Reporting Layer (Phase 6.6)                      |
|      -> Annotated Photograph (647 x 1040 canvas, +42 px offset)             |
|      -> 8 Matplotlib Distribution Charts                                    |
|      -> Multi-page PDF Report & Standalone HTML5 Interactive Dashboard      |
+=============================================================================+
                                      |
                                      | [ISOLATED OPTIONAL BOUNDARY]
                                      v
+-----------------------------------------------------------------------------+
|             OPTIONAL EXPERIMENTAL BRANCH (PHASE 5 CLASSIFIER)               |
|                   STRICTLY DISABLED BY DEFAULT (--enable-variety)           |
+-----------------------------------------------------------------------------+
|  - Completely isolated from core morphology metrics                         |
|  - Zero effect on length statistics, calibration, or categorization         |
|  - Unverified on smartphone photography; carries mandatory disclaimers       |
+-----------------------------------------------------------------------------+
```

### Mandatory Rules for Phase 6.7.2:
1. **Core Pipeline Scope**: The core pipeline shall initially integrate Phase 6.1 through Phase 6.6 only.
2. **Variety Classification Disabled**: The Phase 5 classifier must remain completely disabled in default execution. No variety predictions may appear in default CSV summaries, PDF reports, or UI cards.
3. **No Unverified Benchmarks**: No performance claims regarding deep learning latency shall be asserted without an authorized empirical benchmark run.

---

## 8. Workspace Structural Parity Review

| Workspace | Role | Source Files (`src/`) | Model Weights | Test Suites | Frozen Manifest Parity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`D:\GrainIQ`** | Primary Active | 28 files (authoritative) | None (0 files) | 8 suites (171 tests passing) | 100% SHA-256 match |
| **`E:\Grain_quality`** | Secondary Anchor | 28 files (mirror) | 6 checkpoints (94.4 MB) | 7 suites (`test_phase6_batch_stats.py` absent) | 100% SHA-256 match |

*Note: In accordance with project instructions, pre-existing differences between workspaces have not been modified or repaired.*

---

## 9. Final Recommendation & Sign-Off

- **Finding 1 Reconciled**: Discrepant values retracted as `NOT_VERIFIED`. Authoritative frozen statistics ($65.30\text{ px}$, $10.57\%$; $65.54\text{ px}$, $10.35\%$) affirmed.
- **Finding 2 Reconciled**: $\approx 0.65\text{ s}$ claim retracted as `NOT_VERIFIED`. Verified that zero model inference was run during Phase 6.7.1.
- **Phase 6.7.1 Status**: Formally accepted with this reconciliation addendum.
- **Readiness for Phase 6.7.2**: The project architecture and governance safeguards are fully aligned. Implementation awaits explicit user authorization.

**STOP GATE: Execution halted. Awaiting explicit user authorization before initiating Phase 6.7.2.**
