# DhanyaDrishti AI — Phase 6.4 Statistical and Algorithmic Audit Report
## Targeted Correctness Review & Mathematical Hardening

**Milestone:** Phase 6.4 — Metrological Measurement & Segmentation Validation  
**Date:** 2026-11-04  
**Audit Scope:** Statistical methods, replicate inference, pooled repeatability, bipartite matching, and validation status isolation  
**Measurement Validation Status:** **`VALIDATION_PENDING`**  
**Segmentation Validation Status:** **`VALIDATION_PENDING`**  
**Overall Milestone Status:** **`VALIDATION_PENDING`**  

---

## 1. Executive Summary

This audit completes a targeted correctness review and mathematical hardening of the Phase 6.4 validation engine for DhanyaDrishti AI. 

Following the audit requirements:
1. **Repeated-Measurement Confidence Intervals:** Primary accuracy metrics and Student's $t$ confidence intervals are now computed strictly at the independent grain level ($K$ unique physical grains, $df = K - 1$), eliminating pseudoreplication and inappropriate division of replicate standard deviations by $\sqrt{K}$. Replicate-level variability is reported separately.
2. **Pooled Repeatability Standard Deviation:** The repeatability engine now implements degrees-of-freedom-weighted pooled within-grain variance, rigorously supporting unequal replicate counts per grain.
3. **Optimal Bipartite Matching:** The instance segmentation evaluation engine has been upgraded from descending-IoU greedy matching to global maximum-weight bipartite assignment via `scipy.optimize.linear_sum_assignment` (Jonker-Volgenant / Hungarian algorithm), eliminating greedy suboptimality.
4. **Synthetic vs. Empirical Status Isolation:** The master validator enforces strict isolation: synthetic test workflows record `synthetic_execution_status = "SYNTHETIC_TEST_PASS"`, while empirical measurement and segmentation validation statuses strictly remain **`VALIDATION_PENDING`**.
5. **Terminology Rectification:** The misleading phrase "unbiased statistical error metrics" was replaced with precise descriptions distinguishing descriptive error summary norms (MAE, RMSE) from unbiased inferential estimators (mean signed bias, Bessel-corrected variance).

All 36 dedicated Phase 6.4 tests and all 120 regression tests across Phase 6 passed with a 100% pass rate.

---

## 2. Detailed Technical Findings & Resolutions

### Issue 1: Repeated-Measurement Confidence Intervals & Grain-Level Accuracy
- **Prior Implementation Deficiency:** Replicate measurements on the same grain were collected in `pairs`. When computing confidence intervals, the sample standard deviation across all $n$ raw replicate observations was computed and divided by $\sqrt{n_{unique}}$, which lacked a statistically derived justification and mixed within-grain and between-grain variance components.
- **Root Cause:** Pseudoreplication. Replicate caliper measurements of the same grain share the same automated prediction $x_{auto, k}$ and the same underlying physical grain dimensions, causing within-grain errors to be correlated.
- **Audit Resolution:**
  - Raw replicate records are preserved in `pairs` without alteration.
  - For each unique physical grain $k \in \{1, \dots, K\}$, the unbiased manual ground truth is established as the mean of its $R_k \ge 1$ caliper replicates:
    $$\bar{x}_{manual, k} = \frac{1}{R_k} \sum_{r=1}^{R_k} x_{manual, k, r}$$
  - Primary accuracy metrics (MAE, Median AE, RMSE, Mean Signed Bias) are evaluated strictly on the $K$ independent grain errors $e_k = x_{auto, k} - \bar{x}_{manual, k}$.
  - The sample standard deviation of grain errors $s_e$ is computed with Bessel correction ($ddof=1$, $df = K - 1$):
    $$s_e = \sqrt{\frac{1}{K - 1} \sum_{k=1}^K (e_k - \bar{e})^2}$$
  - The standard error of the mean bias is derived strictly from the $K$ independent grains:
    $$\text{SE}(\bar{e}) = \frac{s_e}{\sqrt{K}}$$
  - The 95% two-sided confidence interval on bias uses Student's $t$-distribution with $df = K - 1$:
    $$\text{CI}_{95\%} = \bar{e} \pm t_{crit, 0.975, df=K-1} \cdot \frac{s_e}{\sqrt{K}}$$
  - Within-grain replicate variability is computed and reported in a separate container (`replicate_variability_mm`).

---

### Issue 2: Degrees-of-Freedom-Weighted Pooled Repeatability
- **Prior Implementation Deficiency:** In `caliper_io.py`, pooled repeatability standard deviation was computed as the unweighted root-mean-square of within-grain sample standard deviations:
  $$s_{pooled, unweighted} = \sqrt{\frac{1}{M} \sum_{k=1}^M s_k^2}$$
  This implicitly assumed equal replicate counts per grain and gave equal weight to variances derived from different sample sizes.
- **Audit Resolution:**
  - Implemented degrees-of-freedom-weighted pooled within-grain variance:
    $$s_{pooled}^2 = \frac{\sum_{k: n_k > 1} (n_k - 1) s_k^2}{\sum_{k: n_k > 1} (n_k - 1)} = \frac{\sum_{k: n_k > 1} \sum_{r=1}^{n_k} (x_{k, r} - \bar{x}_k)^2}{\sum_{k: n_k > 1} (n_k - 1)}$$
  - The pooled repeatability standard deviation is:
    $$s_{pooled} = \sqrt{s_{pooled}^2}$$
  - For equal replicate counts ($n_k = m$), this formula exactly reduces to the standard equal-sample pooled standard deviation.
  - For unequal replicate counts (e.g., Grain 1 measured 2 times, Grain 2 measured 4 times), it properly weights each grain's variance by its degrees of freedom $df_k = n_k - 1$.
  - Added unit tests verifying both equal and unequal replicate calculations.

---

### Issue 3: Suboptimality of Greedy Matching vs. Optimal Bipartite Assignment
- **Analysis of Greedy Suboptimality:**
  - Descending-IoU greedy matching sorts all candidate pairs by IoU and commits greedily to the highest score.
  - **Counterexample Proving Suboptimality:**
    Suppose two predicted instances ($P_0, P_1$) and two ground-truth instances ($G_0, G_1$) have IoU matrix at threshold $\tau = 0.50$:
    $$\mathbf{W} = \begin{pmatrix} \text{IoU}(P_0, G_0) & \text{IoU}(P_0, G_1) \\ \text{IoU}(P_1, G_0) & \text{IoU}(P_1, G_1) \end{pmatrix} = \begin{pmatrix} 0.80 & 0.75 \\ 0.70 & 0.00 \end{pmatrix}$$
    - **Greedy Assignment:**
      1. Chooses $(P_0, G_0)$ with IoU $= 0.80$.
      2. $P_0$ and $G_0$ are removed from consideration.
      3. Remaining pair: $(P_1, G_1)$ with IoU $= 0.00 < 0.50$. Rejected.
      4. **Greedy Result:** $TP = 1, FP = 1, FN = 1$. Total matched IoU $= 0.80$. $F_1 = 0.50$.
    - **Optimal Maximum-Weight Assignment:**
      1. Assigns $(P_0, G_1)$ with IoU $= 0.75 \ge 0.50$ and $(P_1, G_0)$ with IoU $= 0.70 \ge 0.50$.
      2. Both pairs meet the threshold.
      3. **Optimal Result:** $TP = 2, FP = 0, FN = 0$. Total matched IoU $= 1.45$. $F_1 = 1.00$.
- **Audit Resolution:**
  - Upgraded `evaluate_instance_segmentation` to use `scipy.optimize.linear_sum_assignment`.
  - Constructed a utility matrix where valid matches ($\text{IoU} \ge \tau$) receive a cardinality bonus ($2.0 + \text{IoU}_{i, j}$), while sub-threshold entries receive $0.0$:
    $$U_{i, j} = \begin{cases} 2.0 + \text{IoU}_{i, j} & \text{if } \text{IoU}_{i, j} \ge \tau \\ 0.0 & \text{otherwise} \end{cases}$$
  - Because any valid match contributes $\ge 2.0$, global maximum cardinality ($TP$) strictly takes precedence over sub-cardinal matchings, and total IoU is maximized among maximum-cardinality matchings.
  - Each prediction and each ground-truth instance is matched at most once.
  - Preserved standard definitions:
    $$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}, \quad \text{Count Error}_{rel} = \frac{|N_{pred} - N_{gt}|}{N_{gt}}$$
  - Added test `test_segmentation_greedy_suboptimal_vs_optimal_bipartite` mathematically proving the superiority of the optimal solver over greedy matching.

---

### Issue 4: Synthetic vs. Empirical Validation Status Isolation
- **Prior Implementation Risk:** In synthetic test fixtures, passing mock caliper data and valid calibration to `execute_validation` could return `overall_phase6_4_status = "VALIDATED"`.
- **Audit Resolution:**
  - Added explicit parameter `is_synthetic: bool = False` to `MetrologicalValidator.execute_validation`.
  - When `is_synthetic = True`:
    - Algorithmic execution runs to verify pipeline logic and calculations.
    - If successful, sets `synthetic_execution_status = "SYNTHETIC_TEST_PASS"`.
    - Empirical validation statuses are **strictly locked** to `VALIDATION_PENDING`:
      - `measurement_validation_status = "VALIDATION_PENDING"`
      - `segmentation_validation_status = "VALIDATION_PENDING"`
      - `overall_phase6_4_status = "VALIDATION_PENDING"`
    - Explicit governance note recorded:
      > *"Synthetic test pipeline executed with status 'SYNTHETIC_TEST_PASS'. Under strict project governance, synthetic test runs cannot promote empirical milestone status; empirical measurement and segmentation validation remain strictly VALIDATION_PENDING pending verified real-world independent ground-truth data."*
  - Added dedicated test `test_synthetic_test_pass_cannot_promote_empirical_status`.

---

### Issue 5: Terminology and Reporting Tiers
- **Prior Terminology:** "Unbiased statistical error metrics."
- **Correction:** MAE and RMSE are non-linear summary statistics (norms $L_1$ and $L_2$). In general, sample RMSE is a biased estimator of population standard deviation due to Jensen's inequality ($\mathbb{E}[\sqrt{X}] \le \sqrt{\mathbb{E}[X]}$), and MAE summarizes absolute dispersion. Only the sample mean signed error (bias) $\bar{e}$ is an unbiased estimator of population mean error.
- **Terminology Replaced:** The codebase and reports now refer to:
  > *"Descriptive and inferential error metrics (mean signed bias, Bessel-corrected standard deviation, Student's t 95% confidence intervals, and MAE/RMSE error summaries)."*
- **Four Distinct Operational Verification Tiers:**
  1. **Software Implementation & Unit-Test Success:** Confirms the Python services, schema parsers, and algorithms pass all unit tests (36/36).
  2. **Synthetic Pipeline Execution:** Confirms end-to-end data pipelines function on mock inputs (`SYNTHETIC_TEST_PASS`).
  3. **Empirical Metrological Validation:** Evaluates real digital caliper measurements against image measurements (**`VALIDATION_PENDING`**).
  4. **Empirical Segmentation Validation:** Evaluates real instance segmentation masks against automated segmenter (**`VALIDATION_PENDING`**).

---

## 3. Files Inspected and Modified

The following files were inspected, corrected, and mirrored across active workspace (`d:\GrainIQ`) and secondary repository (`E:\Grain_quality`):

| File Path | Nature of Changes |
| :--- | :--- |
| `src/validation/metrics.py` | Implemented grain-level aggregation, independent grain means, $df = K - 1$ Student's t CI, separate replicate variability reporting, updated docstrings and terminology. |
| `src/validation/caliper_io.py` | Implemented degrees-of-freedom-weighted pooled repeatability variance $\sum (n_k - 1) s_k^2 / \sum (n_k - 1)$, supporting unequal replicate counts per grain. |
| `src/validation/segmentation_eval.py` | Replaced greedy descending-IoU matching with maximum-weight bipartite assignment via `scipy.optimize.linear_sum_assignment` with cardinality bonus ($2.0 + \text{IoU}$). |
| `src/validation/validator.py` | Added `is_synthetic` parameter, `synthetic_execution_status` field, and governance gating preventing synthetic data from promoting empirical status. |
| `tests/test_phase6_validation.py` | Added 4 new tests: unequal replicate counts in metrics, unequal replicate pooled repeatability in caliper I/O, greedy suboptimality vs. optimal bipartite test, and synthetic status isolation test (total: 36 tests). |
| `artifacts/phase6/m6_4_outputs/m6_4_validation_summary.json` | Updated summary JSON with `synthetic_execution_status: null` and explicit `VALIDATION_PENDING` empirical statuses. |
| `artifacts/phase6/reports/measurement_validation_report.md` | Re-verified and updated measurement validation report. |
| `artifacts/phase6/reports/phase6_4_implementation_report.md` | Updated test inventory (36/36 dedicated, 120/120 regression), rectified terminology, and documented verification tiers. |
| `artifacts/phase6/reports/phase6_4_statistical_algorithmic_audit.md` | This formal audit report documenting the findings and mathematical solutions. |

---

## 4. Automated Test Results

All tests were executed using Python 3.11 (`py -3.11`) and pytest.

### A. Phase 6.4 Dedicated Test Suite (`tests/test_phase6_validation.py`)
- `TestPairedObservation`: 3 passed (valid creation, negative dimensions, infinite values).
- `TestComputeMetrologicalMetrics`: 10 passed (analytical correctness, sklearn MAE/RMSE agreement, Bessel std, Student's t 95% CI on independent grain means, provisional target disclaimer, small sample warning, replicate handling, unequal replicate counts handling, $N=1$ guard, empty raises).
- `TestCaliperIO`: 7 passed (file not found, empty file, missing mandatory columns, non-numeric/negative filtering, inverted width/length warning, equal replicate pooled std, unequal replicate degrees-of-freedom-weighted pooled std).
- `TestPairingEngine`: 6 passed (UNCERTAIN gating, FAILED/ABSENT gating, zero/missing scale gating, VALID scale conversion, replicate preservation, invalid status filtering).
- `TestSegmentationEvaluation`: 7 passed (mask IoU, contour IoU, missing GT pending status, perfect matching, bipartite competition, greedy suboptimality vs. optimal bipartite demonstration, sub-threshold IoU rejection).
- `TestMetrologicalValidator`: 3 passed (missing data returns VALIDATION_PENDING, synthetic test records SYNTHETIC_TEST_PASS without promoting empirical status, simulated empirical workflow).
- **Subtotal Phase 6.4: 36 / 36 Passed (100% Pass Rate)**

### B. Full Phase 6 Test Suite Regression Check
Executing all Phase 6 test suites concurrently:
- `tests/test_phase6_multi_segmenter.py` (Phase 6.1 Multi-Segmenter): 19 passed
- `tests/test_phase6_morphology.py` (Phase 6.2 Morphology Extractor): 10 passed
- `tests/test_phase6_calibration.py` (Phase 6.2 Strict Calibration): 18 passed
- `tests/test_phase6_batch_stats.py` (Phase 6.3 Batch Statistics & CSVs): 32 passed
- `tests/test_phase6_visualization.py` (Phase 6.3 Visualizations): 5 passed
- `tests/test_phase6_validation.py` (Phase 6.4 Metrological Validation Engine): 36 passed
- **Total Phase 6 Test Count: 120 / 120 Passed (100% Pass Rate, 0 Failures, 0 Regressions)**

---

## 5. Confirmation of Status Isolation & Preservation Verification

1. **Status Isolation Confirmed:** Synthetic test runs set `synthetic_execution_status = "SYNTHETIC_TEST_PASS"` and cannot promote empirical milestone status. In `artifacts/phase6/m6_4_outputs/m6_4_validation_summary.json`, `measurement_validation_status`, `segmentation_validation_status`, and `overall_phase6_4_status` strictly remain **`VALIDATION_PENDING`**.
2. **Phase 1–5 Preservation:** Checkpoints, split manifests, and Phase 1–5 historical inspection results remain bit-for-bit unchanged.
3. **Phase 6.1–6.3 Preservation:** Phase 6.1 candidate segmentations, Phase 6.2 morphology tables, and Phase 6.3 batch statistics and visualizations are completely unaltered.
4. **Development Image Segregation:** The WhatsApp photograph is strictly segregated as an exploratory development artifact and is not used as an independent validation image.
5. **No Assumed Dimensions or mm Values:** Coin diameter remains unconfirmed; physical conversion to millimeters remains strictly gated under state `UNCERTAIN`.
6. **No Fabricated Ground Truth:** No synthetic values have been written into real data directories to simulate empirical validation.

---

## 6. Remaining Limitations & Outstanding Data Requirements

Empirical validation of Phase 6.4 cannot be finalized until the following physical ground-truth datasets are provided:
1. **Physical Caliper Ground Truth:** A certified CSV file (`data/validation/manual_caliper_measurements.csv`) containing $\ge 30$ distinct physical grains measured with a calibrated digital vernier caliper ($\pm 0.01\text{ mm}$ resolution) following the protocol in `data/validation/README.md`.
2. **Independently Calibrated Image:** A new validation photograph captured under controlled coplanar lighting with a verified physical reference standard to establish a `VALID` calibration scale (`pixels_per_mm`).
3. **Instance Segmentation Ground Truth:** Manually delineated instance masks or contour coordinates for each grain in the validation photograph.

---

## 7. Governance Boundary & Milestone Hold

- Formal milestone acceptance of Phase 6.4 is **NOT** declared.
- Phase 6.5 (Batch Quality Categorization & Export Engine) has **NOT** commenced.
- Execution is stopped. Awaiting explicit user approval before any further milestone progression.

