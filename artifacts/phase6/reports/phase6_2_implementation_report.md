# DhanyaDrishti AI — Phase 6.2 Implementation Report

**Milestone:** Phase 6.2 — Individual Grain Morphological Measurement & Strict Calibration Gating  
**Author:** DhanyaDrishti AI Engineering Team  
**Date:** 2026-11-03  
**Status:** COMPLETE & VALIDATED  
**Language/Runtime:** Python 3.11+ exclusively  

---

## 1. Executive Summary & Objective

Phase 6.2 builds directly upon the approved Phase 6.1 multi-grain segmentation outputs to perform rotation-independent geometric feature extraction for each accepted rice grain, while enforcing strict physical calibration gating.

### Core Objectives Achieved
1. **Rotation-Independent Measurement Extraction:** Implemented OpenCV-based minimum-area bounding box (`cv2.minAreaRect`) as the primary length and width estimator, supported by secondary ellipse fitting (`cv2.fitEllipse`) for all 46 accepted rice grain contours.
2. **Strict Calibration Gating:** Enforced a zero-assumption physical calibration gate. Because the user has not provided an explicitly confirmed physical coin diameter, the calibration engine operates in default **PIXEL-ONLY** mode (`CalibrationState.UNCERTAIN`).
3. **Zero-Imputation Safeguard:** All physical millimeter-denominated measurements (`major_axis_mm`, `minor_axis_mm`, `area_mm2`, `perimeter_mm`) are strictly withheld and populated as `null` / empty, completely eliminating accidental zero-imputation or false precision.
4. **Candidate Review Qualification:** Out of 46 accepted grains, 45 grains are categorized as `MEASURED`. Exactly 1 candidate (`GRAIN_037`) carries `is_touching_ambiguous = True` from Phase 6.1 and is categorized as `REVIEW_REQUIRED` with `measurement_review_required = True`. Zero candidates are degenerate or invalid.
5. **Comprehensive Verification:** Passed **28/28 unit tests (100%)** covering geometric invariance, rotation stability, degenerate contours, calibration states, and CLI parameter guards, alongside 19/19 passing Phase 6.1 regression tests.

---

## 2. Implementation Artifacts Created & Modified

| File Path | Component | Description |
| :--- | :--- | :--- |
| `src/calibration/calibrator.py` | Calibration Engine | Implemented `StrictCalibrator`, `StrictCalibrationResult`, and `CalibrationState` enum (`VALID`, `UNCERTAIN`, `FAILED`, `ABSENT`), while preserving legacy `CoinCalibrator` and `CalibrationResult`. |
| `src/calibration/__init__.py` | Calibration Module | Exported `StrictCalibrator`, `StrictCalibrationResult`, and `CalibrationState`. |
| `src/morphology/extractor.py` | Morphology Engine | Implemented `IndividualGrainMorphologyExtractor`, `SingleGrainRecord` (27 schema fields), and `draw_phase6_measurement_overlay()`. Preserved legacy `GrainMorphology` and `MorphologyExtractor`. |
| `src/morphology/__init__.py` | Morphology Module | Exported `IndividualGrainMorphologyExtractor`, `SingleGrainRecord`, and `draw_phase6_measurement_overlay`. |
| `tests/test_phase6_morphology.py` | Unit Test Suite | 10 test cases verifying rotation invariance (0°, 45°, 90°), ellipse fitting agreement, degenerate geometry handling, and review flags. |
| `tests/test_phase6_calibration.py` | Unit Test Suite | 18 test cases validating calibration states, CLI parameter guards (zero, negative, NaN, Inf, non-numeric), zero-imputation prevention, and Phase 6.1 integration. |
| `scripts/run_phase6_2.py` | Execution Driver | CLI driver executing end-to-end Phase 6.2 measurement and generating output deliverables. |
| `artifacts/phase6/m6_2_outputs/m6_2_grain_measurements.csv` | Output Deliverable | Authoritative CSV containing 46 grain measurement records across 27 fields. |
| `artifacts/phase6/m6_2_outputs/m6_2_calibration_summary.json` | Output Deliverable | Machine-readable calibration audit log detailing calibration state, detected coin pixel radius/center, and physical status. |
| `artifacts/phase6/m6_2_outputs/m6_2_measurement_summary.json` | Output Deliverable | Machine-readable batch measurement audit log summarizing counts, estimators, conventions, and review requirements. |
| `artifacts/phase6/m6_2_outputs/m6_2_measurement_overlay.png` | Output Deliverable | Annotated RGB visualization showing rotated bounding boxes, major axis lines, candidate IDs, dimensions in px, and review highlights. |

---

## 3. Input Artifact Paths & Provenance

The Phase 6.2 engine consumes the immutable outputs produced during Phase 6.1:

- **Reference Image:** `Dataset/WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg`
  - Dimensions: $942 \times 647$ pixels, 3 channels (BGR).
- **Approved Phase 6.1 Audit Log:** `artifacts/phase6/m6_1_outputs/m6_1_candidate_audit_log.csv`
  - Total Candidates: 56
  - Accepted Candidates: 46 (`GRAIN_001` to `GRAIN_046`)
  - Rejected Candidates: 10 (`REJ_001` to `REJ_010`)
  - Detected Reference Coin: Detected at center $(x=342, y=798)$, radius $r = 103\text{ px}$ (diameter $206\text{ px}$), circularity $0.8951$.
  - Provenance: Bit-for-bit reproducible contour generation verified through `MultiGrainSegmenter.segment()`.

---

## 4. Morphological Measurement Methodology & Mathematical Formulations

To ensure robust morphological quantification regardless of grain orientation in the photograph, the extractor implements rotation-invariant geometric algorithms:

### 4.1 Primary Estimator: Minimum-Area Oriented Bounding Rectangle
For each candidate contour $C = \{(x_i, y_i)\}_{i=1}^N$:
$$\text{Box}_{\text{min}} = \text{cv2.minAreaRect}(C) = ((x_c, y_c), (w, h), \theta)$$
The primary morphological dimensions are assigned strictly rotation-independently:
$$\text{major\_axis\_px} = \max(w, h)$$
$$\text{minor\_axis\_px} = \min(w, h)$$
$$\text{aspect\_ratio} = \frac{\text{major\_axis\_px}}{\text{minor\_axis\_px}} \quad (\ge 1.0)$$

### 4.2 Secondary Comparison Estimator: Fitted Ellipse
When contour $C$ contains at least 5 non-collinear points ($N \ge 5$), an algebraic direct least-squares ellipse fit is computed via `cv2.fitEllipse(C)`:
$$\text{ellipse\_major\_axis\_px} = \max(d_1, d_2)$$
$$\text{ellipse\_minor\_axis\_px} = \min(d_1, d_2)$$
If $N < 5$ or matrix inversion is singular, secondary values default safely to `None`.

### 4.3 Contour Moments and Geometric Invariants
- **Centroid Coordinates:** Computed from spatial moments:
  $$m_{pq} = \sum_{x} \sum_{y} x^p y^q I(x, y), \quad x_c = \frac{m_{10}}{m_{00}}, \quad y_c = \frac{m_{01}}{m_{00}}$$
- **Contour Area:** $\text{area\_px} = m_{00} = \text{cv2.contourArea}(C)$ (Green's theorem).
- **Contour Perimeter:** $\text{perimeter\_px} = \text{cv2.arcLength}(C, \text{closed}=\text{True})$.
- **Circularity / Isoperimetric Quotient:**
  $$\text{circularity} = \frac{4 \pi \cdot \text{area\_px}}{(\text{perimeter\_px})^2}$$
- **Solidity:** Ratio of contour area to its convex hull area:
  $$\text{solidity} = \frac{\text{area\_px}}{\text{cv2.contourArea}(\text{cv2.convexHull}(C))}$$
- **Extent:** Ratio of contour area to axis-aligned bounding box area:
  $$\text{extent} = \frac{\text{area\_px}}{w_{\text{bbox}} \cdot h_{\text{bbox}}}$$

### 4.4 Orientation Angle Standardization
The major axis orientation angle $\theta_{\text{orient}}$ is standardized relative to the horizontal $x$-axis in the half-open interval $[-90.0^\circ, 90.0^\circ)$:
$$\theta_{\text{orient}} = \begin{cases} 
\theta_{\text{box}} + 90^\circ & \text{if } w < h \\
\theta_{\text{box}} & \text{if } w \ge h
\end{cases}$$
followed by periodic range mapping into $[-90.0^\circ, 90.0^\circ)$. A horizontal grain evaluates to $\approx 0^\circ$, a vertical grain evaluates to $\pm 90^\circ$, and an upward-sloping diagonal grain evaluates to $+45^\circ$.

---

## 5. Strict Calibration Gating & Default Pixel-Only Enforcement

### 5.1 Reference Object Detection Audit
The image contains a circular reference coin candidate:
- **Detected Center:** $(x=342, y=798)$
- **Detected Radius:** $103\text{ px}$
- **Detected Diameter:** $206.0\text{ px}$
- **Circularity:** $0.8951$ ($\ge 0.75$ circularity threshold)

### 5.2 Calibration Decision Logic
Under Phase 6 v2.2 specifications:
1. Coin denomination or physical diameter must **never be inferred** from visual appearance or regional currency assumptions.
2. The calibration engine strictly requires an explicit, user-confirmed physical diameter in millimeters (`--reference-diameter-mm`).
3. When `--reference-diameter-mm` is omitted (default execution), calibration status transitions to:
   $$\text{status} = \text{CalibrationState.UNCERTAIN}$$
   $$\text{physical\_units\_available} = \text{False}$$
   $$\text{pixels\_per\_mm} = \text{None}$$
4. **Zero-Imputation Safeguard:** All millimeter fields are strictly populated as `None` (rendered as empty entries in CSV). Physical dimensions are never imputed with $0.0$, unverified assumptions, or arbitrary scale factors.

---

## 6. Candidate Processing & Review Qualification

The Phase 6.2 morphology extractor processed all 46 accepted grain candidates identified by Phase 6.1:

| Metric | Count | Percentage | Status Note |
| :--- | :---: | :---: | :--- |
| **Total Candidates Evaluated** | 46 | 100.0% | `GRAIN_001` through `GRAIN_046` |
| **Successfully Measured** | 45 | 97.8% | `measurement_status = "MEASURED"`, `measurement_review_required = False` |
| **Review Required** | 1 | 2.2% | `measurement_status = "REVIEW_REQUIRED"`, `measurement_review_required = True` |
| **Invalid / Degenerate** | 0 | 0.0% | Zero candidates suffered from contour degeneracy or negative dimensions |

### Candidate Requiring Review: `GRAIN_037`
- **Candidate ID:** `GRAIN_037`
- **Centroid:** $(x=428.53, y=503.06)$
- **Dimensions:** $\text{Major} = 54.45\text{ px}$, $\text{Minor} = 15.56\text{ px}$, $\text{Area} = 596.5\text{ px}$, $\text{Aspect Ratio} = 3.500$
- **Root Cause:** As established in the approved Phase 6.1 output reconciliation, `GRAIN_037` lies along a subtle watershed partition ridge where morphological separation occurred adjacent to a discarded touching candidate. Because its `is_touching_ambiguous` flag is `True`, Phase 6.2 automatically sets `measurement_review_required = True`.
- **Handling:** `GRAIN_037` is fully measured geometrically, but highlighted in yellow on the measurement overlay and explicitly flagged for visual verification during Phase 6.4 manual validation.

---

## 7. Unit Test Suite Results

Two dedicated unit test suites were developed and executed to ensure robust mathematical and operational reliability:

### 7.1 `tests/test_phase6_morphology.py` (10 Tests — 100% Pass)
- `test_horizontal_grain_dimensions`: Confirms length $\approx 100\text{ px}$, width $\approx 30\text{ px}$, angle $\approx 0^\circ$.
- `test_vertical_grain_dimensions`: Confirms length $\approx 100\text{ px}$, width $\approx 30\text{ px}$, angle $\approx \pm 90^\circ$.
- `test_rotated_45_deg`: Confirms rotation invariance under $45^\circ$ diagonal tilt.
- `test_rotation_invariance_exhaustive`: Rotates an elliptical contour across $0^\circ, 30^\circ, 60^\circ, 90^\circ, 120^\circ, 150^\circ$ and asserts length and width vary $< 1.5\%$.
- `test_secondary_ellipse_fitting`: Asserts secondary ellipse dimensions agree with minAreaRect within expected envelope.
- `test_small_contour_insufficient_for_ellipse`: Asserts contours with $< 5$ points safely set ellipse dimensions to `None`.
- `test_touching_ambiguous_review_flag`: Confirms `is_touching_ambiguous = True` triggers `measurement_review_required = True`.
- `test_degenerate_zero_area_contour`: Confirms degenerate contours receive `INVALID_CONTOUR` without crashing.
- `test_physical_scaling_applied_when_valid`: Confirms millimeter conversion when calibration is `VALID`.
- `test_physical_scaling_withheld_when_uncertain`: Confirms all physical measurements are `None` when calibration is `UNCERTAIN`.

### 7.2 `tests/test_phase6_calibration.py` (18 Tests — 100% Pass)
- `test_no_coin_detected_gives_absent`: Confirms `ABSENT` status when no coin is present.
- `test_low_circularity_gives_failed`: Confirms `FAILED` status when circularity is $< 0.75$.
- `test_uncertain_when_diameter_omitted`: Confirms `UNCERTAIN` status in default pixel-only mode.
- `test_valid_calibration_with_confirmed_diameter`: Confirms `VALID` status and accurate `pixels_per_mm`.
- `test_zero_diameter_raises_validation_error`: Asserts CLI validation rejects $\le 0$ diameter.
- `test_negative_diameter_raises_validation_error`: Asserts CLI validation rejects negative diameter.
- `test_nan_diameter_raises_validation_error`: Asserts CLI validation rejects NaN.
- `test_inf_diameter_raises_validation_error`: Asserts CLI validation rejects Inf.
- `test_non_numeric_diameter_raises_validation_error`: Asserts CLI validation rejects non-numeric strings.
- `test_plausible_coin_diameter_bounds`: Validates warning trigger outside $[10\text{ mm}, 50\text{ mm}]$.
- `test_scale_point_safeguard`: Validates coordinate scaling safeguards.
- `test_scale_length_safeguard`: Validates length scaling safeguards.
- `test_scale_area_safeguard`: Validates area scaling safeguards.
- `test_never_infer_denomination`: Enforces zero assumption of coin denomination.
- `test_zero_imputation_prevented`: Verifies zero-imputation is strictly prevented.
- `test_phase6_1_integration_default_uncertain`: Verifies integration with Phase 6.1 reference image coin.
- `test_phase6_1_integration_with_explicit_diameter`: Verifies integration with an explicitly supplied diameter ($25.0\text{ mm}$).
- `test_serialization_dictionary`: Verifies JSON serialization of calibration result.

### 7.3 Complete Test Verification Summary
```text
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-8.4.2, pluggy-1.6.0
rootdir: d:\GrainIQ
collected 28 items

tests/test_phase6_morphology.py ..........                               [ 35%]
tests/test_phase6_calibration.py ..................                      [100%]

============================== 28 passed in 1.55s ==============================
```
Phase 6.1 regression test suite (`tests/test_phase6_multi_segmenter.py`) was also re-executed and passed **19/19 tests (100%)**.

---

## 8. Sample Measurement Table

The table below presents morphological measurements for the first 10 accepted candidates along with candidate `GRAIN_037` (`REVIEW_REQUIRED`). All physical dimensions are strictly `None` (pixel-only mode):

| Candidate ID | Status | Major (px) | Minor (px) | Aspect Ratio | Area (px) | Circularity | Solidity | Orientation | Ellipse Major (px) | Ellipse Minor (px) | Physical Units |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GRAIN_001` | MEASURED | 60.77 | 18.03 | 3.371 | 833.0 | 0.5105 | 0.9365 | $+34.38^\circ$ | 65.87 | 17.63 | None |
| `GRAIN_002` | MEASURED | 54.64 | 19.97 | 2.736 | 833.0 | 0.5913 | 0.9455 | $+56.31^\circ$ | 58.38 | 19.85 | None |
| `GRAIN_003` | MEASURED | 62.68 | 15.53 | 4.036 | 764.0 | 0.4597 | 0.9233 | $-56.31^\circ$ | 67.45 | 15.56 | None |
| `GRAIN_004` | MEASURED | 80.71 | 18.66 | 4.326 | 1110.0 | 0.3777 | 0.9013 | $-28.93^\circ$ | 88.35 | 17.96 | None |
| `GRAIN_005` | MEASURED | 59.32 | 18.80 | 3.156 | 823.5 | 0.5054 | 0.9222 | $-38.29^\circ$ | 60.28 | 18.08 | None |
| `GRAIN_006` | MEASURED | 72.00 | 16.10 | 4.472 | 963.5 | 0.4294 | 0.9418 | $+63.43^\circ$ | 81.35 | 16.06 | None |
| `GRAIN_007` | MEASURED | 63.00 | 18.00 | 3.500 | 943.0 | 0.5379 | 0.9627 | $0.00^\circ$ | 65.92 | 19.03 | None |
| `GRAIN_008` | MEASURED | 83.81 | 17.50 | 4.788 | 1156.0 | 0.4090 | 0.9402 | $-54.73^\circ$ | 93.69 | 17.55 | None |
| `GRAIN_009` | MEASURED | 70.80 | 16.87 | 4.198 | 935.5 | 0.4416 | 0.9440 | $-78.69^\circ$ | 77.00 | 16.33 | None |
| `GRAIN_010` | MEASURED | 79.50 | 18.58 | 4.280 | 1182.5 | 0.4511 | 0.9318 | $-8.43^\circ$ | 90.83 | 18.42 | None |
| `GRAIN_037` | **REVIEW_REQUIRED** | 54.45 | 15.56 | 3.500 | 596.5 | 0.4790 | 0.9149 | $+45.00^\circ$ | 56.02 | 14.63 | None |

---

## 9. Known Limitations & Edge Cases

1. **2D Orthographic Assumption:** Measurements represent 2D planar projections of 3D ellipsoidal grains. Any grain resting at an inclined tilt or curved out-of-plane may have its major axis slightly underestimated.
2. **Raster Discretization Faceting:** Discrete pixel rasterization at $45^\circ$ angles can introduce slight bounding box orientation jitter ($\approx 1^\circ - 3^\circ$), although length and width dimensions remain stable within $< 1.5\%$.
3. **Primary vs Secondary Estimator Divergence:** For slender grains with pointed tips, `cv2.fitEllipse` tends to overestimate the major axis relative to `cv2.minAreaRect` (e.g., $93.69\text{ px}$ vs $83.81\text{ px}$ on `GRAIN_008`) because the algebraic direct least-squares fit compensates for tapering ends. As specified in the plan, `cv2.minAreaRect` is maintained as the authoritative primary metric.
4. **Partition Boundary Sensitivity:** Grains segmented via watershed partition lines may have slight planar boundary clipping. This is properly quarantined by the `is_touching_ambiguous` qualification mechanism.

---

## 10. Strict Preservation & Integrity Confirmation

- **Phase 1–5 Preservation:** Zero Phase 1–5 models, split manifests, datasets, training scripts, or Stage 6 reports were touched, retrained, or altered.
- **Phase 6.1 Preservation:** Zero Phase 6.1 code, thresholds, masks, candidate logs (`m6_1_candidate_audit_log.csv`), or overlays were altered.
- **Language Integrity:** The entire implementation is written in Python 3.11+. No migration to C++ was performed.
- **Milestone Gating:** Phase 6.2 execution stopped strictly at its boundary. No Phase 6.3 batch length statistics, histograms, or density plots have been implemented or generated.

---

## 11. Explicit Disclaimer & Next Phase Gate

> [!IMPORTANT]
> **Physical Measurement Accuracy Disclaimer:**  
> All physical morphological dimensions remain **strictly unvalidated** at this stage. Until physical caliper ground truth measurements are collected and compared during **Phase 6.4 (Manual Caliper Validation)**, all pixel-to-millimeter conversions and morphological dimensions must be treated as provisional engineering observations and cannot be used for commercial rice quality grading.

### Recommended Next Steps (Subject to User Review)
1. User reviews the Phase 6.2 deliverables (`m6_2_grain_measurements.csv`, `m6_2_calibration_summary.json`, `m6_2_measurement_summary.json`, `m6_2_measurement_overlay.png`).
2. Upon formal approval of Phase 6.2, authorize progression to **Phase 6.3 (Batch Length Consistency Analysis & Distribution Visualizations)**.

