# DhanyaDrishti AI — Phase 6.7.1 Data Contracts & End-to-End Pipeline Data Flow

**Milestone:** Phase 6.7.1 — Pre-Integration Audit & System Architecture Discovery  
**Audit Date:** 2026-11-07  
**Governance Authority:** Approved Phase 6 Plan Version 2.2; Phase 6.6 Final Reconciliation and Freeze  
**Operating Mode:** STRICT READ-ONLY AUDIT  
**Workspaces:** `D:\GrainIQ` (Primary), `E:\Grain_quality` (Secondary)

---

## 1. End-to-End Pipeline Flow Diagram

```
+-------------------------------------------------------------------------+
| Stage 0: Raw Input Photograph (BGR np.ndarray / JPEG / PNG)             |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| Stage 1: Multi-Grain Segmentation (Phase 6.1)                           |
|   -> accepted_grains: List[CandidateRecord] (N=46)                      |
|   -> rejected_candidates: List[CandidateRecord] (N=16, REJECT_TOO_SMALL)|
|   -> coin_info: Optional[Tuple[int, int, int]]                          |
|   -> labeled_mask: np.ndarray (int32)                                   |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| Stage 2: Strict Calibration & Morphology Extraction (Phase 6.2)         |
|   -> calibration_result: StrictCalibrationResult (Status: UNCERTAIN)    |
|   -> morphology_records: List[SingleGrainRecord] (major_axis_px, etc.)  |
|   -> Invariant: mm fields strictly None / NaN                           |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| Stage 3: Batch Length Statistics Engine (Phase 6.3)                     |
|   -> Population A (N=46, all accepted grains): Mean=70.06 px, CV=7.14%  |
|      Flags: GRAIN_008 (Outlier, 83.81 px), GRAIN_037 (Review Required)  |
|   -> Population B (N=45, excluding GRAIN_037): Mean=70.09 px, CV=7.20%  |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| Stage 4: Empirical Validation Gatekeeper (Phase 6.4)                     |
|   -> Status: VALIDATION_PENDING (No manual caliper CSV available)       |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| Stage 5: Batch Quality Categorization Engine (Phase 6.5)                 |
|   -> Status: CATEGORIZATION_PENDING (Unapproved thresholds)             |
|   -> Category ID: UNASSIGNED_PENDING_APPROVAL                           |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| Stage 6: Batch Export Engine (Phase 6.5)                                |
|   -> batch_summary.csv, individual_grains.csv, category_assignment.csv  |
|   -> batch_analysis.json, m6_5_batch_analysis_report.md                 |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| Stage 7: Reporting & Visualization Layer (Phase 6.6)                     |
|   -> Annotated Photograph (647 x 1040 px canvas, +42 px header offset)  |
|   -> Overlays: Review Overlay, Rejected Candidates Overlay              |
|   -> 8 Distribution & Summary Charts                                    |
|   -> Multi-page PDF Report & Standalone Interactive HTML5 Inspector    |
+-------------------------------------------------------------------------+
```

---

## 2. Stage-by-Stage Data Contracts

### 2.1 Stage 0: Input Image Contract
- **Data Type**: `numpy.ndarray` (dtype `uint8`) or valid file path (`str` or `Path`).
- **Color Format**: BGR (standard OpenCV format).
- **Channels**: 3 channels.
- **Dimensionality**: $H \times W \times 3$. Reference development photograph is $647 \times 942 \times 3$.
- **Validation Rules**: Must be non-empty, valid 3-channel matrix, minimum dimensions $200 \times 200\text{ px}$.

### 2.2 Stage 1: Segmentation Contract (`SegmentationResult`)
| Field Name | Type | Nullable | Description / Provenance |
| :--- | :--- | :--- | :--- |
| `accepted_grains` | `List[CandidateRecord]` | No | 46 accepted grain candidates (`GRAIN_001` .. `GRAIN_046`). |
| `rejected_candidates`| `List[CandidateRecord]`| No | 16 rejected candidates (`REJECT_001` .. `REJECT_016`). |
| `coin_info` | `Optional[Tuple[int, int, int]]` | Yes | Coordinates $(c_x, c_y, r)$ if coin detected; else `None`. |
| `labeled_mask` | `np.ndarray` (int32) | No | Spatial index mask where pixel values correspond to grain indices. |
| `overlay_image` | `np.ndarray` (uint8 BGR) | No | Verification overlay with bounding boxes. |
| `image_height` | `int` | No | Original height (e.g. 647). |
| `image_width` | `int` | No | Original width (e.g. 942). |

#### `CandidateRecord` Schema
| Field Name | Type | Nullable | Description |
| :--- | :--- | :--- | :--- |
| `candidate_id` | `str` | No | Unique ID (e.g. `"GRAIN_001"`, `"REJECT_001"`). |
| `centroid_x` | `float` | No | Subpixel x-coordinate of contour centroid. |
| `centroid_y` | `float` | No | Subpixel y-coordinate of contour centroid. |
| `bbox_x` | `int` | No | Bounding box top-left x. |
| `bbox_y` | `int` | No | Bounding box top-left y. |
| `bbox_w` | `int` | No | Bounding box width. |
| `bbox_h` | `int` | No | Bounding box height. |
| `area_px` | `float` | No | Contour area in pixels. |
| `perimeter_px` | `float` | No | Contour perimeter in pixels. |
| `contour` | `np.ndarray` (int32) | No | Exact contour array, shape $(N, 1, 2)$. |
| `is_touching_ambiguous`| `bool` | No | True if candidate contacts watershed boundary. |
| `acceptance_status`| `str` | No | `"ACCEPTED"` or `"REJECTED"`. |
| `rejection_reason` | `Optional[str]` | Yes | Rejection reason (e.g. `"REJECT_TOO_SMALL"`). |

### 2.3 Stage 2: Morphology & Calibration Contract (`SingleGrainRecord`)
| Field Name | Type | Nullable | Unit | Description / Constraint |
| :--- | :--- | :--- | :--- | :--- |
| `candidate_id` | `str` | No | - | Matches `CandidateRecord.candidate_id`. |
| `measurement_status` | `str` | No | - | `"MEASURED"` (45 grains) or `"REVIEW_REQUIRED"` (`GRAIN_037`). |
| `is_touching_ambiguous`| `bool` | No | - | True for `GRAIN_037`. |
| `measurement_review_required` | `bool` | No | - | True for `GRAIN_037`. |
| `major_axis_px` | `float` | No | px | Major dimension from `cv2.minAreaRect` ($\ge \text{minor}$). |
| `minor_axis_px` | `float` | No | px | Minor dimension from `cv2.minAreaRect`. |
| `area_px` | `float` | No | px² | Contour area from `cv2.contourArea`. |
| `perimeter_px` | `float` | No | px | Contour perimeter from `cv2.arcLength`. |
| `aspect_ratio` | `float` | No | - | Ratio `major_axis_px / minor_axis_px`. |
| `circularity` | `float` | No | - | $4\pi \cdot \text{area} / \text{perimeter}^2$. |
| `solidity` | `float` | No | - | Area / convex hull area. |
| `extent` | `float` | No | - | Area / bounding rect area. |
| `orientation_deg` | `float` | No | deg | Angle from `cv2.minAreaRect` ($[-90, 90]$ or $[0, 180]$). |
| `calibration_status` | `str` | No | - | Strictly `"UNCERTAIN"`. |
| `physical_units_available` | `bool` | No | - | Strictly `False`. |
| `major_axis_mm` | `Optional[float]` | Yes | mm | Strictly `None` when calibration uncertain. |
| `minor_axis_mm` | `Optional[float]` | Yes | mm | Strictly `None` when calibration uncertain. |
| `area_mm2` | `Optional[float]` | Yes | mm² | Strictly `None` when calibration uncertain. |
| `perimeter_mm` | `Optional[float]` | Yes | mm | Strictly `None` when calibration uncertain. |
| `contour` | `np.ndarray` | No | - | Raw contour array $(N, 1, 2)$. |
| `rotated_box_points` | `np.ndarray` | No | - | 4-point corner array $(4, 2)$ from `cv2.boxPoints`. |

### 2.4 Stage 3: Statistical Contract (`BatchLengthStatistics`)
| Metric Name | Type | Pop A ($N=46$) | Pop B ($N=45$) | Unit | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `n_total_accepted` | `int` | 46 | 46 | count | Total segmented grains accepted. |
| `n_measured` | `int` | 45 | 45 | count | Grains with status `MEASURED`. |
| `n_review_required` | `int` | 1 | 1 | count | Grains requiring review (`GRAIN_037`). |
| `n_included_in_stats` | `int` | 46 | 45 | count | Grains included in this population. |
| `includes_review_grains`| `bool` | True | False | flag | Distinction between Pop A and Pop B. |
| `mean_px` | `float` | 70.06 | 70.09 | px | Arithmetic sample mean. |
| `median_px` | `float` | 70.36 | 70.36 | px | Sample median. |
| `std_px` | `float` | 5.00 | 5.05 | px | Bessel-corrected sample standard deviation (`ddof=1`). |
| `cv_percent` | `float` | 7.14 | 7.20 | % | Relative dispersion ($100 \cdot s / \bar{x}$). |
| `min_px` | `float` | 59.20 | 59.20 | px | Minimum observed grain length (`GRAIN_025`). |
| `max_px` | `float` | 83.81 | 83.81 | px | Maximum observed grain length (`GRAIN_008`). |
| `range_px` | `float` | 24.61 | 24.61 | px | Difference `max_px - min_px`. |
| `iqr_px` | `float` | 6.78 | 6.84 | px | Interquartile range ($Q_3 - Q_1$). |
| `n_outliers` | `int` | 1 | 1 | count | Outliers exceeding mean $+ 2.5\sigma$. |
| `outlier_candidate_ids`| `List[str]` | `['GRAIN_008']` | `['GRAIN_008']` | - | Flagged as statistical outlier for review. |
| `calibration_status` | `str` | `"UNCERTAIN"` | `"UNCERTAIN"` | - | Preserved from Stage 2. |
| `physical_units_available` | `bool` | `False` | `False` | - | Preserved from Stage 2. |
| `measurement_unit` | `str` | `"px"` | `"px"` | - | Strictly `"px"`. |

### 2.5 Stage 5: Categorization Contract (`BatchCategorizationResult`)
| Field Name | Type | Value | Provenance / Constraint |
| :--- | :--- | :--- | :--- |
| `categorization_status` | `str` | `"CATEGORIZATION_PENDING"` | Threshold approval gatekeeper. |
| `category_id` | `str` | `"UNASSIGNED_PENDING_APPROVAL"` | Descriptive identifier. |
| `display_name` | `str` | `"Categorization Pending (Unapproved Thresholds)"` | User-facing display title. |
| `primary_metric` | `str` | `"cv_percent"` | Governed metric. |
| `observed_metric_value` | `float` | 7.14 | Observed CV% of batch. |
| `threshold_applied` | `str` | `"None (thresholds unapproved)"` | No threshold enacted. |
| `is_approved_configuration` | `bool` | `False` | Gating safeguard. |

### 2.6 Stage 6: Export Deliverable Schemas

#### Schema: `batch_summary.csv`
Contains batch-level descriptive metrics:
- Columns: `batch_id`, `image_source`, `timestamp`, `n_accepted_grains`, `n_rejected_candidates`, `calibration_status`, `measurement_unit`, `population_a_mean_px`, `population_a_std_px`, `population_a_cv_percent`, `population_a_median_px`, `population_a_iqr_px`, `population_b_mean_px`, `population_b_std_px`, `population_b_cv_percent`, `population_b_median_px`, `population_b_iqr_px`, `outlier_count`, `outlier_ids`, `review_required_count`, `review_required_ids`, `categorization_status`, `category_id`.

#### Schema: `individual_grains.csv`
Contains 46 rows for accepted grains:
- Columns: `candidate_id`, `measurement_status`, `measurement_review_required`, `centroid_x`, `centroid_y`, `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h`, `major_axis_px`, `minor_axis_px`, `area_px`, `perimeter_px`, `aspect_ratio`, `circularity`, `solidity`, `extent`, `orientation_deg`, `calibration_status`, `physical_units_available`.

#### Schema: `rejected_candidates.csv`
Contains 16 rows for rejected segmentation candidates:
- Columns: `candidate_id`, `centroid_x`, `centroid_y`, `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h`, `area_px`, `perimeter_px`, `rejection_reason` (`REJECT_TOO_SMALL`), `acceptance_status` (`REJECTED`).

---

## 3. Data Integrity & Metrological Invariants

1. **Unit Invariant**:
   - When `calibration_status == "UNCERTAIN"`, no physical millimeter units may appear in calculations, CSV columns, JSON fields, or visual labels. All dimensions must be explicitly labeled `px` or `px²`.
2. **Zero Silent Dropping**:
   - `GRAIN_037` (touching boundary) is preserved across all CSVs, JSONs, and reports. Its status is `REVIEW_REQUIRED`, never dropped.
   - Dual-population reporting transparently shows statistics with and without `GRAIN_037`.
3. **Statistical Integrity**:
   - Sample standard deviation must use Bessel's correction (`ddof=1`).
   - Outlier threshold is strictly $2.5\sigma$. `GRAIN_008` is labeled as "statistical outlier for review", never "defective grain".
4. **Terminology Integrity**:
   - Candidates with area $< 300\text{ px}^2$ are documented as "rejected segmentation candidates" with reason `REJECT_TOO_SMALL`. Never labeled as "broken grains" or "defective fragments".
