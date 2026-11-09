# DhanyaDrishti AI — Phase 6.7.1 Module Interface Audit & Signature Verification

**Milestone:** Phase 6.7.1 — Pre-Integration Audit & System Architecture Discovery  
**Audit Date:** 2026-11-07  
**Governance Authority:** Approved Phase 6 Plan Version 2.2; Phase 6.6 Final Reconciliation and Freeze  
**Operating Mode:** STRICT READ-ONLY AUDIT  
**Workspaces Inspected:** `D:\GrainIQ` (Primary), `E:\Grain_quality` (Secondary)

---

## 1. Executive Summary

This audit examines the exact programmatic interfaces of all completed Phase 6 modules (Phases 6.1 through 6.6) in `src/`. The purpose is to verify method signatures, parameter specifications, return types, error handling behaviors, and data object compatibility across the pipeline stages.

Key findings:
1. **Strong Internal Consistency**: All Phase 6 modules follow strict type annotations, explicit dataclasses, and deterministic error handling.
2. **In-Memory Contour Preservation**: Phase 6.1 produces raw OpenCV contours `(N, 1, 2)` inside `CandidateRecord`, which Phase 6.2 accepts directly without lossy mask rasterization or bounding box reconstruction.
3. **Duck-Typing Parity between 6.2 and 6.3**: `SingleGrainRecord` (Phase 6.2) contains all attributes required by `GrainLengthRecord` (Phase 6.3) and can be consumed directly by `BatchLengthStatsEngine.compute()`.
4. **Adapter Need for Phase 6.5 & 6.6**: In Phase 6.5 and Phase 6.6, several builders expect dictionary representations or specific UI records (`InspectorGrainRecord`, `InspectorRejectedRecord`). A unified `BatchContext` adapter in Phase 6.7 will provide zero-copy, typed conversions between in-memory dataclasses and downstream report builders.

---

## 2. Phase 6.1 — Multi-Grain Segmentation Interface

**Module:** `src.segmentation.multi_grain_segmenter`  
**Primary Class:** `MultiGrainSegmenter`

### 2.1 Initialization
```python
def __init__(
    self,
    config_path: Optional[Union[str, Path]] = None,
    min_area_px: float = 300.0,
    max_area_px: float = 50000.0,
    eccentricity_threshold: float = 0.98,
    solidity_threshold: float = 0.70,
)
```
- Parameters:
  - `config_path`: Optional path to YAML config. If omitted, uses class-level defaults.
  - `min_area_px`: Area threshold below which candidates are rejected with `REJECT_TOO_SMALL` (300.0 px²).
  - `max_area_px`: Area threshold above which candidates are rejected with `REJECT_TOO_LARGE` (50000.0 px²).

### 2.2 Execution Signature
```python
def segment(
    self,
    image_input: Union[str, Path, np.ndarray],
) -> SegmentationResult
```
- Inputs:
  - File path (`str` or `Path`) or BGR numpy array (`np.ndarray` of dtype `uint8`, shape `(H, W, 3)`).
- Outputs: `SegmentationResult` dataclass:
  - `accepted_grains: List[CandidateRecord]` (sorted by y-centroid then x-centroid, IDs `GRAIN_001` ... `GRAIN_046`).
  - `rejected_candidates: List[CandidateRecord]` (rejection reasons: `REJECT_TOO_SMALL`, etc.).
  - `coin_info: Optional[Tuple[int, int, int]]` (`(center_x, center_y, radius_px)` or `None`).
  - `labeled_mask: np.ndarray` (int32 array with candidate IDs).
  - `overlay_image: np.ndarray` (annotated visual confirmation overlay).
  - `image_height: int`, `image_width: int`.
  - `execution_metadata: Dict[str, Any]`.

### 2.3 `CandidateRecord` Schema
```python
@dataclass
class CandidateRecord:
    candidate_id: str                   # e.g., "GRAIN_001" or "REJECT_001"
    centroid_x: float
    centroid_y: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    area_px: float
    perimeter_px: float
    contour: np.ndarray                 # Raw OpenCV contour, shape (N, 1, 2), dtype int32
    is_touching_ambiguous: bool         # True if watershed boundary contact detected
    acceptance_status: str              # "ACCEPTED" or "REJECTED"
    rejection_reason: Optional[str]     # e.g., "REJECT_TOO_SMALL"
```

---

## 3. Phase 6.2 — Morphology Extraction & Calibration Interface

**Modules:** `src.morphology.extractor`, `src.calibration.calibrator`  
**Primary Classes:** `IndividualGrainMorphologyExtractor`, `StrictCalibrator`

### 3.1 Strict Calibration Interface
```python
class StrictCalibrator:
    def calibrate(
        self,
        image: np.ndarray,
        reference_coin_info: Optional[Tuple[int, int, int]] = None,
        known_coin_diameter_mm: Optional[float] = None,
    ) -> StrictCalibrationResult
```
- Invariant Rule: If `reference_coin_info` is unverified or `known_coin_diameter_mm` is not provided, returns:
  - `status = CalibrationState.UNCERTAIN`
  - `scale_factor_px_per_mm = None`
  - `scale_factor_mm_per_px = None`
  - `physical_units_available = False`
  - Explanatory warnings recorded in `warnings: List[str]`.

### 3.2 Individual Grain Morphology Interface
```python
class IndividualGrainMorphologyExtractor:
    def extract_record(
        self,
        contour: np.ndarray,
        candidate_id: str,
        is_touching_ambiguous: bool,
        calibration_result: Optional[StrictCalibrationResult] = None,
    ) -> SingleGrainRecord
```
- Parameters:
  - `contour`: Shape `(N, 1, 2)` int32 array from `CandidateRecord.contour`.
  - `candidate_id`: String identifier (e.g., `"GRAIN_001"`).
  - `is_touching_ambiguous`: Boolean flag from segmentation.
  - `calibration_result`: Calibration result dataclass.
- Return: `SingleGrainRecord`:
  - `major_axis_px: float` (length from `cv2.minAreaRect`, invariant $\ge \text{minor}$).
  - `minor_axis_px: float` (width from `cv2.minAreaRect`).
  - `area_px: float` (from `cv2.contourArea`).
  - `perimeter_px: float`, `aspect_ratio: float`, `circularity: float`, `solidity: float`, `extent: float`.
  - `measurement_status: str` (`"MEASURED"` or `"REVIEW_REQUIRED"`).
  - `measurement_review_required: bool` (True if `is_touching_ambiguous`).
  - Physical mm fields (`major_axis_mm`, `minor_axis_mm`, etc.): Strictly `None` when `physical_units_available == False`.

---

## 4. Phase 6.3 — Batch Length Statistics Interface

**Module:** `src.statistics.batch_stats`  
**Primary Class:** `BatchLengthStatsEngine`

### 4.1 Execution Signature
```python
class BatchLengthStatsEngine:
    OUTLIER_SIGMA_THRESHOLD: float = 2.5

    def compute(
        self,
        records: List[Union[GrainLengthRecord, SingleGrainRecord]],
        include_review_grains: bool = True,
    ) -> BatchLengthStatistics
```
- Execution Rules:
  - Bessel-corrected standard deviation ($s = \sqrt{\frac{1}{N-1}\sum (x_i - \bar{x})^2}$, `ddof=1`).
  - Outliers evaluated against: $|L_i - \bar{x}| > 2.5 \cdot s$.
  - Dual Populations:
    - Population A (`include_review_grains=True`): Evaluates all 46 grains ($N=46$). Flags `GRAIN_008` as statistical outlier ($83.81\text{ px} > 82.56\text{ px}$) and logs review inclusion of `GRAIN_037`.
    - Population B (`include_review_grains=False`): Evaluates only clear grains ($N=45$), cleanly isolating `GRAIN_037`.

### 4.2 Output Dataclass: `BatchLengthStatistics`
- Key Fields: `mean_px`, `median_px`, `std_px`, `cv_percent`, `min_px`, `max_px`, `range_px`, `p5_px`, `q1_px`, `q2_px`, `q3_px`, `p95_px`, `iqr_px`.
- Outlier tracking: `outlier_candidate_ids: List[str]`, `outlier_lengths_px: List[float]`, `n_outliers: int`.
- Calibration & Unit tracking: `calibration_status: str = "UNCERTAIN"`, `physical_units_available: bool = False`, `measurement_unit: str = "px"`.

---

## 5. Phase 6.4 — Empirical Metrological Validation Interface

**Module:** `src.validation.validator`  
**Primary Class:** `MetrologicalValidator`

### 5.1 Execution Signature
```python
class MetrologicalValidator:
    def audit_and_execute(
        self,
        caliper_csv_path: Optional[Union[str, Path]] = None,
        automated_records: Optional[List[SingleGrainRecord]] = None,
        calibration_result: Optional[StrictCalibrationResult] = None,
    ) -> ValidationReport
```
- Invariant Safeguard:
  - If `caliper_csv_path` is `None` or physical calibration is `UNCERTAIN`, returns `validation_status = "VALIDATION_PENDING"`.
  - Unit tests use synthetic paired records; synthetic passes cannot promote empirical status to `VALIDATED`.

---

## 6. Phase 6.5 — Batch Categorization & Export Engine Interface

**Modules:** `src.categorization.categorizer`, `src.export.batch_exporter`  
**Primary Classes:** `BatchCategorizationEngine`, `BatchExportEngine`

### 6.1 Categorization Engine
```python
class BatchCategorizationEngine:
    def __init__(self, config_path: Optional[Union[str, Path]] = None): ...

    def categorize_batch(
        self,
        batch_metrics: Dict[str, Any],
    ) -> BatchCategorizationResult
```
- Expected Keys in `batch_metrics`:
  - `sample_count_n: int`
  - `cv_percent: float`
  - `mean_px: float`
  - `std_px: float`
  - `review_required_fraction: float`
  - `outlier_fraction: float`
  - `n_review_required: int`
  - `n_outliers: int`
  - `calibration_status: str`
- Invariant Safeguard: When `config.is_approved == False`, strictly returns:
  - `categorization_status = "CATEGORIZATION_PENDING"`
  - `category_id = "UNASSIGNED_PENDING_APPROVAL"`
  - Descriptive explanation preserving scientific neutrality.

### 6.2 Export Engine
```python
class BatchExportEngine:
    def __init__(self, output_dir: Union[str, Path]): ...

    def execute_export(
        self,
        batch: Phase6IngestedBatch,
        batch_id: str = "BATCH_20260922_DEV_IMAGE",
    ) -> ExportArtifactsSummary
```
- Generates:
  - `batch_summary.csv`
  - `individual_grains.csv`
  - `category_assignment.csv`
  - `batch_analysis.json`
  - `m6_5_batch_analysis_report.md`

---

## 7. Phase 6.6 — Visualization & Reporting Interfaces

**Modules:** `src.visualization.*`, `src.reporting.*`

### 7.1 `RiceBatchImageAnnotator`
```python
class RiceBatchImageAnnotator:
    def __init__(
        self,
        original_image_path: Union[str, Path, np.ndarray],
        accepted_grains: List[Dict[str, Any]],
        rejected_candidates: List[Dict[str, Any]],
        stats_pop_a: Dict[str, Any],
        stats_pop_b: Dict[str, Any],
        calibration_status: str = "UNCERTAIN",
    ): ...

    def generate_all_image_outputs(self, output_dir: Union[str, Path]) -> Dict[str, Path]: ...
    def generate_annotated_grain_analysis(self, dest_path: Union[str, Path]) -> Path: ...
    def generate_original_image(self, dest_path: Union[str, Path]) -> Path: ...
    def generate_review_overlay(self, dest_path: Union[str, Path]) -> Path: ...
    def generate_rejected_candidate_overlay(self, dest_path: Union[str, Path]) -> Path: ...
```
- Coordinate System & Canvas:
  - Original image: $647 \times 942\text{ px}$.
  - Annotated canvas: $647 \times 1040\text{ px}$ (Header: 42 px, Footer: 56 px, Image: rows 42 to 984).
  - All bounding boxes and contour vertices mapped via `(x, y + 42)`. Zero image distortion or rescaling.

### 7.2 `BatchStatisticalVisualizer`
```python
class BatchStatisticalVisualizer:
    def __init__(self, lengths_px: List[float], widths_px: List[float], ...): ...

    def generate_all_charts(
        self,
        output_dir: Union[str, Path],
        pop_a_metrics: Dict[str, Any],
        pop_b_metrics: Dict[str, Any],
        categorization_status: str = "CATEGORIZATION_PENDING",
    ) -> Dict[str, Path]: ...
```

### 7.3 `InteractiveInspectorBuilder`
```python
class InteractiveInspectorBuilder:
    def build_dashboard(
        self,
        grains: List[InspectorGrainRecord],
        rejected_candidates: List[InspectorRejectedRecord],
        pop_a_stats: Dict[str, Any],
        pop_b_stats: Dict[str, Any],
        dest_path: Union[str, Path],
        batch_id: str = "BATCH_20260922_001",
    ) -> Path: ...
```

### 7.4 `BatchReportBuilder`
```python
class BatchReportBuilder:
    def __init__(self, context: Dict[str, Any]): ...
    def generate_markdown_report(self, dest_path: Union[str, Path]) -> Path: ...
    def generate_pdf_report(self, dest_path: Union[str, Path]) -> Path: ...
```

---

## 8. Interface Gap Analysis & Adapter Requirements for Phase 6.7

| Interface Boundary | Producer Output | Consumer Input | Gap / Adapter Requirement |
| :--- | :--- | :--- | :--- |
| **6.1 -> 6.2** | `List[CandidateRecord]` (with `contour`) | `IndividualGrainMorphologyExtractor.extract_record` | **None**. Direct parameter passing in loop. |
| **6.2 -> 6.3** | `List[SingleGrainRecord]` | `BatchLengthStatsEngine.compute` | **None**. SingleGrainRecord satisfies all required duck-typed fields. |
| **6.3 -> 6.5** | `BatchLengthStatistics` | `BatchCategorizationEngine.categorize_batch(metrics_dict)` | **Adapter Function**: `stats_to_batch_metrics(stats_a, stats_b) -> Dict[str, Any]`. |
| **6.1, 6.2 -> 6.5 Export** | `SingleGrainRecord` + `CandidateRecord` | `Phase6IngestedBatch` | **Adapter Function**: In-memory builder constructing `Phase6IngestedBatch` without disk round-trip. |
| **6.1, 6.2, 6.3 -> 6.6 Annotator** | In-memory dataclasses | `RiceBatchImageAnnotator(accepted_grains: List[Dict])` | **Adapter Function**: `dataclass_to_annotator_dict(record) -> Dict[str, Any]`. |
| **6.1, 6.2 -> 6.6 Inspector** | In-memory dataclasses | `List[InspectorGrainRecord]`, `List[InspectorRejectedRecord]` | **Adapter Function**: Direct mapping to inspector records with polygon contour coordinates. |

---

## 9. Conclusion

The Phase 6 modules exhibit high structural cohesion and well-defined contracts. All identified interface transitions can be seamlessly connected using lightweight, in-memory adapter mappers within the unified Phase 6.7 orchestrator (`BatchAnalysisPipeline`).
