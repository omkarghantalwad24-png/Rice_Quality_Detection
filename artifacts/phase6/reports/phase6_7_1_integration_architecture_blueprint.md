# DhanyaDrishti AI — Phase 6.7.1 Integration Architecture Blueprint

**Milestone:** Phase 6.7.1 — Pre-Integration Audit & System Architecture Discovery  
**Audit Date:** 2026-11-07  
**Governance Authority:** Approved Phase 6 Plan Version 2.2; Phase 6.6 Final Reconciliation and Freeze  
**Operating Mode:** STRICT READ-ONLY AUDIT  
**Target Milestone for Implementation:** Phase 6.7.2 (Requires Explicit User Authorization)

---

## 1. Architectural Vision & Scope

The primary objective of Phase 6.7 is to deliver a unified, production-ready, end-to-end Python pipeline (`BatchAnalysisPipeline`) that orchestrates all completed Phase 6 modules into a seamless batch inspection workflow.

When a user provides a single rice batch photograph, the system executes:
1. **Multi-Grain Color Segmentation** (Phase 6.1)
2. **Individual Grain Morphology & Strict Calibration** (Phase 6.2)
3. **Dual-Population Length Statistics & Outlier Flagging** (Phase 6.3)
4. **Metrological Empirical Validation Gating** (Phase 6.4)
5. **Descriptive Categorization & Multi-Format Data Export** (Phase 6.5)
6. **Lossless Annotated Photograph Generation, Statistical Charts, PDF Report, and Standalone HTML5 Interactive Dashboard** (Phase 6.6)
7. *(Optional Experimental Branch)* **Deep Learning Variety Prediction** (Phase 5)

---

## 2. System Architecture Diagram

```
+==================================================================================================+
|                                    USER INVOCATION LAYER                                         |
|   CLI Entry Point (`run_batch_analysis.py`)  |  Python API (`src.pipeline.BatchAnalysisPipeline`)|
+==================================================================================================+
                                                 |
                                                 v
+==================================================================================================+
|                                  BATCH PIPELINE ORCHESTRATOR                                     |
|                                                                                                  |
|  +--------------------------------------------------------------------------------------------+  |
|  |                            IN-MEMORY SHARED CONTEXT (`BatchContext`)                       |  |
|  |  * raw_image (np.ndarray)                * segmentation_result (SegmentationResult)        |  |
|  |  * calibration_result (StrictCalib)      * morphology_records (List[SingleGrainRecord])    |  |
|  |  * stats_pop_a (BatchLengthStatistics)   * stats_pop_b (BatchLengthStatistics)             |  |
|  |  * validation_report (ValidationReport)  * categorization_result (BatchCategorizationRes)  |  |
|  |  * export_summary (ExportArtifacts)      * visual_artifacts (Dict[str, Path])              |  |
|  +--------------------------------------------------------------------------------------------+  |
|                                                |                                                 |
|  [Stage 1] MultiGrainSegmenter                 |  [Stage 4] MetrologicalValidator (Gated)        |
|    - Color thresholding & coin detection       |    - Evaluates calibration & manual data        |
|    - Watershed partition & contour audit       |    - Preserves VALIDATION_PENDING status        |
|                                                |                                                 |
|  [Stage 2] Morphology & Strict Calibration    |  [Stage 5] BatchCategorizationEngine            |
|    - MinAreaRect length/width extraction       |    - Evaluates approved thresholds gate         |
|    - CalibrationState.UNCERTAIN gatekeeper     |    - Preserves CATEGORIZATION_PENDING           |
|                                                |                                                 |
|  [Stage 3] BatchLengthStatsEngine              |  [Stage 6] BatchExportEngine                    |
|    - Population A (N=46, all accepted grains)  |    - Writes CSV, JSON, and summary files        |
|    - Population B (N=45, excluding review)     |                                                 |
|    - Bessel correction & 2.5σ outlier check    |  [Stage 7] Visualization & Reporting Layer      |
|                                                |    - RiceBatchImageAnnotator (647x1040 canvas)  |
|  [Optional Branch] Variety Classifier Adapter  |    - BatchStatisticalVisualizer (8 charts)      |
|    - Cropping & letterbox (224x224 RGB)        |    - BatchReportBuilder (PDF & Markdown)        |
|    - ResNet50 inference (Gated/Experimental)   |    - InteractiveInspectorBuilder (HTML5)        |
+==================================================================================================+
                                                 |
                                                 v
+==================================================================================================+
|                                    PERSISTENT RUN ARTIFACTS                                      |
|  - annotated_photograph.png   - original_photograph.png    - batch_inspection_report.pdf         |
|  - batch_summary.csv          - individual_grains.csv      - batch_interactive_inspector.html    |
|  - category_assignment.csv    - batch_analysis.json        - pipeline_manifest.json (SHA-256)   |
+==================================================================================================+
```

---

## 3. Core Component Design

### 3.1 The Unified Pipeline Context (`BatchContext`)
To eliminate wasteful disk I/O and redundant file parsing between stages, all pipeline data will be managed in-memory via a strongly typed `BatchContext` dataclass:

```python
@dataclass
class BatchContext:
    batch_id: str
    image_path: Path
    raw_image: np.ndarray
    image_height: int
    image_width: int
    
    # Stage Outputs
    segmentation_result: Optional[SegmentationResult] = None
    calibration_result: Optional[StrictCalibrationResult] = None
    morphology_records: List[SingleGrainRecord] = field(default_factory=list)
    stats_population_a: Optional[BatchLengthStatistics] = None
    stats_population_b: Optional[BatchLengthStatistics] = None
    validation_report: Optional[ValidationReport] = None
    categorization_result: Optional[BatchCategorizationResult] = None
    export_summary: Optional[ExportArtifactsSummary] = None
    visual_artifacts: Dict[str, Path] = field(default_factory=dict)
    
    # Optional Experimental Outputs
    variety_predictions: Optional[List[Dict[str, Any]]] = None
    
    # Execution Tracking
    stage_durations: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
```

### 3.2 The Pipeline Orchestrator (`BatchAnalysisPipeline`)
Located at `src/pipeline/batch_pipeline.py`:
- `__init__(config: PipelineConfig)`: Initializes all sub-engines with unified configuration parameters.
- `run(image_input: Union[str, Path, np.ndarray], output_dir: Union[str, Path], batch_id: Optional[str] = None) -> BatchContext`:
  - Executes stages sequentially within a structured `try/except` boundary.
  - Automatically records stage runtimes and audit warnings.
  - Writes outputs into `output_dir` and computes an end-to-end cryptographic SHA-256 manifest.

### 3.3 Execution Modes
The pipeline supports three execution modes:
1. **`FULL` (Default)**:
   - Executes all 7 stages.
   - Generates the primary annotated photograph, overlays, all 8 statistical figures, multi-page PDF report, Markdown report, CSVs, JSON, and interactive HTML5 viewer.
2. **`LIGHTWEIGHT`**:
   - Executes Stages 1 through 6.
   - Skips heavy Matplotlib rendering and PDF compilation.
   - Ideal for rapid bulk processing, batch benchmarking, and unit testing.
3. **`EXPERIMENTAL_VARIETY`**:
   - Executes `FULL` mode plus the Phase 5 ResNet50 variety classifier adapter.
   - Requires explicit opt-in via `--enable-variety-classifier`.
   - Records variety predictions in a separate, disclaimed section of `batch_analysis.json`.

---

## 4. Error Handling & Graceful Degradation Matrix

| Failure Mode / Event | Pipeline Reaction | Fallback Behavior | Final Status |
| :--- | :--- | :--- | :--- |
| **Invalid Image Path or Corrupt Data** | Catches `ValueError` at Stage 0 | Logs error, stops execution, returns exit code 1 | Execution Halted |
| **Zero Grains Detected in Image** | Catches empty `accepted_grains` | Generates empty summary, writes error notice to report | Completed with Warning |
| **Coin Reference Absent or Ambiguous** | Stage 2 Calibration fails or uncertain | Sets `CalibrationState.UNCERTAIN`, mm fields `None`, retains pixel units `px` | Pipeline Completes |
| **Sample Size Below Threshold ($N < 30$)** | Stage 5 evaluates $N < N_{min}$ | Emits small sample warning; assigns `INSUFFICIENT_DATA` or `CATEGORIZATION_PENDING` | Pipeline Completes |
| **Unapproved Categorization Thresholds**| Stage 5 checks approval flag | Returns `CATEGORIZATION_PENDING`, descriptive stats preserved | Pipeline Completes |
| **Missing Caliper Ground Truth Data** | Stage 4 checks ground truth | Sets `VALIDATION_PENDING`, zero synthetic leakage | Pipeline Completes |
| **Phase 5 Model Missing / Disabled** | Stage 5 variety adapter skipped | Sets variety predictions to `None`, logs info message | Pipeline Completes |
| **Matplotlib Rendering Warning / Cache**| Stage 7 catches cache warning | Redirects `MPLCONFIGDIR` to temp directory automatically | Pipeline Completes |

---

## 5. Command-Line Interface (CLI) Specification

A unified CLI runner `run_batch_analysis.py` located at the repository root:

```bash
# Standard Full Pipeline Run
python run_batch_analysis.py \
    --image path/to/rice_batch.jpg \
    --output-dir artifacts/batch_run_01 \
    --batch-id BATCH_20261107_001

# Lightweight Run (Fast metrics & exports only)
python run_batch_analysis.py \
    --image path/to/rice_batch.jpg \
    --output-dir artifacts/batch_run_01 \
    --mode lightweight

# Run with Reference Coin Diameter Provided (Attempted Calibration)
python run_batch_analysis.py \
    --image path/to/rice_batch.jpg \
    --output-dir artifacts/batch_run_01 \
    --coin-diameter-mm 25.0

# Optional Experimental Variety Classification
python run_batch_analysis.py \
    --image path/to/rice_batch.jpg \
    --output-dir artifacts/batch_run_01 \
    --enable-variety-classifier \
    --model-checkpoint E:/Grain_quality/artifacts/phase5/models/finetune_seed42.pt
```

### Supported CLI Flags:
- `--image` (`-i`): Path to input rice photograph (**Required**).
- `--output-dir` (`-o`): Destination directory for deliverables (**Required**).
- `--batch-id` (`-b`): Identifier string for the batch (Default: derived from filename + timestamp).
- `--config` (`-c`): Path to YAML config file (Default: `configs/phase6_config.yaml`).
- `--mode` (`-m`): `full` (default) or `lightweight`.
- `--coin-diameter-mm`: Known diameter of reference coin in mm (Optional).
- `--enable-variety-classifier`: Enables experimental ResNet50 variety classifier (Default: `False`).
- `--model-checkpoint`: Path to Phase 5 model weights (Default: `E:/Grain_quality/artifacts/phase5/models/finetune_seed42.pt`).
- `--quiet` (`-q`): Suppress console logging.

---

## 6. Output Deliverables & Directory Layout

Every execution of the pipeline writes a deterministic set of deliverables:

```
<output-dir>/
|-- images/
|   |-- annotated_photograph.png         # Primary deliverable (647 x 1040 px)
|   |-- original_photograph.png          # Exact lossless copy of source
|   |-- review_overlay.png               # Highlighting GRAIN_037 & GRAIN_008
|   `-- rejected_candidates_overlay.png  # Highlighting 16 rejected candidates
|-- charts/
|   |-- length_distribution.png          # Histogram with KDE & mean/median
|   |-- width_distribution.png           # Width histogram
|   |-- length_width_scatter.png         # Aspect ratio & scatter distribution
|   |-- length_boxplot.png               # Boxplot with outlier whiskers
|   |-- population_comparison.png        # Dual-population comparison (Pop A vs B)
|   |-- review_flag_distribution.png     # Rejection & review breakdown
|   `-- batch_statistics_card.png        # Visual summary card
|-- reports/
|   |-- batch_inspection_report.pdf      # 5-page formal PDF report
|   |-- batch_inspection_report.md       # Markdown batch report
|   `-- interactive_inspector.html       # Standalone HTML5 interactive viewer
|-- data/
|   |-- batch_summary.csv                # High-level batch metrics
|   |-- individual_grains.csv            # 46 accepted grain measurements
|   |-- rejected_candidates.csv          # 16 rejected candidates with reasons
|   |-- category_assignment.csv          # Descriptive categorization record
|   `-- batch_analysis.json              # Complete machine-readable audit payload
`-- pipeline_manifest.json               # Execution metadata, runtimes & SHA-256 hashes
```

---

## 7. Future Extensibility & Sinks

1. **REST API Interface**:
   - The modular design of `BatchAnalysisPipeline` allows straightforward wrapping in a FastAPI router (`POST /api/v1/inspect-batch`).
2. **Cloud Storage Sinks**:
   - Output paths can be piped directly to AWS S3, Google Cloud Storage, or Azure Blob Storage via pluggable storage handlers.
3. **Multi-Batch Aggregation**:
   - Summary records can be automatically appended to a SQLite or PostgreSQL database for historical trend analysis across harvest lots.
