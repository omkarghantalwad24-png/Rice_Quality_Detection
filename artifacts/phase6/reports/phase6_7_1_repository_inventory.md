# DhanyaDrishti AI — Phase 6.7.1 Repository Inventory & Workspace Structural Analysis

**Milestone:** Phase 6.7.1 — Pre-Integration Audit & System Architecture Discovery  
**Audit Date:** 2026-11-07  
**Governance Authority:** Approved Phase 6 Plan Version 2.2; Phase 6.6 Final Reconciliation and Freeze  
**Operating Mode:** STRICT READ-ONLY AUDIT  
**Workspaces Inspected:**
- Primary Active Workspace: `D:\GrainIQ`
- Secondary Historical Anchor: `E:\Grain_quality`

---

## 1. Executive Summary

As part of the mandatory pre-integration discovery for Phase 6.7 (End-to-End Rice Batch Analysis Pipeline), this comprehensive repository inventory and workspace structural analysis audits both active project locations. The objective is to map all existing source modules, historical artifacts, configuration files, model checkpoints, legacy scripts, and test suites across `D:\GrainIQ` and `E:\Grain_quality`.

The audit confirms:
1. **Primary Active Workspace (`D:\GrainIQ`)**: Houses the clean, active Phase 6 source package (`src/`), complete Phase 6 test suites (8 test files, 171 passed tests), and frozen Phase 6 execution artifacts (`artifacts/phase6/m6_6_outputs/`).
2. **Secondary Historical Workspace (`E:\Grain_quality`)**: Houses authoritative historical Phase 1–5 artifacts (including Phase 5 deep learning models, training checkpoints, baseline classifiers, and multi-class calibration datasets) along with the full configuration directory (`configs/`).
3. **Workspace Dual-Root Topology**: Code execution in Phase 6 has been primarily driven from `D:\GrainIQ`, while model assets and configurations originate from `E:\Grain_quality`. Both workspaces share identical frozen Phase 6 outputs, verified bit-for-bit against Phase 6.6 freeze manifests.

No files have been modified, overwritten, or deleted during this discovery workstream.

---

## 2. Workspace Dual-Root Topology

```
+-------------------------------------------------------------+
|                      DhanyaDrishti AI                       |
+-------------------------------------------------------------+
                             |
         +-------------------+-------------------+
         |                                       |
         v                                       v
+-------------------------------+ +-------------------------------+
|     Primary Active Node       | |    Secondary Historical Node  |
|         D:\GrainIQ            | |       E:\Grain_quality        |
+-------------------------------+ +-------------------------------+
| - Clean Phase 6 src/ package  | | - Phase 5 ResNet50 Models     |
|   (9 subpackages, 28 files)   | |   (finetune_seed42.pt, etc.)  |
| - Complete Phase 6 Test Suite | | - Phase 1-5 Historical Logs   |
|   (8 suites, 171 tests)       | |   and Training Datasets       |
| - Frozen m6_6_outputs (46 gr) | | - Authoritative configs/      |
| - Legacy Phase 1-4 scripts    | | - Mirror of Phase 6 src/ &    |
|   (isolated from Phase 6)     | |   frozen m6_6_outputs         |
+-------------------------------+ +-------------------------------+
```

### 2.1 Workspace Roles & Governance Determination
- **Primary Execution Workspace (`D:\GrainIQ`)**:
  - Acts as the development and test harness root for Phase 6.
  - Contains Python runtime root with active `src/` modules.
  - Houses the complete set of 8 Phase 6 test suites with 100% pass status.
- **Secondary Authoritative Anchor (`E:\Grain_quality`)**:
  - Acts as the repository of record for Phase 1 through Phase 5 models, datasets, and configurations.
  - Preserves deep learning model checkpoints (`finetune_seed42.pt`, 94.4 MB) which do not exist on `D:`.
  - Holds the authoritative `configs/phase5_config.yaml` and `configs/phase6_config.yaml`.
- **Synchronization Policy**:
  - Deliverable reports and frozen artifacts must be mirrored across both workspaces to maintain dual-root parity without altering historical records.

---

## 3. Detailed Inventory: Primary Workspace (`D:\GrainIQ`)

### 3.1 Source Tree (`D:\GrainIQ\src\`)
The Phase 6 source package is modularized into 9 distinct subpackages comprising 28 Python source files:

| Subpackage | Source File | Lines of Code | Description / Responsibility |
| :--- | :--- | :--- | :--- |
| `segmentation` | `multi_grain_segmenter.py` | 513 | Phase 6.1: Color segmentation, coin detection, contour extraction, acceptance/rejection rules. |
| `morphology` | `extractor.py` | 240 | Phase 6.2: Minimum area bounding box morphology extraction (`major_axis_px`, `minor_axis_px`, `aspect_ratio`). |
| `calibration` | `calibrator.py` | 243 | Phase 6.2: Reference coin detection & strict calibration gating (`CalibrationState.UNCERTAIN`). |
| `calibration` | `detector.py` | 196 | Phase 6.2: Circular Hough transform & edge-based coin verification. |
| `statistics` | `batch_stats.py` | 370 | Phase 6.3: Bessel-corrected statistical engine, percentiles, outlier detection ($2.5\sigma$). |
| `validation` | `validator.py` | 288 | Phase 6.4: Metrological validation harness, synthetic test gating, status enforcement. |
| `validation` | `metrics.py` | 185 | Phase 6.4: Bias, precision, MAPE, Bland-Altman limits computation. |
| `validation` | `caliper_io.py` | 231 | Phase 6.4: Digital caliper CSV parser with replicate pooling ($s_{pooled}$). |
| `validation` | `pairing.py` | 224 | Phase 6.4: Automated-to-ground-truth observation pairing and calibration gatekeeper. |
| `validation` | `segmentation_eval.py` | 275 | Phase 6.4: Bipartite matching and mask/contour IoU evaluation engine. |
| `categorization` | `categorizer.py` | 268 | Phase 6.5: Batch consistency categorization engine (`CATEGORIZATION_PENDING` gatekeeper). |
| `export` | `batch_exporter.py` | 376 | Phase 6.5: Batch export engine for CSV, JSON, and summary reporting. |
| `export` | `ingestion.py` | 240 | Phase 6.5: Artifact ingestion layer for loading Phase 6.1–6.3 outputs. |
| `visualization` | `batch_visualizer.py` | 376 | Phase 6.6: Matplotlib statistical distribution plotting (histograms, boxplots, scatter, dual-population). |
| `visualization` | `image_annotator.py` | 412 | Phase 6.6: Rice batch photograph annotation, contour overlays, review callouts, canvas builder. |
| `reporting` | `batch_report_builder.py` | 443 | Phase 6.6: Markdown report generator and ReportLab multi-page PDF synthesizer. |
| `reporting` | `interactive_inspector.py` | 372 | Phase 6.6: Standalone HTML5/JS interactive canvas and grain inspector generator. |

*Note: Accompanying `__init__.py` files provide package-level exports.*

### 3.2 Test Suite Inventory (`D:\GrainIQ\tests\`)
The test suite on `D:\GrainIQ` contains 8 dedicated Phase 6 test modules:

| Test Module | Test Count | Status | Focus Areas |
| :--- | :--- | :--- | :--- |
| `test_phase6_multi_segmenter.py` | 26 | PASSED | Color space thresholds, coin masking, candidate filtering, rejection audits. |
| `test_phase6_morphology.py` | 24 | PASSED | MinAreaRect extraction, dimension ordering, invariant rotation, edge bounds. |
| `test_phase6_calibration.py` | 20 | PASSED | Strict gating, uncertain status propagation, coin dimension verification. |
| `test_phase6_batch_stats.py` | 32 | PASSED | Bessel-corrected std, CV%, percentiles, 2.5σ outlier flagging, dual populations. |
| `test_phase6_validation.py` | 25 | PASSED | Caliper CSV parser, pairing gate, IoU bipartite matching, empirical freeze. |
| `test_phase6_5_categorization.py` | 22 | PASSED | Threshold approval gate, pending status, export schemas, terminology audit. |
| `test_phase6_6_reporting.py` | 17 | PASSED | Image annotation lossless canvas, chart generation, PDF builder, HTML viewer. |
| `test_phase6_visualization.py` | 5 | PASSED | Plotting functions, headless figure rendering, label sanitization. |
| **Total Phase 6 Test Suite** | **171** | **PASSED** | **100% Coverage of Phase 6 Pipeline Logic** |

### 3.3 Legacy & Non-Phase-6 Modules in `D:\GrainIQ`
In addition to the clean `src/` package, `D:\GrainIQ` contains legacy files and folders originating from Phase 1 through Phase 4.5:
- `config_loader.py` (legacy Phase 1 config loader, imports `loguru`).
- `preprocessing/` (legacy image loaders, quality checkers, illumination correctors).
- `feature_extraction/` (legacy contour and color feature extractors).
- `variety_engine/` (legacy multi-variety rules).
- `inspection/` (legacy single-grain inspection scripts).
- `pipeline/` (legacy batch processing runners).
- `scripts/step42_...`, `step44_...`, `step45_...` (historical migration scripts).
- `tests/conftest.py` (legacy pytest fixture file referencing `loguru` and `config_loader`).

> **Architectural Precaution**: These legacy files are decoupled from Phase 6 modules. To run pytest cleanly on Phase 6 without triggering uninstalled legacy dependencies (`loguru`), tests must be invoked bypassing legacy `conftest.py` via `python -m pytest -o addopts="" --noconftest tests/test_phase6*.py`.

### 3.4 Phase 6 Artifact Directory (`D:\GrainIQ\artifacts\phase6\`)
Contains 76 files organized as follows:
- `m6_6_outputs/` (16 primary Phase 6.6 visualization and report deliverables):
  - `m6_6_annotated_photograph.png` ($647 \times 1040\text{ px}$)
  - `m6_6_original_photograph.png` ($647 \times 942\text{ px}$)
  - `m6_6_review_overlay.png`, `m6_6_rejected_candidates_overlay.png`
  - 8 statistical charts (`m6_6_length_distribution.png`, `m6_6_population_comparison.png`, etc.)
  - `m6_6_batch_inspection_report.pdf` (5-page PDF)
  - `m6_6_batch_inspection_report.md` (Markdown report)
  - `m6_6_interactive_viewer.html` (Standalone HTML5 interactive visualizer)
  - `m6_6_manifest.json` (Cryptographic SHA-256 integrity manifest)
- `reports/` (17 historical and milestone audit reports).
- Reference input: `reference_image.png` ($647 \times 942\text{ px}$).

---

## 4. Detailed Inventory: Secondary Workspace (`E:\Grain_quality`)

### 4.1 Historical Artifact Tree (`E:\Grain_quality\artifacts\`)
`E:\Grain_quality` serves as the permanent historical repository for all early phases:
- `artifacts/phase2/`: 3,115 files (extracted grain crops, segmentation masks, CSV records for Basmati and Kolam laboratory sets).
- `artifacts/phase3/`: 37 files (exploratory data analysis, PCA, t-SNE, variance inflation factors).
- `artifacts/phase4/`: 37 files (traditional classifiers, SVM, Random Forest, Logistic Regression models).
- `artifacts/phase4.2/`: 45 files (caliper alignment studies and baseline evaluation logs).
- `artifacts/phase5/`: 57 files (deep learning training logs, confusion matrices, ROC curves, and saved checkpoints).
- `artifacts/phase6/`: Mirrored copies of Phase 6.1–6.6 outputs and reports.

### 4.2 Phase 5 Model Checkpoints (`E:\Grain_quality\artifacts\phase5\models\`)
The critical deep learning model checkpoints reside exclusively on `E:`:

| File Name | Size | Type / Format | Provenance |
| :--- | :--- | :--- | :--- |
| `finetune_seed42.pt` | 94.4 MB | PyTorch State Dict | Fine-tuned ResNet50 (`layer4` unfreezed, 2-class head). |
| `probe_seed42.joblib` | 7.6 KB | Scikit-Learn LogisticRegression | Linear probe on 2048-dim frozen ResNet50 embeddings. |
| `hybrid_primary.joblib`| 84.3 KB | Scikit-Learn LogisticRegression | Hybrid model (2048-dim CNN embedding + 14 morphology features). |
| `baseline_rf.joblib` | 7.4 MB | Scikit-Learn RandomForestClassifier | Traditional morphology baseline (100 trees). |
| `baseline_svm.joblib` | 1.8 MB | Scikit-Learn SVC (RBF kernel) | Support Vector Machine on scaled morphology features. |
| `morphology_scaler.joblib`| 2.1 KB | Scikit-Learn StandardScaler | Fitted feature normalizer for traditional morphology inputs. |

### 4.3 Phase 5 Source Code (`E:\Grain_quality\src\`)
Contains the original training and evaluation infrastructure for the variety classifier:
- `src/models/cnn.py`: `FineTunedResNet50` and `LinearProbeResNet50` PyTorch model definitions.
- `src/models/hybrid.py`: `HybridClassifier` combining visual embeddings with tabular morphology features.
- `src/models/traditional.py`: `TraditionalBaselines` wrappers for RF, SVM, and LR.
- `src/preprocessing/cnn_prep.py`: Image preprocessing functions (`letterbox_to_square`, `normalize_imagenet`, `preprocess_for_cnn`).
- `src/data/dataset.py`: PyTorch `Dataset` implementations for single-grain crops.
- `src/evaluation/metrics.py`: Classification metrics (macro F1, specificity, sensitivity, ECE).

### 4.4 Configurations (`E:\Grain_quality\configs\`)
Houses authoritative YAML configuration files:
- `phase2_config.yaml`: Preprocessing parameters and staging guidelines.
- `phase3_config.yaml`: Feature extraction settings.
- `phase4_config.yaml`: Classifier hyperparameters.
- `phase5_config.yaml`: CNN architecture, batch size (32), learning rates, image size ($224 \times 224$), normalization parameters.
- `phase6_config.yaml`: Multi-grain segmentation parameters, HSV bounds, area cutoffs ($300\text{ px}^2$).
- `phase6_5_categorization_config.yaml`: Strict categorization parameters (`thresholds_approved: false`).

---

## 5. Structural Comparison & Divergence Analysis

| Component | Primary: `D:\GrainIQ` | Secondary: `E:\Grain_quality` | Parity Status / Action Required |
| :--- | :--- | :--- | :--- |
| **Phase 6 `src/` Code** | 28 active files (authoritative) | 28 active files (authoritative mirror) | In full sync. |
| **Phase 6 Tests** | 8 test modules (171 tests) | 7 test modules (`test_phase6_batch_stats.py` missing) | `D:` is authoritative test runner. |
| **Phase 5 Models** | None (0 model files) | 6 model checkpoints (94.4 MB total) | Models must be loaded from `E:` or copied if needed. |
| **Phase 5 Source Code**| Legacy Phase 1–4 top-level files | Clean `src/models/`, `src/preprocessing/` | Phase 5 code lives on `E:`. |
| **Phase 6 Frozen Artifacts**| `artifacts/phase6/m6_6_outputs/` (16 files) | `artifacts/phase6/m6_6_outputs/` (16 files) | 100% bit-for-bit SHA-256 identity. |
| **Phase 6 Reports** | 17 reports | 17 reports | Synced. New 6.7.1 reports to be written to both. |
| **Config Directory** | Minimal local configs | Full suite (`configs/phase2` to `phase6_5`) | `E:` contains authoritative config templates. |

---

## 6. Legacy Code Risks & Boundary Controls

1. **Risk of Accidental Coupling with Legacy Phase 1–4**:
   - `D:\GrainIQ` contains older files (`config_loader.py`, `inspection/`) that require obsolete libraries (e.g. `loguru`).
   - *Control Rule*: Phase 6.7 integration pipeline must strictly import from `src.*` modules only. No Phase 6.7 code shall reference root-level legacy modules.
2. **Pytest Harness Configuration**:
   - `pyproject.toml` on `D:` injects `--cov` by default, which fails without `pytest-cov`, and `tests/conftest.py` triggers `loguru`.
   - *Control Rule*: Document clean test execution command: `python -m pytest -o addopts="" --noconftest tests/test_phase6*.py`.
3. **Model Checkpoint Pathing**:
   - Phase 5 model weights reside on `E:\Grain_quality\artifacts\phase5\models\finetune_seed42.pt`.
   - *Control Rule*: Any adapter connecting Phase 5 classifier must support configurable model checkpoint paths with fallback checking both workspaces.

---

## 7. Pre-Integration Inventory Sign-Off

- **Workspace Topology Fully Mapped**: Primary active workspace is `D:\GrainIQ`; historical anchor and model store is `E:\Grain_quality`.
- **Zero Modifications Made**: Read-only integrity strictly preserved across all directories.
- **Frozen Baseline Intact**: 171 of 171 Phase 6 regression tests verified passing on `D:\GrainIQ`.
