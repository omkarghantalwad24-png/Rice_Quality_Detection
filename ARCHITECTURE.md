# DhanyaDrishti AI — Technical Architecture

## 1. Overview
Two paths:
- Offline training: single-grain dataset → audit → segmentation/calibration → features → traditional ML / ResNet50 / hybrid → evaluation artifacts.
- Online inference: multi-grain image → validation → coin calibration → segmentation → per-grain features and variety predictions → batch aggregation → UI/export.

Do not emit an unvalidated overall quality grade.

## 2. Architecture diagram
```mermaid
flowchart TD
    A[Single-grain dataset: Basmati / Kolam] --> B[Audit and manifest]
    B --> C[Segmentation and coin detection]
    C --> D[Calibration and morphology]
    D --> E[Feature CSV and EDA]
    E --> F[KNN / SVM / Random Forest]
    C --> G[ResNet50 transfer learning]
    G --> H[CNN embeddings]
    D --> I[Morphology features]
    H --> J[Hybrid fusion model]
    I --> J
    F --> K[Evaluation and model comparison]
    G --> K
    J --> K
    K --> L[Versioned model artifacts]

    M[Upload: 20-30 separated grains + coin] --> N[Image validation]
    N --> O[Coin detection and calibration]
    O --> P[OpenCV segmentation]
    P --> Q[Per-grain crops and masks]
    Q --> R[Morphology extraction]
    Q --> S[ResNet50 variety inference]
    R --> T[Optional hybrid inference]
    S --> T
    R --> U[Batch aggregation]
    T --> U
    U --> V[UI, CSV and report]
```

## 3. Components

### Dataset manager
- Read configurable Basmati/Kolam folders.
- Validate label mapping; detect unreadable files and duplicates.
- Create manifest and split manifest with stable IDs and seed.
- Preserve original data.

### Preprocessing
- Read images safely; preserve originals.
- Apply only reproducible preprocessing needed for segmentation.
- Keep config for reproducibility.

### Coin detection/calibration
- Detect coin candidate and measure pixel diameter.
- `pixels_per_mm = detected_coin_diameter_px / verified_coin_diameter_mm`.
- Convert lengths to mm and areas to mm² only if calibration is valid.
- Configurable coin diameter, not hardcoded.
- Status: `valid`, `uncertain`, `failed`.
- If invalid, report pixel units and warning only.
- Calibration assumes coplanarity and limited perspective distortion.

### Grain segmentation
- Begin with thresholding/color-space analysis, morphological cleanup, connected components and contours.
- Exclude coin mask.
- Output grain IDs, masks, bounding boxes, crops, overlays and status.
- Use reviewed configurable filters; don't silently discard candidates.
- If tests show failure, try adaptive thresholding/background estimation/watershed as justified. Do not add a segmentation neural net preemptively.

### Feature service
For every accepted mask calculate:
- Major/minor axis.
- Area and perimeter.
- Aspect ratio.
- Circularity.
- Solidity.
- Extent.
- Equivalent diameter.
- Optional orientation.
Store pixel and calibrated values separately and validate finite values.

### Traditional ML
- KNN, SVM, Random Forest.
- Use sklearn pipelines and training-only scaling.
- Save full pipelines, feature names, class labels, configs and metrics.

### ResNet50
- PyTorch/torchvision preferred unless existing repository has a functional equivalent.
- ImageNet-pretrained ResNet50, two-class output.
- Freeze backbone then optionally fine-tune selected layers.
- Training-only augmentation; deterministic validation/test transforms.
- Checkpoint based on validation metrics.
- Save weights, class map, preprocessing, config, history.
- Extract penultimate embeddings for fusion.
- Variety classifier only.

### Hybrid trainer
- Join embedding and morphology by stable `image_id`, not row order.
- Scale morphology using training split only.
- Train a small MLP or suitable sklearn classifier.
- Compare morphology-only, ResNet50-only and hybrid on identical test split.

### Evaluation
Report balanced accuracy, macro-F1, per-class precision/recall, confusion matrix, runtime, segmentation success/rejection rate, calibration failure rate and manual measurement error. Current single-batch-per-variety dataset limits generalization claims.

### Multi-grain inference
1. Validate image and resolution.
2. Detect coin and estimate calibration.
3. Segment and number grain candidates.
4. Generate crops/masks.
5. Extract morphology and run variety inference.
6. Aggregate per-grain results.
7. Return warnings and exportable report.

Aggregate detected/accepted/rejected counts; mean, median, SD, IQR and coefficient of variation for length, width and aspect ratio; per-grain variety/confidence; outlier flags for review. Do not force a single batch variety if predictions disagree materially.

### Reporting/UI
- Upload and preview.
- Overlay with coin and numbered grain detections.
- Calibration status.
- Per-grain table and batch statistics/plots.
- Variety prediction and confidence.
- CSV export.
- Explain limitations.
- No Standard/Substandard/Low output in current version.

## 4. Suggested stack
Inspect existing workspace first. If no stack exists, use:
- Python, OpenCV, NumPy, pandas, scikit-learn.
- PyTorch + torchvision for ResNet50.
- FastAPI only if a separate API is useful.
- React + Vite if a separate frontend is desired.
- pytest for tests.

Avoid unnecessary packages and incompatible PyTorch/CUDA combinations. Support CPU inference where practical.

## 5. API sketch (optional FastAPI)
- `GET /health`
- `POST /api/analyze` — upload image, return calibration, detections, per-grain features/predictions, batch summary and warnings.
- `GET /api/model-info`
Do not persist user images by default. Validate file type and size.

## 6. Data schemas
Manifest: `image_id`, `image_path`, `variety_label`, `batch_id`, `capture_session`, dimensions, hash, split, audit status.

Feature row: `image_id`, `grain_id`, `variety_label` (training only), major/minor axis px, area px², perimeter px, aspect ratio, circularity, solidity, extent, equivalent diameter px, calibrated fields with units, calibration status, segmentation status.

Inference response: image summary; calibration status and scale; grain array with IDs, boxes, features, prediction, confidence, status/warnings; batch summary; warnings. No quality-grade field.

## 7. Failure handling
- No coin: pixel measurements only, calibration warning.
- Ambiguous coin: flag or request retake.
- Bad segmentation: show overlay and exclude/flag candidate.
- No grains: clear error.
- Corrupt upload: reject safely.
- Missing model: show unavailable; don't silently substitute.
- Too few accepted grains: warn that statistics are limited.
- Uncertain/disagreeing predictions: report disagreement rather than forcing a label.

## 8. Reproducibility and limitations
- Store seeds, versions, split IDs, configs and metrics.
- No hardcoded secrets or local paths.
- Add `.gitignore` for raw data, large checkpoints and caches.
- Test feature formulas, calibration, segmentation filters, serialization and inference response.
- Current data contains intact grains, one batch per variety, no quality labels. Morphology describes shape/consistency; it does not validate overall quality.
