# Antigravity Master Prompt — Build DhanyaDrishti AI

You are the lead engineer implementing DhanyaDrishti AI, a research prototype for rice morphology, Basmati/Kolam variety classification, and batch-level morphological consistency reporting.

## Before coding
1. Inspect the entire existing workspace and preserve working code.
2. Read `PRD.md`, `MEMORY.md`, and `ARCHITECTURE.md` fully. Treat them as source of truth.
3. Create a concise implementation plan with milestones, risks, dependencies and the first vertical slice.
4. Do not claim a test passed unless you actually ran it and inspected its output.
5. Do not stop after a scaffold or plan; proceed through implementation and integration.

## Facts and constraints
- 1,000 single-grain images: 500 Basmati and 500 Kolam in separate folders.
- Every training image has one intact grain and a ₹1 coin.
- One packet/batch per variety; same camera, distance, lighting and background.
- Example background is dark and textured.
- Real-world upload: approximately 20–30 separated grains plus one ₹1 coin.
- No defect or quality-grade labels.
- Final scope: variety prediction, morphological measurements, batch consistency report.
- Do not implement or claim Standard/Substandard/Low grading in this version.
- Never invent metrics, coin diameter, thresholds, labels, data paths or test results.

## Implement in milestones

### 1. Dataset audit
Inspect actual data folders. Make paths configurable. Create manifest with stable IDs, labels, dimensions, hashes, audit status and split. Detect corrupt images and duplicates before splitting. If data is missing, report the blocker; do not create fake data.

### 2. Segmentation and calibration
Implement modular OpenCV coin detection and grain segmentation. Start with thresholding/color analysis, morphological cleanup and contours because grains should be separated. Test on real images; do not assume the textured background is trivial. Exclude coin from grain candidates. Save masks, crops, numbered overlays and failure statuses. Configure the verified physical coin diameter; do not assume all ₹1 coin variants share a diameter. If calibration fails, report pixel units and a warning rather than fake millimeters. Review segmentation on a representative sample.

### 3. Morphology
Extract major/minor axis, area, perimeter, aspect ratio, circularity, solidity, extent, equivalent diameter and optional orientation. Keep pixel and calibrated values separately. Guard against invalid masks and zero denominators. Export `morphology_features.csv`. Add unit tests for formulas and calibration math.

### 4. EDA and traditional ML
Generate statistics and plots by variety. Train KNN, SVM and Random Forest using morphology features. Use pipelines; fit scaling/feature selection on training data only. Save full pipelines and metrics.

### 5. ResNet50
Use ImageNet-pretrained ResNet50, preferably PyTorch/torchvision unless the existing project has a working equivalent. Replace final layer with two-class Basmati/Kolam head. Train head first, then optionally fine-tune selected layers. Use conservative augmentation and deterministic validation/test transforms. Select checkpoint by validation metrics. Save model, class map, transforms, config, history and test metrics. Extract penultimate embeddings for hybrid modeling. Do not use ResNet50 as a quality grader.

### 6. Hybrid model
Join CNN embeddings and morphology features by stable image ID, never assumed row order. Fit numeric scaling on training data only. Train a fusion classifier. Compare morphology-only, ResNet50-only and hybrid models on the same split. Do not claim hybrid superiority unless results support it.

### 7. Multi-grain inference
Accept image with 20–30 non-touching grains and coin. Validate upload, detect coin, segment and number grains, generate crops/masks, run morphology and variety inference, and aggregate measurements. Report detected/accepted/rejected counts and failure reasons. Show overlay, calibration status, per-grain table, batch stats and warnings. Validate this workflow separately from classifier accuracy.

### 8. UI and exports
Build a clean interface adapted to the existing stack. Include upload/preview, progress, actionable errors, segmentation overlay, grain count, calibration status, per-grain table, distribution charts, batch statistics, variety predictions/confidence, outlier flags labelled “for review,” CSV export and limitations. Do not show a fake quality-grade card.

### 9. Evaluation and documentation
- Deduplicate before split.
- Use a reproducible stratified split such as 70/15/15 only if each image is a distinct grain and leakage is addressed.
- Reserve test set for final evaluation.
- Report balanced accuracy, macro-F1, per-class precision/recall, confusion matrix, runtime, segmentation success/rejection and calibration failures.
- Validate a subset of dimensions against manual caliper measurements.
- State that one batch per variety does not prove generalization to new batches.
- Add README setup/training/evaluation/inference/troubleshooting/limitations.
- Add `.gitignore`, tests and compatible pinned dependencies.
- Make CPU inference possible where practical; document GPU training.
- Do not persist uploaded images by default.

## Definition of done
1. Dataset audit runs and writes a manifest.
2. Segmentation/calibration produces reviewable overlays and statuses.
3. Feature extraction writes valid CSV rows and passes tests.
4. KNN, SVM, Random Forest, ResNet50 and hybrid scripts run on available data.
5. All models are compared on the same held-out split with honest metrics.
6. Multi-grain image runs end-to-end and failures are surfaced.
7. UI shows morphology/consistency report and exports CSV.
8. README and project memory are up to date.
9. Tests actually run and results are reported.
10. No unsupported quality-grade claims are shown.

## Work protocol
After each milestone, report changed files, exact test commands and actual results, blockers and next steps. Ask me only when a genuinely blocking choice or missing resource requires input. Do not overwrite existing user data or working code without inspection.
