DhanyaDrishti AI — Product Requirements Document
Version: 1.0 | Status: Implementation baseline
1. Product vision
DhanyaDrishti AI analyzes rice-grain morphology, classifies Basmati vs Kolam, and reports batch-level morphological consistency. A user uploads one photograph containing approximately 20–30 separated grains and a ₹1 coin. The system segments grains, calibrates measurements when possible, predicts variety, and reports morphology statistics.
The project compares:
1. Traditional ML using morphology features.
2. ImageNet-pretrained ResNet50.
3. Hybrid CNN embeddings + morphology features.
2. Dataset facts
- 1,000 single-grain images: 500 Basmati and 500 Kolam in separate folders.
- Every training image contains one intact grain and a ₹1 coin.
- One packet/batch per variety; same camera, distance, lighting, and background.
- The example image has a dark textured background. Test segmentation on real images.
- Real-world input: one image with 20–30 separated grains and one ₹1 coin.
- No broken-grain samples and no quality-grade labels.
- Verify the actual coin diameter; do not assume every ₹1 coin variant has identical dimensions.
3. Scope
In scope
- Dataset audit, duplicate checks, manifest and reproducible split.
- Grain segmentation, coin detection and calibration.
- Morphology feature extraction and exploratory analysis.
- KNN, SVM and Random Forest baselines.
- ResNet50 transfer learning for Basmati/Kolam.
- Hybrid CNN + morphology model.
- Multi-grain inference and batch consistency report.
- UI for upload, visualizations, per-grain results and CSV export.
- Evaluation, tests, documentation and limitations.
Out of scope
- Standard/Substandard/Low quality grading in this version.
- Claims of overall rice quality from morphology alone.
- Broken-grain detection validated from the current intact-only dataset.
- Moisture, nutrition, odor, contamination or other properties not reliably observable from RGB images.
- Claims of generalization to all market rice: only one batch per variety is available.
4. User workflow
1. Upload a multi-grain photograph.
2. View image validation and calibration status.
3. Inspect coin detection and numbered grain masks.
4. View per-grain measurements and variety predictions.
5. View aggregate morphology and consistency statistics.
6. Export per-grain CSV and batch summary.
7. See warnings for failed calibration, poor segmentation or uncertain predictions.
5. Functional requirements
Dataset audit
Create a manifest with image_id, image_path, variety_label, batch_id, capture_session, dimensions, file hash, split and audit status. Detect unreadable images and exact/near duplicates where feasible. Preserve originals.
Segmentation
Start with OpenCV thresholding/color-space analysis, morphology operations, connected components and contours because grains should be separated. Do not assume one threshold works on the textured background. Exclude the coin, filter noise using reviewed/configurable criteria, save masks/crops/overlays, and flag failures instead of silently accepting them. Validate a manually reviewed subset.
Coin calibration
Use a verified actual coin diameter configured in settings:
pixels_per_mm = coin_diameter_pixels / verified_coin_diameter_mm
Convert lengths to mm and areas to mm². Calibration assumes coin and grains are approximately coplanar with limited perspective distortion. Keep pixel measurements too. If calibration fails, report pixel units and a warning; never invent physical units.
Morphology features
Extract:
- Major axis length
- Minor axis length
- Projected mask area
- Perimeter
- Aspect ratio = major axis / minor axis
- Circularity = 4 * pi * area / perimeter^2
- Solidity = area / convex-hull area
- Extent = area / bounding-box area
- Equivalent diameter = sqrt(4 * area / pi)
- Optional orientation
Store pixel and calibrated features separately. Guard against zero denominators and invalid masks. Document definitions and units.
EDA
Compare distributions by variety; plot length vs width, aspect ratios, correlations, histograms and boxplots. Calculate mean, median, SD, IQR and coefficient of variation. Interpret differences as observations about these two batches, not universal variety properties.
Traditional ML
Train KNN, SVM and Random Forest using morphology features. Fit scaling/feature selection on training data only. Tune using validation data or cross-validation. Save full pipelines. Report balanced accuracy, macro-F1, per-class precision/recall, confusion matrix and inference time where practical.
ResNet50
Use ImageNet-pretrained ResNet50 and replace its head for two-class Basmati/Kolam classification. First train the head with backbone frozen, then optionally fine-tune selected layers at a lower learning rate. Use careful augmentations that do not unrealistically distort grain shape. Select checkpoints using validation metrics. Save weights, class mapping, transforms, config and training history. Extract penultimate-layer embeddings for hybrid modeling. ResNet50 is a variety classifier, not a quality grader.
Hybrid model
Join ResNet50 embeddings and morphology rows by stable image_id, not row order. Scale numerical features using training data only. Train a small fusion classifier. Compare morphology-only, ResNet50-only and hybrid models on the same test split. Do not claim fusion improves results unless measured.
Multi-grain inference
Accept one image with ~20–30 separated grains and one coin. Validate the image, detect/calibrate the coin, segment and number grains, create crops/masks, run morphology and variety inference, and aggregate results. Report detected/accepted/rejected counts and rejection reasons. The coin must not be counted as a grain. Validate training/inference crop consistency.
Morphological consistency report
Include detected/accepted counts, per-grain predictions, mean/median/SD/IQR/CV for length, width and aspect ratio, plots, morphology summaries, calibration/segmentation status and outliers flagged for review (not confirmed defects). Do not output Standard/Substandard/Low grades.
Export
Export per-grain results and batch summary as CSV and optionally a printable report. Include units, model version, calibration status and warnings. Never show placeholder metrics as real.
6. Non-functional requirements
- Reproducible configs and random seeds.
- Modular, testable code.
- Configurable paths; no machine-specific hardcoded paths.
- Preserve raw images and keep processed data separate.
- Clear error messages and logs.
- CPU inference where practical; document GPU training requirements.
- Never claim unsupported quality grades.
7. Evaluation
- Check duplicates before splitting.
- Use a reproducible stratified split (e.g. 70/15/15) only if each image is a distinct physical grain and no duplicates/leakage remain.
- Keep the test set untouched during tuning.
- Validate some grain dimensions against manual caliper measurements and report error.
- Evaluate multi-grain segmentation separately from classifier accuracy.
- Report balanced accuracy, macro-F1, per-class metrics, confusion matrices, segmentation success/rejection rates, calibration failures and runtime.
- Only one batch per variety means no strong claim of generalization to new batches.
8. Acceptance criteria
- Reproducible manifest and audit report.
- Reviewable masks/overlays and explicit calibration status.
- Feature CSV with definitions and units.
- Traditional ML, ResNet50 and hybrid experiments run on the same split.
- Multi-grain image produces per-grain measurements, variety predictions and batch statistics.
- Failed calibration/segmentation is surfaced.
- No unvalidated quality-grade claims.
- Setup and limitations documented.
9. Suggested repository structure
dhanyadrishti-ai/
├── README.md
├── PRD.md
├── MEMORY.md
├── ARCHITECTURE.md
├── ANTIGRAVITY_PROMPT.md
├── configs/
├── data/{raw,processed,masks,manifests}/
├── artifacts/{models,metrics,reports}/
├── src/{data,preprocessing,segmentation,calibration,features,models,evaluation,inference,reporting}/
├── app/
├── tests/
├── notebooks/
└── scripts/