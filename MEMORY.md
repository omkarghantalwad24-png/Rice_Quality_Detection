DhanyaDrishti AI — Project Memory
Read this file before making changes. Update it when a project decision changes.
Identity
- Name: DhanyaDrishti AI.
- Research prototype for rice morphology, Basmati/Kolam classification and batch consistency reporting.
- Not a certified commercial rice grading system.
Dataset and capture facts
- 1,000 single-grain images: 500 Basmati and 500 Kolam, in separate folders.
- Each image contains one intact grain and a ₹1 coin.
- One packet/batch per variety.
- Same camera, distance, lighting and background.
- Example background is dark and textured; segmentation must be tested on actual images.
- Real-world input: one image with about 20–30 separated grains and one ₹1 coin.
- No quality labels and no broken-grain examples.
Decisions
1. Use ImageNet-pretrained ResNet50 for Basmati/Kolam classification.
2. Train KNN, SVM and Random Forest morphology baselines.
3. Train a hybrid model from ResNet50 embeddings plus morphology features.
4. Compare all models on the same held-out split.
5. Start multi-grain segmentation with OpenCV thresholding/color analysis/contours; add complexity only if real tests show failures.
6. Verify the actual coin diameter; do not assume every ₹1 coin variant has the same diameter.
7. Keep pixel and calibrated measurements separately. Physical calibration assumes coin and grains are approximately coplanar with limited perspective distortion.
8. Final output: variety prediction, morphological measurements and batch consistency report.
9. Do not implement or claim validated Standard/Substandard/Low grading in this version.
10. Call unusual measurements “morphological outliers for review,” not confirmed defects.
11. One batch per variety limits generalization claims.
12. Use transfer learning and careful augmentation because the dataset is small.
Morphological features
Core: major axis, minor axis, projected area, perimeter, aspect ratio, circularity, solidity, extent.
Additional: equivalent diameter and optional orientation.
Definitions:
- Aspect ratio = major/minor axis.
- Circularity = 4piarea/perimeter².
- Solidity = area/convex hull area.
- Extent = area/bounding-box area.
- Equivalent diameter = sqrt(4*area/pi).
  Keep units explicit and guard invalid masks/zero denominators.
Evaluation rules
- Deduplicate before splitting.
- Ensure each image is a distinct physical grain if using a random stratified split.
- Fit scaling/feature selection only on training data.
- Tune on validation data; reserve test for final evaluation.
- Metrics: balanced accuracy, macro-F1, per-class precision/recall, confusion matrix and runtime where practical.
- Validate a subset of dimensions against manual caliper measurements.
- Test multi-grain segmentation separately.
- Do not fabricate metrics.
- Current results do not prove generalization to new batches.
- Phase 4.2 group-aware sensitivity check (artifacts/phase4_2/) groups suspected same-grain captures before splitting, then refits all 12 configurations. Physical-feature models stayed at 100% balanced accuracy under both grouping thresholds; shape-only models stayed in the 0.88–0.95 band. Treat Phase 4 point estimates as split-dependent, not as leakage-inflated.
Quality scope
Morphological characterization only. A real quality grade requires independently verified criteria/samples and possibly physical tests. Current data cannot train a reliable three-class quality classifier.
Engineering preferences
- Modular and testable components.
- Configurable paths; no absolute machine-specific paths or secrets.
- Preserve originals.
- Add setup guide, tests, reproducible scripts and .gitignore.
- Make CPU inference possible where practical and document GPU requirements.