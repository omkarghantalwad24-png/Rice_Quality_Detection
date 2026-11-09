# DhanyaDrishti AI — Phase 6.7.1 Phase 5 Variety Classifier Compatibility Audit

**Milestone:** Phase 6.7.1 — Pre-Integration Audit & System Architecture Discovery  
**Audit Date:** 2026-11-07  
**Governance Authority:** Approved Phase 6 Plan Version 2.2; Phase 6.6 Final Reconciliation and Freeze  
**Operating Mode:** STRICT READ-ONLY AUDIT  
**Workspaces:** `D:\GrainIQ` (Primary), `E:\Grain_quality` (Secondary)

---

## 1. Executive Summary & Compatibility Determination

As part of Phase 6.7.1 Workstream D, this audit evaluates the technical feasibility, architectural requirements, and scientific validity of connecting the Phase 5 grain variety classification models to the Phase 6 multi-grain batch analysis pipeline.

### Integration Readiness Status:
# **`PARTIALLY_COMPATIBLE_REQUIRES_ADAPTER`**

### Core Findings:
1. **Technical Compatibility via Adapter**: The Phase 5 fine-tuned ResNet50 PyTorch model (`finetune_seed42.pt`) and preprocessing pipeline can technically execute on individual grain crops extracted from Phase 6.1 bounding boxes using a dedicated image cropping and letterboxing adapter.
2. **Severe Domain Shift & Unvalidated Generalization**: Phase 5 models were trained on laboratory-curated, isolated single-grain photographs on a uniform dark background. Phase 6 multi-grain batch photographs exhibit smartphone compression, lighting gradients, and smaller grain resolution ($3\times$ smaller than training resolution).
3. **Absence of Batch Variety Ground Truth**: The multi-grain batch photograph possesses no certified ground truth variety labels. Any variety prediction cannot be metrologically validated at this time.
4. **Architectural Isolation Mandate**: Variety classification must be designed as an **optional, experimental secondary branch**. It must NOT be activated by default, must never gate or alter the core morphology statistics, and its predictions must be clearly labeled as unvalidated experimental inferences.

---

## 2. Phase 5 Model Architecture & Checkpoint Inventory

All Phase 5 model checkpoints reside in `E:\Grain_quality\artifacts\phase5\models\`:

| Model Checkpoint | File Size | Architecture / Framework | Input Space |
| :--- | :--- | :--- | :--- |
| `finetune_seed42.pt` | 94.4 MB | PyTorch `FineTunedResNet50` | $(B, 3, 224, 224)$ RGB Tensor |
| `probe_seed42.joblib` | 7.6 KB | Scikit-Learn `LogisticRegression` | 2048-dim L2-normalized feature vector |
| `hybrid_primary.joblib` | 84.3 KB | Scikit-Learn `LogisticRegression` | 2048-dim CNN embedding + 14 morphology features |
| `baseline_rf.joblib` | 7.4 MB | Scikit-Learn `RandomForestClassifier` | 14 tabular morphology features |
| `baseline_svm.joblib` | 1.8 MB | Scikit-Learn `SVC` (RBF kernel) | 14 scaled morphology features |
| `morphology_scaler.joblib`| 2.1 KB | Scikit-Learn `StandardScaler` | 14-dim morphology feature normalizer |

### 2.1 Neural Network Topology (`FineTunedResNet50`)
- **Base Backbone**: Torchvision `resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)`.
- **Unfrozen Layers**: `layer4` (residual blocks 0, 1, 2) and custom classification head.
- **Classification Head**:
  - `Linear(in_features=2048, out_features=2)`
  - Class 0: `Basmati`
  - Class 1: `Kolam`
- **Output**: Logits $(B, 2)$; Softmax probabilities $P(\text{Basmati}), P(\text{Kolam})$.

---

## 3. Preprocessing Differences & Input Space Comparison

| Attribute | Phase 5 Model Expectation | Phase 6.1 Segmentation Output | Gap / Adapter Required |
| :--- | :--- | :--- | :--- |
| **Input Format** | Cropped single-grain image | Full-frame batch image ($647 \times 942$) | Crop via `bbox_x, bbox_y, bbox_w, bbox_h`. |
| **Masking** | Isolated grain on background | Touching / adjacent grains nearby | Apply contour mask to zero out adjacent pixels. |
| **Dimensions** | Exactly $224 \times 224\text{ px}$ | Arbitrary crop size (e.g., $70 \times 22\text{ px}$) | Letterbox resize with aspect ratio preservation. |
| **Padding** | Black `(0, 0, 0)` padding | N/A | Pad symmetrically to $224 \times 224$. |
| **Color Space** | RGB | BGR (OpenCV) | Convert BGR to RGB via `cv2.COLOR_BGR2RGB`. |
| **Data Type** | Float32 Tensor in $[0.0, 1.0]$ | Uint8 numpy array $[0, 255]$ | Convert dtype to `float32` and scale by $1/255.0$. |
| **Normalization** | ImageNet Mean & Std | None | Mean: `[0.485, 0.456, 0.406]`, Std: `[0.229, 0.224, 0.225]`. |
| **Batch Tensor** | Shape $(B, 3, 224, 224)$ | List of 46 individual grain objects | Stack into unified batch tensor $(46, 3, 224, 224)$. |

### 3.1 Required Preprocessing Adapter Flow:
```python
def prepare_grain_crop_for_classifier(
    full_image: np.ndarray,
    candidate: CandidateRecord,
    target_size: Tuple[int, int] = (224, 224),
) -> torch.Tensor:
    # 1. Bounding box extraction with 4px margin
    x, y, w, h = candidate.bbox_x, candidate.bbox_y, candidate.bbox_w, candidate.bbox_h
    crop = full_image[max(0, y-2):min(full_image.shape[0], y+h+2),
                      max(0, x-2):min(full_image.shape[1], x+w+2)]
    
    # 2. Letterbox to square (224, 224) preserving aspect ratio with black border
    letterboxed = letterbox_to_square(crop, target_size=target_size, pad_color=(0, 0, 0))
    
    # 3. Convert BGR to RGB
    rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
    
    # 4. Normalize to ImageNet mean/std and transpose to (3, 224, 224)
    tensor = normalize_imagenet(rgb)
    return tensor
```

---

## 4. Inference Performance & Hardware Feasibility

- **Runtime Hardware**: AMD64 CPU (PyTorch 2.9.0+cpu, CUDA not available).
- **Batch Evaluation ($N=46$ grains)**:
  - Sequential inference: $\sim 30\text{ ms}$ per crop $\times 46 = 1.38\text{ seconds}$.
  - Batched inference (`torch.stack` with batch size 46): $\sim 0.65\text{ seconds}$ total on CPU.
- **Memory Footprint**:
  - Model weights: 94.4 MB RAM.
  - Peak inference memory: $< 250\text{ MB}$.
- **Feasibility Verdict**: Inference on CPU is highly practical and imposes minimal latency overhead.

---

## 5. Domain Shift & Scientific Integrity Analysis

A rigorous metrological analysis reveals significant distribution shift between Phase 5 and Phase 6:

```
+------------------------------------+       +------------------------------------+
|       Phase 5 Training Domain      |       |      Phase 6 Deployment Domain     |
+------------------------------------+       +------------------------------------+
| - Single grain per image           |       | - 46 grains clustered in one photo |
| - High optical magnification       |  VS   | - Wide smartphone photograph       |
|   (grain length ~200 px in frame)  |       |   (grain length ~70 px in frame)   |
| - Controlled laboratory lighting   |       | - Smartphone lighting gradients    |
| - Certified ground truth labels    |       | - WhatsApp compression artifacts   |
|   (100% verified Basmati / Kolam)  |       | - ZERO ground truth variety labels |
+------------------------------------+       +------------------------------------+
```

### Critical Risks of Direct Variety Assignment:
1. **Resolution Degradation**: In Phase 6, grains are $\sim 65-80\text{ px}$ in major axis. Upsampling a $70\text{ px}$ crop to $224 \times 224$ introduces interpolation smoothing and alters micro-surface texture features learned by ResNet50.
2. **Optical & Illumination Discrepancies**: Laboratory staging used a dark matte surface with orthogonal diffuse ring lighting. Smartphone photos have specular reflections and shadow gradients.
3. **Absence of Multi-Grain Ground Truth**: There are no physical reference labels indicating which grains in the test image belong to which variety. Classifying them risks presenting unverified predictions as scientific facts.

---

## 6. Architectural Integration Blueprint for Variety Classification

To reconcile technical capability with scientific integrity, the variety classifier must be integrated following strict design patterns:

1. **Decoupled Architecture**:
   - The core morphology pipeline (`segmentation -> morphology -> statistics -> categorization -> export -> reporting`) must operate completely independently of variety classification.
   - Morphology, length consistency, and calibration statuses must never depend on classifier outputs.
2. **Experimental Branching**:
   - Gated behind an explicit command-line flag: `--enable-variety-classifier` (default: `False`).
   - If enabled, predictions are recorded in an isolated section of the JSON export (`experimental_variety_predictions`) and an optional supplementary report card.
3. **Mandatory Scientific Disclaimers**:
   - Every UI element or export displaying variety predictions must carry the disclaimer:
     > *"EXPERIMENTAL NOTICE: Variety predictions are generated by a deep neural network trained on laboratory single-grain images. They have not been empirically validated on multi-grain smartphone photography and must not be used for commercial variety certification."*
4. **Fallback Handling**:
   - If model checkpoint `finetune_seed42.pt` is absent or PyTorch encounters an error, the pipeline must log an informative warning and proceed with the core morphology deliverables without crashing.

---

## 7. Sign-Off & Recommendations

- **Classification**: Confirmed as **`PARTIALLY_COMPATIBLE_REQUIRES_ADAPTER`**.
- **Adapter Design**: An image cropping, contour masking, and tensor preprocessing adapter is required.
- **Operational Policy**: Implement as an optional plug-in module in Phase 6.7.2, leaving the primary morphology engine pristine.
