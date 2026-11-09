# Experimental Variety Classifier — Limitations

**Status: EXPERIMENTAL. Disabled by default. Not validated for batch photographs.**

The variety classifier exists to demonstrate a possible extension. It is not part
of the morphology or length-consistency analysis, and no reported measurement,
statistic, calibration, validation or categorization status depends on it.

---

## 1. What is reused

| Component | Artifact | Role |
| --- | --- | --- |
| F2b fine-tuned ResNet-50 | `artifacts/phase5/models/finetune_seed42.pt` | Primary prediction |
| F2a linear probe | `artifacts/phase5/models/probe_seed42.joblib` | Independent cross-check |

* Checkpoint format: plain `state_dict`, `fc.weight` shaped `[2, 2048]`.
* Class order: `0 = Basmati`, `1 = Kolam`.
* Both models are loaded read-only on CPU; nothing is trained or fine-tuned here.

## 2. Why it is not presented as validated

### 2.1 Domain shift (the dominant limitation)

The Phase 5 models were trained on **224 × 224 crops in which a single grain fills
the frame**. The Phase 6 batch pipeline measures grains of roughly
**65 × 18 px** on a full overhead photograph. Classifying such a grain requires
upscaling by about **3.2×**, producing a small, blurry, differently-framed crop
with different background statistics.

The training distribution and the inference distribution therefore differ in
scale, framing, illumination and sensor noise. No calibration or threshold was
tuned for this domain, and no accuracy figure is claimed for it.

### 2.2 No ground truth at batch level

The frozen Phase 5 evaluation used a held-out split with known labels. Batch
photographs carry no per-grain variety labels, so batch-level accuracy cannot be
measured at all. Any statement about batch accuracy would be fabricated.

### 2.3 Models excluded from evaluation

The Phase 5 calibration audit marked two families as `NOT EVALUABLE` under the
pixel-only regime:

* **F1 KNN** — designated fallback, but requires millimetre calibration.
* **F3 hybrid** — depends on calibrated physical features.

Neither is used here.

### 2.4 No provenance for batches

The batch manifest does not record the variety of the photographed sample. A
prediction therefore cannot be checked against the operator's declaration.

## 3. How the isolation is enforced

1. `VarietyClassifierAdapter(enabled=False)` is the default and imports no
   PyTorch code until enabled.
2. The analysis pipeline (`src/pipeline/batch_pipeline.py`) never imports the
   classifier.
3. `src/pipeline/variety_adapter.py` writes predictions to a **separate** CSV and
   asserts that the grain measurement table is byte-identical (size and mtime)
   after inference. Any change aborts the call.
4. Every prediction carries `status = PREDICTED`, the domain-shift note, and the
   governance record with `affects_statistics: false`.
5. When the classifier is disabled or its models are absent, **no artifact is
   written at all**.

## 4. Enabling it

```python
from src.pipeline.variety_adapter import attach_variety_predictions
from src.variety_classifier.adapter import VarietyClassifierAdapter

adapter = VarietyClassifierAdapter(enabled=True)   # requires torch + torchvision
summary = attach_variety_predictions(
    image_path="Dataset/reference.jpeg",
    grain_csv_path="artifacts/batches/BATCH_X/exports/m6_5_individual_grain_analysis.csv",
    adapter=adapter,
    output_csv="artifacts/batches/BATCH_X/exports/experimental_variety_predictions.csv",
)
print(summary["status"], summary["predictions_written"], summary["probe_agreement_rate"])
```

`predict()` never raises: it returns a status of `DISABLED`, `NOT_EVALUABLE`,
`INSUFFICIENT_CROP` or `INFERENCE_ERROR` with an explanatory note.

## 5. Permitted and prohibited uses

**Permitted**

* Exploratory inspection of a batch alongside the measured morphology.
* A worked example of keeping an optional model isolated from governed outputs.

**Prohibited**

* Reporting a batch as a named variety in a commercial or regulatory context.
* Using predictions to filter, weight or reclassify grains in the statistics.
* Presenting the Basmati/Kolam labels as a validated identification.
* Quoting any accuracy or confidence figure as performance on batch photographs.

## 6. Known latency

Inference is CPU-only and measured per crop by the adapter
(`latency_ms` is recorded in the output CSV). The Phase 5 "0.46 ms" figure
referred to the classifier head only; full forward-pass latency is far higher and
was never measured in Phase 5. The Phase 6.7 tests measure the real
end-to-end per-crop latency instead of reusing that number.
