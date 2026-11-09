# Phase 6.7.6 — Experimental Variety Classifier Adapter Report

**Milestone:** 6.7.6 — Optional experimental classifier
**Status:** COMPLETE — delivered, disabled by default, isolated from governed outputs
**Models reused read-only:** F2b fine-tuned ResNet-50, F2a linear probe

---

## 1. Model provenance

| Item | Verified value |
| --- | --- |
| Checkpoint | `artifacts/phase5/models/finetune_seed42.pt` |
| Checkpoint format | plain `state_dict` (no wrapper dict) |
| Classifier head | `fc.weight` shape `[2, 2048]` |
| Class order | `0 = Basmati`, `1 = Kolam` |
| Probe | `artifacts/phase5/models/probe_seed42.joblib` — `LogisticRegression`, `C=10`, 2048 features |
| Device | CPU only |

F1 (KNN) and F3 (hybrid) were deliberately **not** wired in: the Phase 5
calibration audit marked both `NOT EVALUABLE` under the pixel-only regime.

## 2. Delivered components

| File | Responsibility |
| --- | --- |
| `src/variety_classifier/adapter.py` | Lazy loader, deterministic preprocessing, prediction + probe cross-check, governance record |
| `src/variety_classifier/__init__.py` | Public exports |
| `src/pipeline/variety_adapter.py` | Batch-level attachment: crops grains from the original photograph, writes a separate CSV, verifies the grain table is untouched |
| `docs/limitations_variety_classifier.md` | Documented limitations, permitted/prohibited uses, enabling instructions |

## 3. Isolation evidence

| Guarantee | Mechanism |
| --- | --- |
| Off by default | `VarietyClassifierAdapter(enabled=False)`; no torch import before enabling |
| Pipeline independence | `src/pipeline/batch_pipeline.py` never imports the classifier |
| Separate output | Predictions go to a distinct CSV; nothing is merged into `m6_5_individual_grain_analysis.csv` |
| Byte-identical source table | `attach_variety_predictions()` records `(size, mtime_ns)` before inference and raises `RuntimeError` if it changed |
| No artifact when disabled | Disabled/unloadable path returns a status and writes **no file** |
| Never raises | `predict()` returns `DISABLED`, `NOT_EVALUABLE`, `INSUFFICIENT_CROP` or `INFERENCE_ERROR` with a note |
| Explicit governance | `governance()` reports `affects_statistics/affects_categorization/affects_calibration = False` and `validated_for_batch_photographs = False` |

## 4. Domain shift (the headline caveat)

Phase 5 trained on **224 × 224 crops with the grain filling the frame**. Batch
grains measure about **65 × 18 px**, requiring roughly **3.2×** upscaling with
different framing, background and noise. No threshold was retuned for this domain
and no accuracy is claimed for it. Every prediction carries the domain-shift note,
and `docs/limitations_variety_classifier.md` states that batch-level accuracy
cannot be measured because batch photographs carry no per-grain variety labels.

## 5. Test results

`tests/test_phase6_7_variety.py` — **11 passed** (model-dependent tests executed for real)

| Group | Tests | Evidence |
| --- | --- | --- |
| Governance (6) | disabled default, governance record contents, disabled prediction, enabled-without-models, tiny crop, empty crop | statuses returned before any inference |
| Inference (2) | real crop from `GRAIN_008`'s frozen bbox (447,158,52,70) | `PREDICTED`, variety ∈ {Basmati, Kolam}, probabilities sum to 1 (1e-5), `latency_ms > 0`, domain-shift note present |
| Inference (2) | determinism | repeated calls return identical variety and confidence to 1e-6 |
| Attachment (3) | disabled writes nothing; enabled writes a separate CSV with the source table byte-identical; missing image is `NOT_EVALUABLE` | `predictions_written`, `probe_agreement_rate`, per-crop latency recorded |

Latency is **measured per crop** by the adapter. The Phase 5 "0.46 ms" figure is
not reused: it described the classifier head only, not a full forward pass.

## 6. Why it cannot affect reported results

The statistics pipeline consumes `SingleGrainRecord` objects produced by
segmentation, morphology, calibration and statistics stages. The variety module
never participates in that chain, receives no pipeline object, and cannot mutate
the measurement table (enforced at runtime). Consequently Population A/B
statistics, the outlier set, review flags, calibration and categorization statuses
are bit-identical whether the classifier is enabled or not.

**Milestone 6.7.6: COMPLETE.**
