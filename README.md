# DhanyaDrishti AI — Rice Grain Morphology & Batch Length Consistency

A local, file-based analysis system for rice-grain morphology and within-batch
length consistency. Phase 6.7 unifies the previously separate Phase 6.1–6.6
milestones into one runnable application with a command-line interface and a
local web interface.

There is **no database** and **no cloud dependency**. Every result is a file on
disk under a batch directory.

---

## What the pipeline actually does

For one overhead photograph of a rice sample:

1. **6.1 Segmentation** — detects candidate grains (connected components), rejects
   objects below/above area thresholds, flags boundary-touching candidates.
2. **6.2 Morphology + calibration** — measures major/minor axis, area, perimeter,
   aspect ratio, circularity, solidity and extent per grain; detects the reference
   coin and derives `pixels_per_mm` **only** from a user-confirmed diameter.
3. **6.3 Batch statistics** — length statistics for two populations:
   *Population A* (all accepted grains) and *Population B* (measured only,
   excluding review-required grains), plus 2.5σ outlier detection.
4. **6.4 Metrological validation** — records validation readiness statuses.
5. **6.5 Categorization** — rule-based batch categorization, reported as
   `CATEGORIZATION_PENDING` while the configuration is unapproved.
6. **6.6 Reporting** — annotated images, 7 statistical charts, Markdown + PDF
   report, interactive HTML inspector.
7. **6.7 Integration** — single entry point, batch persistence, comparison, and an
   optional experimental variety classifier.

## Scientific governance (non-negotiable)

* Measurements are reported in **image pixels** unless a user supplies a
  confirmed coin diameter. **No coin diameter is ever assumed.**
* Calibration, empirical validation and categorization statuses are **never
  upgraded** by the application. The pipeline reports `UNCERTAIN`,
  `VALIDATION_PENDING` and `CATEGORIZATION_PENDING` and leaves them there.
* **No commercial grading**, no quality tiers, no broken/defective claims.
* **No zero-imputation**: review-required grains are excluded from the
  sensitivity population, never replaced with zeros or means.
* Statistics are never altered by the experimental variety classifier.

## Requirements

* Python 3.11+
* See `requirements.txt` for pinned dependencies (PyTorch is only needed for the
  optional variety classifier).

```bash
python -m pip install -r requirements.txt
```

## Command-line usage

```bash
# Pixel-unit analysis (calibration stays UNCERTAIN)
python run_batch_analysis.py \
  --image "Dataset/WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg" \
  --output-dir artifacts/batches/BATCH_REFERENCE \
  --batch-id BATCH_REFERENCE

# With a user-confirmed reference coin diameter
python run_batch_analysis.py --image sample.jpg --output-dir out/BATCH_001 \
  --reference-diameter-mm 25.0
```

Flags: `-i/--image`, `-o/--output-dir`, `-b/--batch-id`,
`--reference-diameter-mm`, `--config`, `--overwrite`.

Exit codes: `0` success, `1` input validation failure, `2` pipeline stage
failure, `3` unexpected failure.

## Local web interface

```bash
python app.py                       # http://127.0.0.1:5000
python app.py --port 8000 --store-root artifacts/batches
```

Routes:

| Route | Purpose |
| --- | --- |
| `GET /` | Upload a photograph, list stored batches |
| `POST /analyze` | Run the full pipeline for the uploaded image |
| `GET /batch/<id>` | Statistics, governance statuses, all deliverables |
| `GET /compare?ids=A&ids=B` | Cross-batch length comparison |
| `GET /artifact/<id>/<path>` | Serve a produced artifact (path-traversal guarded) |
| `GET /api/batches`, `/api/batch/<id>`, `/api/compare` | JSON access |
| `GET /health` | Liveness probe |

Uploads are limited to 24 MiB and validated by extension **and** magic bytes.
Pipeline executions are serialised behind a single lock because Matplotlib is not
thread-safe.

## Frozen-input integrity

Phase 6.7 must not modify any historical artifact. Verify at any time:

```bash
python scripts/verify_frozen_inputs.py
# Checked: 20 files — MATCH: 20 | MISMATCH: 0 | MISSING: 0
```

## Tests

```bash
python -m pytest tests/ -q
```

The suite covers the frozen Phase 6 milestones plus the Phase 6.7 integration,
storage, web-interface and experimental-classifier layers. `tests/test_phase6_7_pipeline.py`
re-runs the real pipeline on the reference photograph and asserts the frozen
values (56 candidates → 46 accepted / 10 rejected, Population A mean 65.2972 px,
CV 10.5726 %, Population B mean 65.5382 px, CV 10.3498 %) within a 1e-4 relative
tolerance.

## Repository layout

```
app.py                     Flask application (Phase 6.7.3)
run_batch_analysis.py      CLI entry point (Phase 6.7.2)
src/
  pipeline/                stage orchestration (6.1–6.6 adapters)
  segmentation/            candidate detection
  morphology/              per-grain measurement
  calibration/             strict reference-object calibration
  statistics/              population length statistics
  validation/              metrological validation readiness
  categorization/          rule-based batch categorization
  export/                  CSV/JSON/Markdown exports
  reporting/               report + interactive inspector builders
  visualization/           annotated images and statistical charts
  batch_manager/           file-based batch store, registry, comparison (6.7.4)
  ui/                      application service for the web interface
  variety_classifier/      optional experimental adapter (6.7.6)
templates/, static/        Jinja2 views and stylesheet
scripts/verify_frozen_inputs.py
configs/                   phase configuration (PENDING_APPROVAL)
artifacts/                 frozen historical outputs; new runs go to artifacts/batches
docs/                      limitations and design notes
```

## Batch storage

Each batch is a directory containing `batch_manifest.json` plus `exports/`,
`images/`, `charts/`, `reports/` and `input/`. The registry
(`artifacts/batches/index.json`) is a cache rebuilt by scanning manifests, so
batches can be copied or deleted without migration.

## Experimental variety classifier (disabled by default)

`src/variety_classifier/adapter.py` wraps the frozen Phase 5 ResNet-50 and linear
probe. It is off unless explicitly enabled, is never called by the analysis
pipeline, writes to a **separate** CSV, and verifies the grain table is untouched
before returning. See `docs/limitations_variety_classifier.md` before enabling it.

## Documentation

* `PRD.md` — product requirements
* `ARCHITECTURE.md` — system architecture
* `MEMORY.md` — project memory and decisions
* `ANTIGRAVITY_PROMPT.md` — working brief
* `docs/limitations_variety_classifier.md` — classifier limitations
