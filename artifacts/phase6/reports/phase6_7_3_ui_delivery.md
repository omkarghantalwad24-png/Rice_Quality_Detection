# Phase 6.7.3 — Local Web Interface Delivery Report

**Milestone:** 6.7.3 — Operator-facing interface
**Status:** COMPLETE
**Stack:** Flask 3.1.2 + Jinja2 3.1.6, server-rendered, no JavaScript build step
**Storage:** file-based (`BatchStore` / `BatchRegistry`); no database

---

## 1. Rationale for the chosen stack

The environment was probed before implementation:

| Candidate | Availability |
| --- | --- |
| Flask + Jinja2 | installed (Flask 3.1.2) |
| FastAPI | installed (JSON-only; would need a separate front end) |
| Streamlit | **not installed** |
| Gradio | **not installed** |
| PySide6 / PyQt5 | **not installed** |

Flask was selected because it is already present, needs no additional runtime,
supports server-side rendering with zero build step, and keeps the application
inspectable as plain Python + HTML.

## 2. Delivered components

| File | Role |
| --- | --- |
| `app.py` | Application factory, routes, JSON API, error handlers, CLI launcher |
| `src/ui/service.py` | `AnalysisService` — the only stateful layer (store, registry, run lock) |
| `templates/base.html` | Shared shell, governance banner, navigation |
| `templates/index.html` | Upload form + stored-batch table |
| `templates/batch_detail.html` | Counts, statistics, governance statuses, galleries, downloads |
| `templates/compare.html` | Batch selection, comparison table, deltas, governance notes |
| `templates/error.html` | 404 / 413 / 500 page |
| `static/style.css` | Single stylesheet, no external assets |

## 3. Routes

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | List batches, upload form |
| POST | `/analyze` | Validate upload, run pipeline, redirect to the new batch |
| GET | `/batch/<batch_id>` | Full batch detail |
| GET | `/compare?ids=…` | Cross-batch comparison |
| GET | `/artifact/<batch_id>/<path>` | Serve a produced artifact |
| GET | `/health` | Liveness |
| GET | `/api/batches` | Batch summaries as JSON |
| GET | `/api/batch/<batch_id>` | Full detail as JSON |
| GET | `/api/compare?ids=…` | Comparison as JSON |

## 4. Safety and correctness measures

| Concern | Measure |
| --- | --- |
| Matplotlib thread-safety | One process-wide `AnalysisService._execution_lock`; all pipeline runs are serialised |
| Path traversal | `BatchStore.artifact_path()` resolves and re-anchors to the batch directory; escaping raises `BatchStoreError` |
| Arbitrary uploads | Extension allow-list **and** magic-byte sniffing (JPEG/PNG/BMP/TIFF); 24 MiB request cap; 20 MiB service cap |
| Malformed identifiers | `^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$`, enforced in the store and mirrored by an HTML `pattern` |
| Duplicate batch ids | `unique_batch_id()` appends `_2`, `_3`, … instead of overwriting |
| Silent overwrite | Impossible: each run writes a fresh batch directory |
| Governed wording | Global banner states pixel units, pending/uncertain statuses, no grading, no defect claims |
| Numeric fidelity | Display formatting only (`num` filter); stored JSON is never rewritten |

## 5. Upload → result flow

1. `POST /analyze` receives the file and optional reference diameter.
2. `AnalysisService.analyze_upload()` validates extension, magic bytes and size,
   then persists the upload under `<store>/_uploads/` with a UTC timestamp prefix.
3. `analyze()` derives a unique batch id, creates the batch directory, and runs
   `BatchAnalysisPipeline` **inside the lock**.
4. The registry is refreshed by scanning manifests; the operator is redirected to
   `/batch/<id>`.
5. Every failure path flashes an explicit message and redirects to the index; no
   partial result is presented as complete.

## 6. Test results

`tests/test_phase6_7_ui.py` — **24 passed**

* **Service (9):** analysis registration, duplicate-id suffixing, reference
  diameter pass-through, missing image, unsupported extension, non-positive
  diameter, non-image magic bytes, unsupported upload suffix, classifier disabled.
* **Routes (15):** index listing, detail rendering (statistics, calibration pill,
  artifacts, PDF link), 404 for unknown batch, artifact serving, 404 for unknown
  artifact, comparable comparison page with delta column, single-selection
  explanation, empty-upload message, successful upload creates a batch, non-numeric
  diameter message, health payload, `api/batches`, `api/batch/<id>` (+404),
  `api/compare` 400 and 200 paths.

The route tests use an injected fake pipeline, so the web layer is verified without
re-running the heavy image pipeline on every test. End-to-end pipeline execution
is covered by `tests/test_phase6_7_pipeline.py`.

## 7. Operational notes

* Launch: `python app.py --port 5000 --store-root artifacts/batches`
* The Flask development server is intentional: this is a local, single-operator
  tool. It must not be exposed to an untrusted network without a production WSGI
  server and authentication, which are explicitly out of scope.
* The secret key defaults to a local-development constant and can be overridden
  with `DHANYA_SECRET_KEY`.

**Milestone 6.7.3: COMPLETE.**
