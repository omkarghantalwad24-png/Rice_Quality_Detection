# Phase 6.7.4 — File-Based Batch Persistence & Comparison Report

**Milestone:** 6.7.4 — Batch storage, registry, cross-batch comparison
**Status:** COMPLETE
**Constraint honoured:** no database of any kind; JSON/CSV/images on disk only

---

## 1. Why file-based storage

The project is explicitly a local, dependency-light application. Adding a database
would introduce a server process, migration state and a second source of truth for
measurements that already exist as governed files. Instead, each batch *is* its
directory: the pipeline's `batch_manifest.json` is the authoritative record, and
the registry is a disposable cache.

## 2. Delivered components

| File | Responsibility |
| --- | --- |
| `src/batch_manager/store.py` | Batch directory layout, id validation, unique naming, upload persistence, traversal-safe artifact resolution |
| `src/batch_manager/registry.py` | `BatchSummary` projection and `index.json` cache rebuilt from manifests |
| `src/batch_manager/compare.py` | Descriptive cross-batch comparison with unit/calibration guardrails |

### 2.1 On-disk layout

```
artifacts/batches/
  index.json                     registry cache (schema_version 6.7.4)
  _uploads/<timestamp>_<name>.jpg
  BATCH_REFERENCE_SMOKE/
    batch_manifest.json
    exports/ images/ charts/ reports/ input/
```

### 2.2 `BatchSummary`

Flattened, display-ready projection of a manifest: identifiers, input hash,
candidate counts, Population A statistics (mean/median/SD/CV/min/max), unit,
calibration status, physical-unit flag, validation status, categorization status,
overall status, duration, reference diameter and pipeline warnings.

The projection reads the manifest's **nested** `population_statistics.population_a.statistics`
block. Both flat and nested layouts are accepted by `_get()`/`_as_float()` so the
registry does not break if a future milestone adds fields.

### 2.3 Registry behaviour

* `refresh()` scans every directory containing a manifest, skips `_uploads` and
  manifest-less directories, sorts newest-first, and rewrites `index.json`.
* `summaries()` reuses the cache only when the set of batch ids on disk matches the
  cache exactly; otherwise it refreshes. Copying or deleting a batch directory is
  therefore sufficient — no migration, no stale entries.
* A cache written by a different `schema_version` is ignored and rebuilt.

### 2.4 Comparison guardrails

| Rule | Enforcement |
| --- | --- |
| At least two batches | `NOT_COMPARABLE` with an explicit reason |
| Identical measurement unit | mixed `px`/`mm` batches are refused |
| Consistent calibration regime | `CALIBRATED` mixed with `UNCERTAIN` is refused |
| Complete statistics | any missing mean/CV is refused, never rendered as `None` or 0 |
| No ranking or grading | deltas only, relative to an explicit or first baseline |
| Governance always attached | pixel-unit note, no-grading note, provisional-status note |

Comparison output contains descriptive statistics and differences. It contains no
grade, tier, rank, "best/worst", "premium" or defect language — asserted by test.

## 3. Test results

`tests/test_phase6_7_batch_manager.py` — **19 passed**

| Group | Tests | Highlights |
| --- | --- | --- |
| Store (7) | identifier validation, traversal rejection, unique suffixing, upload sanitisation, manifest-less directory filtering, missing-manifest error | `../../etc/passwd` and absolute paths both raise `BatchStoreError` |
| Registry (4) | nested-statistics flattening, index write, cache invalidation on new batch, unknown-id lookup | index payload records `schema_version` and `batch_count` |
| Comparison (8) | single-batch refusal, deltas, mixed units, calibration mismatch, missing statistics, explicit baseline, grading-language scan, mandatory notes | delta of identical manifests is exactly 0 |

Integration with a real pipeline run is covered in
`tests/test_phase6_7_pipeline.py::TestBatchStorageIntegration` (manifest round-trip,
traversal block, identical-batch comparison through the real store).

## 4. Known limitations

* The index is a cache; two concurrent writers could race on `index.json`. The
  web application serialises pipeline runs behind one lock and is single-operator,
  so this is accepted and documented rather than solved with file locking.
* Deleting a batch is exposed only as `BatchStore.clear_batch()` and is not wired
  to any route; there is no destructive operation in the UI.
* Comparison is limited to length statistics and counts; morphology-shape
  comparison across batches is out of scope for this milestone.

**Milestone 6.7.4: COMPLETE.**
