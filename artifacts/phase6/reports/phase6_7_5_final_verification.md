# Phase 6.7.5 — Final Integrated Verification Report

**Milestone:** 6.7.5 — Whole-project verification
**Date:** 2026-11-09
**Environment:** Python 3.11.8 · Windows · CPU-only · torch 2.9.0+cpu

---

## 1. Verification summary

| Gate | Command | Result |
| --- | --- | --- |
| Frozen artifacts unchanged | `python scripts/verify_frozen_inputs.py` | **PASS** — 20/20 MATCH |
| Unified pipeline import | `python -c "import run_batch_analysis"` | **PASS** |
| End-to-end reference run | `python run_batch_analysis.py …` | **PASS** — COMPLETED, 11.72 s, 28 files |
| Frozen values reproduced | `tests/test_phase6_7_pipeline.py` | **PASS** — 20/20 |
| Batch storage & comparison | `tests/test_phase6_7_batch_manager.py` | **PASS** — 19/19 |
| Local web interface | `tests/test_phase6_7_ui.py` | **PASS** — 24/24 |
| Experimental classifier | `tests/test_phase6_7_variety.py` | **PASS** — 11/11 |
| Full repository suite | `python -m pytest tests/ -q` | **PASS** — 362 passed, 75.7 s |
| Live HTTP smoke test | `/health`, `/`, `/batch/<id>` | **PASS** — 200 on all three |

## 2. Full test suite

```
python -m pytest tests/ -q
362 passed, 14 warnings in 75.70s (0:01:15)
```

Composition:

| Suite | Tests |
| --- | ---: |
| Frozen Phase 6.1–6.6 suites (pre-existing) | 288 |
| Phase 6.7.2 pipeline integration (`test_phase6_7_pipeline.py`) | 20 |
| Phase 6.7.4 storage & comparison (`test_phase6_7_batch_manager.py`) | 19 |
| Phase 6.7.3 web interface (`test_phase6_7_ui.py`) | 24 |
| Phase 6.7.6 experimental classifier (`test_phase6_7_variety.py`) | 11 |
| **Total** | **362** |

No pre-existing test was modified, skipped or weakened. The 14 warnings are
pre-existing Matplotlib deprecations in `src/visualization/batch_visualizer.py`
(`vert=` and `labels=` parameters), unrelated to Phase 6.7 and left untouched.

## 3. Frozen-value reproduction (authoritative numbers)

Reference photograph: `Dataset/WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg`

| Quantity | Observed | Frozen |
| --- | ---: | ---: |
| Candidates / accepted / rejected | 56 / 46 / 10 | 56 / 46 / 10 |
| Measured / review / outliers | 45 / 1 / 1 | 45 / 1 / 1 |
| Population A N | 46 | 46 |
| Population A mean (px) | 65.2979 | 65.2972 |
| Population A median (px) | 64.8951 | 64.8950 |
| Population A SD (px) | 6.9040 | 6.9036 |
| Population A CV (%) | 10.5731 | 10.5726 |
| Population B N | 45 | 45 |
| Population B mean (px) | 65.5391 | 65.5382 |
| Population B SD (px) | 6.7833 | 6.7830 |
| Population B CV (%) | 10.3501 | 10.3498 |
| `GRAIN_008` length (px) | 83.81 | 83.81 |
| `GRAIN_037` axes (px) | 54.45 × 15.56 | 54.45 × 15.56 |
| `GRAIN_037` area (px²) / AR | 596.5 / 3.5 | 596.5 / 3.5 |
| Coin diameter detected (px) | 206 | 206 |
| `pixels_per_mm` | `null` | `null` |

Maximum deviation is ≈1.1 × 10⁻⁵ relative, well inside the 1e-4 tolerance used by
both the pre-existing Phase 6.3 suite and the new Phase 6.7.2 suite.

## 4. Governance compliance audit

| Requirement | Evidence |
| --- | --- |
| No commercial grading | `test_output_never_contains_commercial_grading_language`, comparison module notes, UI banner |
| No broken/defect claims | No such vocabulary exists in any module; scanned by tests |
| No fabricated metrics | Reports quote measured values only; unvalidated classifier makes no accuracy claim |
| No assumed coin diameter | `reference_diameter_mm=None` ⇒ `UNCERTAIN`, `pixels_per_mm=null`; asserted in two suites |
| No zero-imputation | Population B excludes `GRAIN_037`; N=45 is asserted, not 46 |
| No status upgrades | `test_governance_statuses_are_never_upgraded` |
| Frozen artifacts preserved | 20/20 SHA-256 MATCH |
| Classifier cannot affect results | Separate CSV, byte-identical grain-table guard, `affects_statistics: false` |

## 5. Deliverable inventory

| Area | Files |
| --- | --- |
| Entry points | `run_batch_analysis.py`, `app.py` |
| Pipeline | `src/pipeline/{batch_pipeline,context,adapters,exceptions,stage_status,variety_adapter}.py` |
| Storage | `src/batch_manager/{store,registry,compare}.py` |
| Web layer | `src/ui/service.py`, `templates/*.html` (5), `static/style.css` |
| Classifier | `src/variety_classifier/adapter.py` |
| Scripts | `scripts/verify_frozen_inputs.py` |
| Tests | 4 new Phase 6.7 modules, 74 tests |
| Docs | `README.md`, `requirements.txt`, `docs/limitations_variety_classifier.md` |
| Reports | `phase6_7_2_execution.md`, `phase6_7_2_integration_test.md`, `phase6_7_3_ui_delivery.md`, `phase6_7_4_batch_persistence.md`, `phase6_7_5_final_verification.md`, `phase6_7_6_variety_adapter.md` |

## 6. Known limitations carried forward

1. **Calibration is unresolved.** No coin diameter is assumed, so all length
   values remain in pixels and do not transfer between capture setups.
2. **Validation is pending.** No empirical ground truth exists for this batch;
   `VALIDATION_PENDING` is reported, never bypassed.
3. **Categorization is pending.** Rule thresholds live in
   `configs/phase6_5_categorization_config.yaml` with
   `configuration_status: PENDING_APPROVAL`, so the engine returns
   `CATEGORIZATION_PENDING` by design.
4. **Phase 5 defects remain recorded**: zero-imputation on `E1_ALL`/`S_A`, the
   head-only latency figure, and the earlier test-partition exposure
   (`artifacts/phase5/reports/phase5_post_s6_audit_addendum.md`). Phase 6.7 does
   not modify Phase 5 results or their stated limitations.
5. **Single-operator web server.** Flask's development server is used
   deliberately; there is no authentication, no TLS and no multi-user isolation.
6. **Shape comparison across batches** is out of scope (length statistics only).

## 7. Conclusion

All Phase 6.7 milestones (6.7.1 audit → 6.7.6 classifier adapter) are delivered
and verified. The project runs as one application from a single CLI command and
from a local web interface, persists batches as files, reproduces the frozen
Phase 6 record within tolerance, and leaves every governance status exactly as the
frozen milestones defined it.

**Phase 6.7: COMPLETE.**
