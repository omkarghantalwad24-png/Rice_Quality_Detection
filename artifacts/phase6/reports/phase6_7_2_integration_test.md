# Phase 6.7.2 — Integration Test Report

**Suite:** `tests/test_phase6_7_pipeline.py`
**Result:** 20 passed (17.4 s, includes one full real-pipeline execution)

---

## 1. Test strategy

The Phase 6.7 tests are additive. No existing Phase 6 test was modified, skipped
or weakened, and no expected value was changed. The new suite re-runs the **real**
pipeline on the canonical reference photograph once per module (session-scoped
fixture) and then asserts the frozen Phase 6 record against the produced files —
not against hard-coded in-memory structures.

## 2. Coverage

### 2.1 Frozen reproduction (10 tests)

| Test | Assertion |
| --- | --- |
| `test_candidate_inventory_matches_frozen_record` | counts dict equals 56/46/10/45/1/1 exactly |
| `test_all_rejections_are_too_small` | every rejection reason is `REJECT_TOO_SMALL`, areas within 14–208 px² |
| `test_population_a_statistics_match_frozen_record` | N=46, review grains included, mean/median/SD/CV/min/max within 1e-4 relative |
| `test_population_b_statistics_match_frozen_record` | N=45, review grains excluded, same tolerance |
| `test_calibration_remains_uncertain_without_user_reference` | `UNCERTAIN`, no physical units, `px` unit, validation/categorization pending |
| `test_governance_statuses_are_never_upgraded` | no value equals CALIBRATED / VALIDATED / APPROVED / CERTIFIED / GRADED |
| `test_coin_reference_geometry_matches_frozen_record` | 206 px detected diameter, `pixels_per_mm is None` |
| `test_outlier_grain_matches_frozen_record` | `GRAIN_008` flagged, 83.81 px |
| `test_review_required_grain_matches_frozen_record` | `GRAIN_037` review-required, 54.45 × 15.56, 596.5 px², AR 3.5 |
| `test_all_expected_deliverables_are_written` | 14 named files present, ≥ 7 charts |

### 2.2 Manifest integrity (1 test)

`test_manifest_is_machine_readable_and_self_consistent` — batch id, `COMPLETED`
status, 64-hex SHA-256 of the input, empty `errors`, and **every** path listed in
`generated_artifacts` resolves to an existing file.

### 2.3 Frozen-input integrity (1 test)

`test_all_frozen_inputs_still_match_recorded_hashes` — exactly 20 recorded inputs,
all `MATCH` (delegates to `scripts/verify_frozen_inputs.py`).

### 2.4 CLI contracts (5 tests)

| Test | Behaviour verified |
| --- | --- |
| missing image | `InputValidationError` |
| unsupported extension | `InputValidationError` |
| zero reference diameter | `InputValidationError` |
| malformed batch id | `InputValidationError` |
| omitted batch id | derived from image stem, starts with `BATCH_`, no spaces |

### 2.5 Storage + comparison integration (3 tests)

| Test | Behaviour verified |
| --- | --- |
| store/registry round trip | real manifest registers with the correct flattened summary |
| artifact traversal | `../../secrets.txt` raises `BatchStoreError` |
| identical-batch comparison | `COMPARABLE`, deltas exactly 0, pixel + grading governance notes present |

## 3. Failure modes deliberately exercised

* A pipeline run without a user-supplied reference diameter must **not** infer one.
* A harvested manifest whose population block is nested (`statistics`) must be
  read correctly by the registry (this was a real defect found in the console
  printer: `KeyError: 'sample_count_n'`).
* Path traversal into another batch or the filesystem must be impossible.
* Comparison must refuse batches with missing statistics rather than producing
  `None` deltas.

## 4. Execution log

```
python -m pytest tests/test_phase6_7_pipeline.py -q
....................                                                     [100%]
20 passed, 2 warnings in 17.36s
```

Warnings are pre-existing Matplotlib deprecations in
`src/visualization/batch_visualizer.py` (`vert=`, `labels=`), unchanged by this
milestone and out of scope.

## 5. Conclusion

The unified pipeline is verified end-to-end against the frozen Phase 6 record.
**Milestone 6.7.2 integration testing: PASS.**
