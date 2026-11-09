# Phase 6.7.8 — Addendum: Real Coin Calibration Applied

**Date:** 2026-11-09
**Supersedes:** the placeholder 25 mm demonstration batch
**Batch:** `BATCH_REFERENCE_22MM` (stored under `artifacts/batches/`)

---

## 1. Operator-supplied reference

| Item | Value |
| --- | --- |
| Reference object | ₹1 coin, operator-measured |
| Confirmed diameter | **22.0 mm** |
| Detected diameter in photograph | 206 px |
| Derived scale factor | **9.363636 px/mm** |
| Calibration state | `VALID` |
| Physical units available | `True` |

The diameter was supplied by the operator and measured with a physical instrument.
It is not a nominal coin size assumed by the software, and no value was inferred
from the image.

## 2. What replaced what

| Batch | Status |
| --- | --- |
| `EXAMPLE_25MM_PLACEHOLDER` | **Deleted.** It existed only to exercise the millimetre path with an illustrative diameter. |
| `BATCH_REFERENCE_22MM` | **Created** with the operator-confirmed diameter; every millimetre value in it is now grounded in that measurement. |

## 3. Findings in millimetres

Population A (all 46 accepted grains):

| Statistic | Pixel | Millimetre |
| --- | ---: | ---: |
| Mean length | 65.2979 px | **6.9736 mm** |
| Median | 64.8951 px | 6.9305 mm |
| Sample SD | 6.9040 px | 0.7373 mm |
| CV | 10.5731 % | 10.5731 % (unchanged) |
| Min | 54.4472 px | 5.8147 mm |
| Max | 83.8120 px | 8.9508 mm |
| Range | 29.3648 px | 3.1360 mm |

Population B (measured only, N=45): mean **6.9993 mm**, CV 10.3501 % — identical
structure to the pixel record, scaled by the single factor.

Landmark grains:

| Grain | Pixel | Millimetre |
| --- | --- | --- |
| `GRAIN_008` (statistical outlier) | 83.81 px | ≈ 8.95 mm |
| `GRAIN_037` (review required) | 54.45 × 15.56 px, 596.5 px² | ≈ 5.81 × 1.66 mm, ≈ 6.80 mm² |

CV is dimensionless and therefore unchanged by calibration. Lengths divide by the
factor, areas by its square. Every millimetre value is reproducible from the
manifest alone, because `pixels_per_mm`, `detected_diameter_px` and
`user_confirmed_diameter_mm` are recorded in `governance_statuses`.

## 4. Interpretation note

A mean grain length of **6.97 mm** with a width of about **1.90 mm** is
physically plausible for milled rice. This is the first batch in the project whose
length statistics are expressed in real physical units rather than pixels, so it is
the first batch whose numbers can be compared with literature values — subject to
the standing caveat that empirical validation remains `VALIDATION_PENDING`.

## 5. Governance

* Calibration state changed from `UNCERTAIN` to `VALID` **because the operator
  supplied a measured reference diameter** — not because any threshold was relaxed.
* `empirical_validation_status` remains `VALIDATION_PENDING`.
* `categorization_status` remains `CATEGORIZATION_PENDING`.
* The frozen pixel export `m6_5_individual_grain_analysis.csv` is unchanged; the
  millimetre table is a separate additive artifact.
* The experimental variety estimate is unaffected (still Basmati 95 % of 40 predicted
  grains, mean confidence 0.7173) and still cannot influence the statistics.
