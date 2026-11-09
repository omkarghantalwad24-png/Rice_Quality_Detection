# Phase 6.7.8 — Millimetre Reporting Report

**Milestone:** 6.7.8 — Per-grain findings in millimetres
**Status:** COMPLETE
**Request:** report per-grain findings in mm rather than px.

---

## 1. The constraint that shapes the design

Millimetres require a physical scale. The pipeline derives one only from a
reference object whose **real diameter the operator confirms**:

```
pixels_per_mm = detected_coin_diameter_px / user_confirmed_diameter_mm
```

The project forbids assuming a coin diameter. Therefore millimetre output is
**available only for calibrated batches**, and every uncalibrated batch continues
to report pixels with an explicit explanation of how to obtain millimetres.

For the reference photograph the coin is detected at **206 px**. With a confirmed
25.00 mm diameter the factor is **8.2400 px/mm**.

## 2. What was added

| File | Change |
| --- | --- |
| `src/pipeline/units.py` | New conversion layer: factor extraction, length/area conversion, statistics conversion, mm table formatting |
| `src/pipeline/context.py` | Manifest now records `pixels_per_mm`, `detected_diameter_px`, `user_confirmed_diameter_mm` under `governance_statuses` |
| `src/pipeline/findings.py` | Writes `exports/per_grain_measurements_mm.csv`; adds `length_statistics_mm`, `length_statistics_mm_population_b`, `measurement_unit`, `per_grain_mm_table`; findings board prints LENGTH in mm |
| `src/ui/service.py` | Per-grain table carries display unit and mm values; detail exposes `measurement_unit` and `pixels_per_mm` |
| `templates/batch_detail.html` | Per-grain and statistics tables switch to mm headers and values when calibrated; uncalibrated batches show a calibration prompt |
| `run_batch_analysis.py` | Prints the mm summary and the mm table path, or explains that calibration is required |

### 2.1 Why the pixel export is unchanged

`exports/m6_5_individual_grain_analysis.csv` is a frozen Phase 6.5 contract
(asserted by `tests/test_phase6_5_categorization.py::test_individual_grain_csv_schema`).
Rather than mutate it, the millimetre view is a **new, additive artifact**:
`exports/per_grain_measurements_mm.csv`. The pixel table remains byte-identical,
and tests assert that it is not modified by the conversion.

## 3. Conversion rules

| Quantity | Conversion | Note |
| --- | --- | --- |
| Length, width, perimeter | `px / factor` | Exact |
| Area | `px / factor²` | Exactly as the morphology stage computes it |
| CV (%) | unchanged | Dimensionless; calibration must not alter consistency metrics |
| Mean / median / SD / min / max | scaled by `px / factor` | SD scales linearly |
| Aspect ratio | unchanged | Dimensionless |

The morphology stage already computes `major_axis_mm`, `minor_axis_mm`,
`area_mm2` and `perimeter_mm` as exactly these divisions, so the conversion
reproduces the pipeline's own physical values rather than inventing new ones.

## 4. Verified output

Command:

```
python run_batch_analysis.py --image "Dataset/WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg" \
  --output-dir artifacts/batches/EXAMPLE_25MM_PLACEHOLDER --batch-id EXAMPLE_25MM_PLACEHOLDER \
  --reference-diameter-mm 25
```

Observed:

```
Length (mm):  mean 7.92 | median 7.88 | SD 0.84 | CV 10.57% | px/mm 8.2400
Per-grain mm table: ...\exports\per_grain_measurements_mm.csv
```

| Quantity | Pixel | Millimetre |
| --- | ---: | ---: |
| Mean length (Population A, N=46) | 65.2979 px | 7.9245 mm |
| Median | 64.8951 px | 7.8756 mm |
| Sample SD | 6.9040 px | 0.8379 mm |
| CV | 10.5731 % | 10.5731 % (unchanged) |
| Min / Max | 54.4472 / 83.812 px | 6.6077 / 10.1714 mm |

Per-grain table excerpt:

```
candidate_id,length_mm,width_mm,area_mm2,perimeter_mm,aspect_ratio,measurement_status
GRAIN_001,7.3750,2.1881,12.2685,17.3786,3.3710,MEASURED
GRAIN_002,6.6311,2.4235,12.2685,16.1468,2.7360,MEASURED
GRAIN_003,7.6068,1.8847,11.2522,17.5376,4.0360,MEASURED
```

Statistics remain in pixels in the manifest (`measurement_unit: "px"`); the
factor is recorded alongside so the millimetre view is reproducible from the
manifest alone.

## 5. Web interface

Calibrated batch: table headers render **Length mm / Width mm / Area mm²**, the
statistics table shows millimetre values, and a line states the factor and the
operator-confirmed diameter. Uncalibrated batch: headers render px and a caveat
explains that no reference diameter was confirmed and that re-running with the
measured coin diameter yields millimetres — with an explicit statement that no
diameter is ever assumed.

## 6. Tests

| Suite | Result |
| --- | --- |
| `tests/test_phase6_7_units.py` (new) | 16 passed |
| Full repository suite | **390 passed** (50.0 s) |

Covered: factor requires `physical_units_available` (a stray factor cannot leak
mm), rejection of zero/negative/unparseable factors, length and squared-area
conversion, CV invariance, statistics conversion, per-grain conversion and
rounding, mm table row-for-row equality with `px / factor`, mm table written only
when calibrated, board using mm (and never leaking the pixel mean), frozen pixel
export untouched, and service/API unit switching.

## 7. How to get real millimetres

1. Measure the reference coin with a caliper.
2. Upload the photograph with **Reference coin diameter (mm)** filled, or run
   `run_batch_analysis.py --reference-diameter-mm <value>`.
3. The batch then reports millimetres everywhere; the pixel values remain in the
   original exports.

The batch `EXAMPLE_25MM_PLACEHOLDER` in the local store was produced with a
**placeholder 25 mm** value purely to exercise and demonstrate this path. It is
labelled as an example and must not be treated as a calibrated measurement of
that photograph.

**Milestone 6.7.8: COMPLETE.**
