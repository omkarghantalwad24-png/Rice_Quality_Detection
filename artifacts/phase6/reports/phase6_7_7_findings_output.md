# Phase 6.7.7 — Findings Output Report (uploaded image, final image, rice type)

**Milestone:** 6.7.7 — Operator-facing findings output
**Status:** COMPLETE
**Request:** show the uploaded photograph and the final output image side by side,
including what the model identifies (rice type) plus the other measured findings.

---

## 1. What was added

| File | Responsibility |
| --- | --- |
| `src/pipeline/findings.py` | Builds the findings package: image references, rice-type estimate, findings board PNG, `findings_summary.json` |
| `src/ui/service.py` | Runs the findings package after every batch, exposes `findings()` and `grain_table()` |
| `templates/batch_detail.html` | Hero with uploaded vs final image, rice-type card, findings board, per-grain table |
| `static/style.css` | Side-by-side image panels, board, caveat banner, compact grain table |
| `run_batch_analysis.py` | Prints absolute paths for both images, the board, and the rice-type estimate |

### 1.1 New artifacts written into every batch

| Artifact | Content |
| --- | --- |
| `images/m6_6_original_image.png` | Uploaded photograph (written by the pipeline) |
| `images/m6_6_annotated_grain_analysis.png` | Final output: detected grains, measured axes, review/outlier flags |
| `images/m6_7_findings_board.png` | Single board: photograph + final output + all findings text |
| `exports/experimental_variety_predictions.csv` | Per-grain experimental variety, confidence, probe agreement, latency |
| `exports/findings_summary.json` | Machine-readable findings package |

## 2. Rice-type output

The estimate is aggregated from per-grain predictions:

* `dominant_variety` — majority label across predicted grains;
* `share` — fraction of predicted grains supporting it;
* `mean_confidence` — mean softmax confidence;
* `probe_agreement_rate` — F2a probe agreement with the F2b head;
* `grains_predicted` — how many grains produced a usable prediction.

Reference batch result:

```
Rice type (experimental): Basmati (95% of 40 grains, mean confidence 0.7173)
```

Six of 46 accepted grains produced no prediction (crop below the 24 px minimum or
inference state reported as insufficient), so the share is computed over the 40
grains that were actually classified — never over an assumed total.

### 2.1 Governance position

The rice type is labelled **EXPERIMENTAL** in the CLI, in the web card, in the
findings board and in the JSON. The caveat is printed directly beneath it:

> Rice type is an experimental classifier estimate, not a validated identification:
> the Phase 5 models were trained on close-up 224×224 crops and have not been
> validated for batch photographs.

The mean confidence of 0.72 on 65 × 18 px grains is itself evidence of the
documented domain shift. No accuracy figure is claimed, and the prediction never
enters the measured statistics — `attach_variety_predictions()` verifies the grain
table is byte-identical before returning.

## 3. Findings board

`images/m6_7_findings_board.png` (≈572 KB, 140 dpi) contains:

1. **Uploaded photograph** panel.
2. **Final output** panel — annotated grains, `OUTLIER_GRAIN_008`, `REVIEW_GRAIN_037`,
   the detected coin reference and the embedded legend.
3. **Findings block**:
   * `GRAINS: 56 detected | 46 accepted | 10 rejected (too small) | 45 measured | 1 need review | 1 outlier`
   * `LENGTH (px): mean 65.30 | median 64.90 | SD 6.90 | CV 10.57% | range 54.45–83.81`
   * `CALIBRATION: UNCERTAIN | VALIDATION: VALIDATION_PENDING | CATEGORIZATION: CATEGORIZATION_PENDING`
   * `RICE TYPE (experimental): Basmati | 95% of 40 grains | mean confidence 0.7173`
   * The variety caveat and the pixel-unit / no-grading / no-status-upgrade disclaimer.

Rendering uses `Figure` + `FigureCanvasAgg` (no `pyplot` global state), so it stays
safe inside the application's single pipeline lock. An unreadable image degrades to
an "image unavailable" placeholder instead of failing the batch.

## 4. Web interface

`GET /batch/<id>` now leads with:

* side-by-side **Uploaded photograph** and **Final output** panels (click to open full size);
* a highlighted **Rice type (experimental)** card showing the label, share of grains,
  mean confidence and an `EXPERIMENTAL` pill;
* grains accepted / mean length / length CV / needs-review cards;
* the findings board, the caveat, the per-grain table (length, width, aspect, area,
  status, flags, variety), statistics, governance statuses and all deliverables.

Batches analysed before this change still render, with an explicit explanation that
they predate the findings package.

## 5. Tests

| Suite | Result |
| --- | --- |
| `tests/test_phase6_7_findings.py` | 8 passed |
| `tests/test_phase6_7_ui.py` | 28 passed |
| Full repository suite | **374 passed** (76.6 s) |

Covered behaviours: empty/unavailable summaries, majority vote, share,
mean confidence, probe agreement, ignoring non-predicted rows, board PNG validity
(> 10 KB, PNG signature), persisted JSON, review/outlier grain lists, byte-identical
grain table after inference, merged per-grain table, and the "predates the findings
package" fallback page.

## 6. Limitations

* The variety estimate is not validated; treat it as an exploratory label.
* The board is a static rendering of one batch; it is not a substitute for the PDF report.
* Percentages are computed over predicted grains only, so a batch with many
  sub-24 px crops shows a smaller denominator (displayed explicitly).

**Milestone 6.7.7: COMPLETE.**
