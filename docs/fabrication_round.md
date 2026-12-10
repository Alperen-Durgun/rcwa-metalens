# Fabrication round (roadmap F4, trust level T3)

T3 means: a T2 recipe was built, its pillar sizes measured, its optics measured, and the
measurements agree with the prediction for the lens as built within the error budget plus the
measurement uncertainty. The code prepares the round and reads its results back; the
fabrication and the measurements are done in a cleanroom and an optics lab, not here.

## 1. Package (before fabrication)

    python examples/30_fabrication_package.py recipes/<recipe>

writes `recipes/<recipe>/fabrication_package/`:

| File | Content |
|---|---|
| `calibration_pads.gds` | one n × n periodic pad (default 15 × 15, pitch L) per pillar size: every size the lens uses plus both library range ends; pads 10 µm apart |
| `pad_table.csv` | pad index, size, centre |
| `sem_template.csv` | `design_nm,measured_nm,x_um,y_um,u_nm`, one row per pad to fill in (add rows for more pillars) |
| `optics_template.json` | focus, FWHM (both cuts), relative and absolute efficiency, Strehl: value and standard uncertainty |
| `measurement_plan.md` | what to build, the process sheet to agree with the cleanroom, what to measure, the predicted values with their budget |

The lens itself is the recipe's `lens.gds`. Write the pads in the same exposure as the lens so the
size bias transfers. Measure the film index (ellipsometry) and height, and record them.

## 2. Ingest (after fabrication)

    python examples/31_ingest_calibration.py recipes/<recipe> --sem sem.csv --optics optics.json

1. `calibration.fit_sem`: measured = slope · design + bias by least squares (`--offset`: bias
   only), with standard errors, the residual spread σ and a per-size table. A spread above the
   recipe's design σ is flagged.
2. `calibration.rebuild_design` recomputes the recipe's design with the pipeline's own call;
   `predict_as_fabricated` applies the fitted size change and a random error of the fitted σ
   (Monte Carlo, interpolated refined library) and returns the metrics of the lens as built.
3. `calibration.compare_optics`: a metric is consistent when
   |measured − predicted| ≤ √(budget_rss² + (2u)²), with the recipe's error budget (RSS total).
   The budget already contains a random-size term; using it with the as-built prediction is
   conservative.
4. The record `validation/F4_<recipe>.json` holds the fit, the prediction and the comparison;
   `consistent: true` on every compared metric is the T3 condition. The recipe pipeline does
   not assign T3 by itself.

`calibration.precompensate(placements, fit)` gives the sizes to write on a second mask so that the
fitted process delivers the design sizes; it refuses sizes outside the calibrated range rather
than extrapolating.

## Limits

* The comparison is only as good as the metric definitions match: measure the focus from the
  lens exit surface, the FWHM in the focal plane with the input polarization stated, and the
  relative efficiency as power in a 3-FWHM disk over the power through the aperture (the
  definitions of `design.analyze_focus` and the V2 records).
* A spot FWHM near the imaging resolution needs deconvolution or the imaging NA stated.
* Index and height of the real film are not fitted; they enter only through the budget's film
  index term. If the measured index differs by more than the budget's Δn, rerun the recipe with
  the measured material data (`materials` registration) before comparing.
