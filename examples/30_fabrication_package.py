"""Example 30 - fabrication package of a recipe (roadmap F4, preparation of a T3 round).

Writes, next to the recipe (default <recipe>/fabrication_package/):
  calibration_pads.gds   one n x n periodic pad per pillar size: every size the lens uses plus
                         the library range end points (SEM size calibration, and transmission /
                         phase of the periodic cell if the pads are large enough)
  pad_table.csv          pad index, size and centre (to locate the pads in the SEM)
  sem_template.csv       the file to fill in after SEM: design_nm, measured_nm, x_um, y_um, u_nm
  optics_template.json   the measured optics to fill in (value and standard uncertainty)
  measurement_plan.md    what to build, what to measure, the predicted values with their budget
The lens layout itself is the recipe's lens.gds. Nothing here is fabricated or measured.

Usage: python examples/30_fabrication_package.py <recipe folder> [--n-rep 15] [--gap 10]
"""
import sys, os, json, argparse, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from rcwa import calibration as cal, gds
from rcwa.cli import utf8_stdio
utf8_stdio()

ap = argparse.ArgumentParser()
ap.add_argument("recipe"); ap.add_argument("--n-rep", type=int, default=15); ap.add_argument("--gap", type=float, default=10.0)
ap.add_argument("--out", default=None)
a = ap.parse_args()
with open(os.path.join(a.recipe, "recipe.json"), encoding="utf-8") as fh:
    r = json.load(fh)
if r.get("status") != "ok":
    sys.exit(f"recipe status is {r.get('status')}: nothing to fabricate")
out = a.out or os.path.join(a.recipe, "fabrication_package"); os.makedirs(out, exist_ok=True)
cell, des, perf, plat = r["unit_cell"], r["design"], r["performance"], r["platform"]
lo, hi = r["library"]["size_range_um"]
sizes = sorted(set(np.round(list(des["sizes_used_um"]) + [lo, hi], 6)))
pl, table = cal.calibration_layout(sizes, cell["L"], shape=cell["shape"], n_rep=a.n_rep, gap_um=a.gap)
n = gds.layout_to_gds(pl, os.path.join(out, "calibration_pads.gds"), cell_name="CAL_PADS",
                      timestamp=__import__("datetime").datetime(2000, 1, 1))
with open(os.path.join(out, "pad_table.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
with open(os.path.join(out, "sem_template.csv"), "w", newline="", encoding="utf-8") as fh:
    fh.write("design_nm,measured_nm,x_um,y_um,u_nm\n")
    for t in table:
        fh.write(f"{t['size_um'] * 1e3:.1f},,{t['x_um']:.3f},{t['y_um']:.3f},\n")
eb = perf.get("error_budget") or {}
tot = eb.get("total") or {}; nomb = eb.get("nominal") or {}
keys = ("z_focus", "fwhm", "fwhm_par", "eff_relative", "eff_absolute", "strehl")
opt = {"_note": "value and standard uncertainty u; lengths in um from the lens exit surface; efficiencies as fractions. "
                "Delete the metrics you did not measure.",
       **{k: {"value": None, "u": None} for k in keys}}
with open(os.path.join(out, "optics_template.json"), "w", encoding="utf-8") as fh:
    json.dump(opt, fh, indent=1)


def fmt(k):
    v = nomb.get(k, perf.get(k)); b = (tot.get(k) or {}).get("rss") if isinstance(tot.get(k), dict) else None
    return "-" if v is None else (f"{v:.3f}" + (f" +- {b:.3f}" if b is not None else ""))


plan = f"""# Fabrication and measurement plan - {r['name']}

Recipe trust level: **{r['trust']['level']}**. This package prepares a T3 round; T3 needs the
measured data back (`examples/31_ingest_calibration.py`).

## What to build (one chip)

| Item | File | Content |
|---|---|---|
| Lens | `../lens.gds` | D = {des['D_um']:.3f} um, f = {des['f_um']} um, NA = {des['NA']:.3f}, {des['n_pillars']} pillars, layer 1/0 |
| Calibration pads | `calibration_pads.gds` | {len(sizes)} pads of {a.n_rep} x {a.n_rep} pillars, pitch {cell['L']} um, {a.gap} um apart ({n} pillars) |

Platform: {plat.get('material')} pillars, H = {cell['H']} um, on {r['spec'].get('substrate')}; design
wavelength {r['spec']['wavelength_um']} um. Place the pads on the same chip and write them in the
same exposure as the lens, so size bias and spread transfer. An opaque aperture (e.g. Cr) of
radius D/2 + L/2 around the lens matches the model and the V2 FDTD records.

## Process sheet (to agree with the cleanroom)

1. Substrate clean ({r['spec'].get('substrate')}), film or resist per the platform:
   pillar material {plat.get('material')} - for ALD TiO2 a resist template (EBL, positive resist,
   thickness H) filled by ALD and etched back; for a-Si or Si3N4 a deposited film of thickness H,
   EBL with a hard mask, anisotropic dry etch.
2. Dose test: write the calibration pads at 3-5 doses first; choose the dose whose pads match
   the design sizes best, or keep the nominal dose and pre-compensate (step 5).
3. Measure the film index at the design wavelength (ellipsometry) and the height H (profilometer
   or AFM) - both enter the budget (film index term) and are worth recording with the record.
4. SEM: measure at least 5 central pillars per pad (the edge rows see different proximity
   effect). Fill in `sem_template.csv` (one row per measured pillar; repeat rows as needed).
5. Optional second mask: `rcwa.calibration.precompensate` gives the sizes to write so that the
   fitted process delivers the design sizes (inside the calibrated range only).

## What to measure on the lens

| Metric | Predicted (model +- budget rss) | How |
|---|---|---|
| focus from the exit surface (um) | {fmt('z_focus')} | z-scan of a 100x / 0.9 NA objective, the plane of peak intensity |
| FWHM in the focal plane, x cut (um) | {fmt('fwhm')} | same image, cut through the peak, y-polarized input |
| FWHM, y cut (um) | {fmt('fwhm_par')} | same image, the other cut |
| relative efficiency | {fmt('eff_relative')} | power in a disk of radius 3 FWHM / power through the aperture |
| absolute efficiency | {fmt('eff_absolute')} | focal-spot power / incident power on the aperture (power meter + pinhole) |
| Strehl ratio | {fmt('strehl')} | measured PSF peak / ideal (airy) peak of the same NA |

Report each with a standard uncertainty in `optics_template.json`. Note: the FWHM of a high-NA
spot is near the imaging resolution; deconvolve or state the imaging NA.

## Then

    python examples/31_ingest_calibration.py <recipe folder> --sem sem.csv --optics optics.json

fits the size process, predicts the as-built lens and compares with the measured optics; it writes
validation/F4_<recipe>.json. The round reaches T3 if every compared metric is consistent.
"""
with open(os.path.join(out, "measurement_plan.md"), "w", encoding="utf-8") as fh:
    fh.write(plan)
print(f"fabrication package written to {out} ({len(sizes)} pads, {n} pillars)")
