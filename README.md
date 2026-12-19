# rcwa-metalens

**A from-scratch RCWA solver and metalens design pipeline in Python** — from a single
meta-atom to a fabrication-ready GDS mask, with the optical metrics and the FDTD bridges
needed to check the result.

[![CI](https://github.com/Alperen-Durgun/rcwa-metalens/actions/workflows/ci.yml/badge.svg)](https://github.com/Alperen-Durgun/rcwa-metalens/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

```
meta-atom library ──► lens phase ──► atom selection ──► focal analysis ──► GDS + DRC
   (RCWA, 2D)        (hyperbolic)    (complex match)    (Strehl, MTF …)    (hierarchical)
                                                              │
                                              design JSON ──► Meep / Tidy3D (FDTD check)
```

## What is inside

| Area | What you get |
|---|---|
| **Solvers** | Full-vector 1D and 2D RCWA (S-matrix, Redheffer star product) with Li's Fourier factorization; automatic mirror-symmetry reduction of the 2D problem (same result, 7–10× faster); energy-gated order selection; convergence certificate |
| **Materials** | Dispersive, absorbing materials (`n + ik`); 15 sourced datasets shipped (refractiveindex.info, CC0, with references); full YAML reader (formulas 1–5, merged n/k); no extrapolation |
| **Design core** | `rcwa.design`: library (adaptively refined, resonances located) → hyperbolic phase → robust atom selection under a size error → angular-spectrum focal analysis; lens tolerance analysis |
| **Recipes** | `rcwa.recipe` / `recipe_search`: height × period scan under fabrication limits (min feature, gap, aspect ratio) with a lens figure of merit and a production-minded recommendation |
| **Metrics** | FWHM, absolute/relative focusing efficiency, Strehl (same-plane reference), MTF, encircled energy, sidelobe level, depth of focus, group delay |
| **Fabrication** | Pure-Python GDS-II writer (works with non-ASCII Windows paths), hierarchical output (~36 bytes per pillar), tiled cm-scale lenses, design-rule check |
| **Verification** | Bridges to Meep (local FDTD) and Tidy3D (cloud FDTD); unit-cell FDTD validation scripts (`examples/17`, `18`); grcwa cross-checks; benchmark suite with a value baseline in CI |
| **Automation** | 25 experiment generators behind one command line; optional Markdown-note workflow (Obsidian friendly) |

## Install

```bash
git clone https://github.com/Alperen-Durgun/rcwa-metalens
cd rcwa-metalens
python -m venv .venv
# Windows:    .venv\Scripts\activate
# Linux/Mac:  source .venv/bin/activate
pip install -e .            # or:  pip install -r requirements.txt  (run from the clone, no install)
```

Required: `numpy scipy matplotlib grcwa autograd gdstk pyyaml`.
Optional: `tidy3d` (cloud FDTD, `pip install -e ".[fdtd]"`), `meep` (local FDTD, via conda),
`jax` / `cupy` (GPU). `python check_env.py` reports what is installed and what each package enables.

On Windows, `setup_env.bat` creates the environment, `run_tests.bat` runs the tests.

## Quick start

### Command line

```bash
rcwa-metalens list                                   # the 25 experiment types
rcwa-metalens help metalens_design_full              # its parameters and defaults
rcwa-metalens metalens_design_full D_lens=16 f=20     # validated recipe: ALD TiO2, 600/375 nm, on glass
rcwa-metalens recipe_search material=TiO2_Siefke lam0=0.633   # find H and L for a real film
```

From a clone without installing, use `python metadesign.py …` with the same arguments.
Results (figure, GDS, design JSON) go to `./workspace/outputs`; choose another place with
`--out DIR` or the `RCWA_PROJECT_DIR` environment variable. Lengths are in micrometres,
angles in degrees. A mistyped parameter is rejected with a suggestion instead of being ignored.

### Recipe — specification to mask in one command

```bash
rcwa-metalens recipe docs/recipe_spec_example.yaml --out recipes/lens633
```

writes `report.md` (platform, unit cell, certified library, design, performance, process
window, error budget, validation records, DRC; trust level T0-T2 first), `recipe.json`, `lens.gds` and a
`manifest.json` with the hashes of inputs and outputs. Same specification and code give
byte-identical files. See [docs/recipe_pipeline.md](docs/recipe_pipeline.md).

### Python — design a lens

```python
from rcwa import design, gds

d = design.design_lens(lam0=0.633, L=0.35, H=0.60, D_lens=16, f=20,
                       shape="circle", material="TiO2_t")
a = design.analyze_focus(d)
print(f"focus {a['z_focus']:.2f} um, FWHM {a['fwhm']*1000:.0f} nm, "
      f"Strehl {a['strehl']:.2f}, efficiency {a['eff_absolute']:.0%}")

gds.layout_to_gds(d["placements"], "lens.gds")       # fabrication mask

# resonance-aware, tolerance-robust selection (see docs/conventions.md)
lib = design.refine_library(d["lib"])                 # finds narrow resonances, lib["resonances"]
dr = design.design_lens(lam0=0.633, L=0.35, H=0.60, D_lens=16, f=20, material="TiO2_t",
                        lib=lib, mode="robust", sigma_nm=3)
tol = design.lens_tolerance(dr, lib, bias_nm=(-4, 0, 4), sigma_nm=2)
```

### Python — the solver itself

```python
import numpy as np
from rcwa import solve_rcwa_1d

x = (np.arange(512) + 0.5) / 512
eps = np.where(x < 0.5, 4.0, 1.0)                    # binary grating: n = 2 / air
res = solve_rcwa_1d(lam0=0.55, theta_deg=15, er_ref=1.0, er_trn=2.25,
                    period=1.2, layers=[(eps, 0.30)], P=41, pol=(0, 1))   # TE
print(res["Rtot"], res["Ttot"], res["Rtot"] + res["Ttot"])               # energy is conserved
```

## Conventions you must know

* **Phase / time convention.** The solvers return complex amplitudes in the engineering
  convention `exp(+jωt)`; lens formulas, the angular-spectrum propagator and FDTD tools use
  `exp(−iωt)`. They differ by complex conjugation. Use `rcwa.to_physical` /
  `rcwa.physical_phase`, or simply work through `rcwa.design`, which converts once. Using a
  raw solver phase in a lens layout produces a *diverging* lens.
* **Materials.** `eps = (n + ik)²`, `Im(eps) > 0` is absorption.
* **Units.** Micrometres and degrees everywhere.

Details, definitions of every metric and accuracy guidance: [docs/conventions.md](docs/conventions.md).

## Validation

```bash
pytest -m "not slow"                # quick check, about 2 minutes
pytest                              # full suite, about 9 minutes on a 4-thread PC
python examples/40_reference_catalog.py   # published and analytic reference cases
python verify_all.py                # human-readable pass/fail table of everything
```

What the tests establish:

* analytic checks — Fresnel slab (to 1e-6), absorbing film, energy conservation in 1D/2D,
  behaviour exactly at a Rayleigh anomaly;
* cross-checks against the independent solver **grcwa** — dielectric, lossy and metallic
  cells, oblique incidence, hexagonal lattice;
* the phase convention — a 1D metalens solved as one full super-cell focuses at the design
  focal length with the converted library and does not focus with the raw solver phase;
* GDS — files are read back with gdstk; hierarchical and flat output describe identical geometry;
* every experiment generator, the command line and the note workflow run end to end.

**FDTD — unit cell (V1, passed).** The meta-atom library was compared with Tidy3D FDTD
(`examples/17_unitcell_validation.py`, record `validation/V1_unitcell_2026-11-13.json`):
TiO₂ circle, λ = 633 nm, Λ = 350 nm, H = 600 nm, normal incidence, RCWA M = 9, FDTD 20 steps
per wavelength, zeroth-order t from the cell-averaged field over an air reference. Both sides in
the physics convention; one constant reference-plane phase is fitted and removed.

| Pillar diameter | \|t\| RCWA | \|t\| FDTD | Δ\|t\| | Δphase (rad) |
|---|---|---|---|---|
| 100 nm | 0.9998 | 1.0000 | −0.0002 | +0.028 |
| 150 nm | 0.9865 | 0.9848 | +0.0017 | +0.009 |
| 190 nm | 0.9934 | 0.9962 | −0.0028 | −0.013 |
| 250 nm | 0.9339 | 0.9331 | +0.0008 | +0.012 |
| 290 nm | 0.9949 | 0.9983 | −0.0034 | −0.034 |
| 215 nm (6 nm from the 221 nm resonance; not judged) | 0.9140 | 0.9021 | +0.0119 | +0.003 |

Acceptance was |Δ|t|| < 0.02 and |Δphase| < 0.1 rad; the largest deviations are 0.0034 and
0.034 rad.

**FDTD — the three reference recipes on a substrate (passed).** The recipes recommended by
`recipe_search` (`docs/recipes/`: 633 nm ALD TiO₂, 532 nm Si₃N₄, 940 nm absorbing a-Si, all on
fused silica) agree with Tidy3D within 0.0035 in |t| and 0.030 rad at five sizes each
(`examples/18`, records in `validation/`). 4 nm from a resonance the difference grows to
0.089 rad, which is why the robust selection avoids those sizes. Refining the FDTD grid (20 → 30 steps per wavelength) moved the 250 nm result by
0.0007 in |t| and 0.011 rad, the same order as the RCWA–FDTD differences. Scope: one material,
one wavelength, normal incidence, no substrate.

**Reference catalogue.** 19 published and analytic cases (thin films, gratings with metals and
high-index dielectrics, Li's checkerboard, a hole array, reciprocity, Rayleigh-Sommerfeld and Airy
focusing, the Malitson dispersion), 43 checks, all passing; sources in `docs/reference_sources.md`,
results in `docs/reference_catalog.md`. It found two solver errors (the decaying branch in an
absorbing half-space and the 1D TE/TM eigensolve), both fixed.

**FDTD - focusing of small 3D lenses (V2).** Seven lenses on fused silica with an opaque aperture
(`examples/20_lens_fdtd_aperture.py`, 25 grid steps per wavelength, records in `validation/`).
Acceptance: focus within 3 %, FWHM within 5 %. The locally periodic prediction (LPA) passes on
four; the neighbour correction (`rcwa/oda.py`, the high-fidelity prediction of every recipe) on all
eight. The last three rows were run after the method was fixed (the a-Si D 10 prediction was
committed before its FDTD run).

| Lens (NA) | FDTD focus (um) | LPA | neighbour correction | relative efficiency FDTD / LPA / corrected |
|---|---|---|---|---|
| 633 nm TiO2 D 6 / f 6 (0.45) | 5.060 | +2.1 % | +1.8 % | 0.861 / 0.918 / 0.854 |
| 532 nm Si3N4 D 6 / f 6 (0.45) | 5.116 | +4.0 % | -0.2 % | 0.865 / 0.920 / 0.871 |
| 940 nm a-Si D 6 / f 6 (0.45) | 4.528 | -3.1 % | -2.0 % | 0.789 / 0.946 / 0.824 |
| 532 nm Si3N4 D 6 / f 12 (0.24) | 8.240 | +4.0 % | +0.8 % | 0.925 / 0.932 / 0.956 |
| 940 nm a-Si D 6 / f 12 (0.24) | 6.003 | +2.1 % (FWHM -6.4 %) | +0.7 % | 0.860 / 0.945 / 0.940 |
| 633 nm TiO2 D 10 / f 10 (0.45) | 9.220 | +1.8 % | +1.0 % | 0.850 / 0.920 / 0.849 |
| 633 nm TiO2 D 10 / f 20 (0.25) | 15.923 | +2.5 % | +1.6 % | 0.889 / 0.936 / 0.904 |
| 940 nm a-Si D 10 / f 10 (0.45) | 8.666 | +1.3 % | +2.0 % | 0.882 / 0.924 / 0.904 |

The LPA overestimates the relative efficiency by up to 0.16 because real lenses scatter more light
to wide angles; recipe error budgets carry this as the model term. Details and limits of the
correction: `docs/oda.md`.

## Limits — read before sending a mask to a foundry

* Lens designs use the **locally periodic approximation**: each pillar is simulated in an
  infinite array of identical neighbours. It degrades at high NA and for strongly coupled
  pillars; confirm a design with FDTD on a representative section. The high-fidelity
  prediction (neighbour correction, computed for every recipe) is closer to FDTD on eight small
  lenses (not on the focus of every one) but is not converged: it does not enter the trust level,
  takes hours for 600-700 pillars on a 4-thread PC and is not computed above 1500.
* The built-in material tables are **approximate** (a few points across 0.45–0.70 µm). Thin-film
  indices depend on the deposition process — load measured data with
  `materials.register_yaml(...)`. Reports print where the material data came from.
* The full-wave 1D super-cell generator needs roughly `M ≳ 1.5·n·D/λ` orders; the report says
  whether a run was resolved.
* Substrates (`n_sub`) are supported by the RCWA library and passed to the FDTD bridges, but
  the FDTD bridges with a substrate have not been run against a real FDTD install yet.
* GPU back-ends are detected and selected, but have not been exercised on GPU hardware.
* The default uniform size sweep can **step over narrow resonances** (one sits at ≈ 221 nm in
  the default 633 nm TiO₂ library). Use `refine_library` and `mode="robust"` for anything you
  intend to fabricate; `lens_tolerance` reports the size-error sensitivity.

## Experiment types

`grating`, `metalens_library`, `angle_sweep`, `grating2d`, `metalens_pillar_2d`,
`lens_fullwave_1d`, `metalens_layout_2d`, `wavelength_sweep`, `birefringent_library`,
`jones_matrix`, `pb_phase_library`, `param_map_2d`, `inverse_design_deflector`,
`achromatic_analysis`, `achromatic_design`, `vortex_beam`, `hologram`,
`polarization_multiplexed`, `metalens_design_full`, `tolerance_analysis`, `lens_tolerance`,
`recipe_search`,
`fov_analysis`,
`index_robustness`, `metalens_large_tiled`.

`rcwa-metalens list` prints a one-line description of each.

## Repository layout

```
rcwa/                     the package
  solver.py  solver2d.py  solver1d_scalar.py  stable.py      RCWA solvers
  convmat.py  layer.py  redheffer.py                          solver building blocks
  convention.py                                               phase/time convention helpers
  materials.py  materials_data/                               dispersive materials
  shapes.py                                                   meta-atom geometries (raster + polygons)
  design.py                                                   metalens design core
  metrics.py                                                  optical figures of merit
  gds.py  gdswriter.py  largelens.py  exporting.py            GDS, tiled large lenses, DRC, BSDF
  fullwave.py  pipeline.py                                    Meep / Tidy3D / Zemax bridges
  adjoint.py  hiacc2d.py  backends.py                         adjoint design, grcwa bridge, GPU detection
  experiments.py  cli.py                                      25 generators + command line
  calibration.py                                              fabrication round: SEM fit, as-built prediction, F4 record
  oda.py                                                      neighbour-coupling correction (experimental)
  reference.py                                                reference catalogue (published and analytic cases)
examples/                 19 Python scripts + 1 shell script (validation, libraries, Meep and Tidy3D runs)
tests/                    test_rcwa.py (unit) · test_experiments.py (end to end)
docs/conventions.md       conventions, metric definitions, accuracy guidance
docs/fabrication_round.md preparing and ingesting a fabrication round (T3)
docs/oda.md               neighbour-coupling correction and its FDTD comparison
docs/reference_sources.md published / analytic reference cases, sources and coverage
docs/reference_catalog.md the latest catalogue run with every number
metadesign.py  run_experiment.py  verify_all.py  check_env.py launchers for use from a clone
```

### Note workflow (optional)

Experiments can also be described as Markdown notes with front matter and run in batch —
handy inside an Obsidian vault:

```markdown
---
experiment_type: metalens_design_full
status: pending
D_lens: 16
f: 20
---
```

Put such notes in `workspace/experiments/`. `rcwa-metalens run --all` runs every pending
note, writes a report note (results table + figure) to `workspace/reports/` and marks the
note done. The original Turkish keys (`deney_tipi`, `durum: bekliyor`) are accepted too,
and inside an Obsidian vault the vault's own folders are used.

## Tidy3D key

Never put the API key in a file of this repository. Configure it once with `tidy3d configure`;
it is stored in `~/.tidy3d/config`.

## Citing, contributing, license

See [CITATION.cff](CITATION.cff), [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
[MIT](LICENSE) © 2026 Alperen Durgun
