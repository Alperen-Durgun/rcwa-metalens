# Changelog

## Unreleased

* Desktop application, first version (roadmap phase 5, React + Tauri): the interface rewritten
  as a React app (`app/`, build committed in `rcwa/webui/app`, served at `/`; the earlier page at
  `/classic`), a Tauri window that starts and stops its own local service, CORS limited to the
  Tauri origins, and a workflow that checks the committed build and makes a per-user Windows
  installer (docs/service.md).

### Found — a wider rim fixes the efficiency, not the focus (a-Si D 6 / f 6)

* `rim_margin = 0.75` um: relative efficiency 0.796 against FDTD 0.789 (validated rim: 0.824), rim
  power 7.6 against 9.3 %, but focus -2.6 % (was -2.0 %) at three to four times the rim cost. Not
  the default (docs/oda.md).

### Added — PML profile option for the rim supercells

* `oda_field(pml_profile="tan")` / `pml2d.stretch_profile(..., "tan")`: a real stretch to infinity
  times a complex factor (after Hugonin & Lalanne 2005), half as sensitive to the strength as the
  quadratic stretch (docs/oda.md). The default stays "quadratic"; its job form is unchanged, so
  cached solves stay valid. The eight validated lenses are being recomputed with it.

### Changed — stricter V2 requirement of trust level T2

* A passed small-lens FDTD record now counts only at an NA at least the recipe's and only when no
  record at or above that NA failed (`recipe_run.lens_fullwave_ok`). Consequence: a-Si recipes up
  to NA 0.44 stay below T2 (failed D 6 records), TiO2 recipes are unchanged.

### Found — convergence and a learned model of the neighbour correction (docs/oda.md)

* The per-cell correction does not converge by k = 3 in either frame (periodic: oscillates;
  PML frame as in Lin & Johnson 2019: steps 0.05-0.19); the orders per cell are not the cause.
  The high-fidelity prediction stays an empirical model, measured against FDTD.
* `examples/42_oda_cache_inputs.py` stores the inputs beside 929 older cached solves. From them a
  first learned coupling model predicts about half of the correction (5-fold, a few hundred
  solves per wavelength); thousands are needed before it can be used.
* Profile of one supercell and a ranked list of next steps.

### Added — the solve cache keeps the inputs of every neighbourhood

* Beside each cached result (`<hash>.pkl`) the neighbourhood's job is stored (`<hash>.job.pkl`):
  training data for a learned coupling model, the route to lenses too large for the supercells
  (docs/oda.md).

### Added — every experiment type as a job (service and browser interface)

* Job kind `experiment` (`{"type": ..., "params": {...}}`, parameters checked against the
  command line's list), `GET /experiment-types`, and an "Other experiment" form in the browser
  interface; figures and `report.md` in the job folder. Checked in Chromium with `grating`.
* `GET /runs` and a "Running now on this computer" panel (any computation registered in
  `rcwa/runs.py`, with time left); recipe reports rendered with their tables in the browser.

### Changed — the high-fidelity prediction is part of every recipe

* `high_fidelity.enabled` defaults to true; a request note needs no key (false / hayır only for a
  quick check). Parallel supercell solves by default (`jobs`, 0 = min(3, cores - 1, free GB / 2.5)), solved
  neighbourhoods cached in `~/.rcwa_metalens/odacache` unless `$RCWA_ODA_CACHE` is set,
  `max_pillars` 1500 (was 800). Still not used for the trust level (not converged in k).
* Faster supercell solves: `redheffer.transmit_cascade` carries only the S22 blocks and the
  transmitted vector through the S-matrix chain (the neighbour correction never needs the
  reflection). Same results within 1e-9; 24-27 % less time per periodic or PML supercell.
* The monitor's time left: each step records its compute time, so the estimate uses the mean
  time per kind of step divided by the parallel workers (cache hits excluded); without those
  times, parallel runs fall back to the throughput since the start.
* Recipe jobs show the progress of the high-fidelity step (`job["detail"]`, also in the browser
  interface) and use the same solve cache as the command line.

### Added — V2 record of the a-Si 940 nm D 10 / f 10 lens, a pre-registered check of the high-fidelity mode

* The mode's prediction was committed (851705e) before the FDTD run (4.27 FlexCredit). Against
  FDTD: focus +2.0 % (LPA +1.3 %), FWHM -1.2 / -0.6 % (LPA +3.6 / +0.6 %), relative efficiency
  +0.022 (LPA +0.042). Both pass V2; the first lens where the mode's focus is not the closer one.
  `validation/neighbour_correction.json` now has eight lenses (three independent).

### Fixed

* Example 20 overwrote the raw FDTD data of another lens with the same D, f and tag (the a-Si run
  replaced the TiO2 D 10 / f 10 file; it was downloaded again from Tidy3D at no cost and
  reproduces its record exactly). It now refuses to run when the file exists.

### Added — live progress view (`rcwa-metalens monitor`)

* `rcwa/runs.py`: registry of running computations (one file per run, one marker per finished
  step) and a monitor with percent, steps per kind, time per step and estimated time left; "No
  active run" when nothing runs. Registered by the neighbour correction, recipe jobs and the FDTD
  example 20. `tools/monitor.bat` for a desktop shortcut. `tests/test_runs.py`.

## 0.3.0 (2026-12-18)

Reference catalogue, neighbour correction (high-fidelity mode: experimental, not converged in k), seven V2 FDTD
lenses, job layer, local service and a first browser interface. Entries newest first:

### Found — the neighbour correction is not converged in k; the rim deficit sits outside the aperture

* `examples/41_oda_k_convergence.py`: on six cells of the TiO2 D 6 / f 6 lens the step from k = 2
  to k = 3 in the corrected cell transmission is as large as the step from k = 1 to k = 2. The
  agreement of the high-fidelity mode with FDTD is empirical; it stays out of the trust level. A
  full k = 3 lens is days on a 4-thread PC.
* Rim power: inside the aperture the model agrees with FDTD within a factor 1.4; above the film
  outside the aperture it has about half of FDTD's power because its grid ends one cell beyond the
  aperture, and that light moves the FDTD focus by up to 3.7 % (a-Si). `docs/oda.md`.

### Added — browser interface on the local service (roadmap phase 4, first version)

* `rcwa/webui/index.html`, served at `/` by `rcwa-metalens serve`: recipe form generated from the
  specification schema, job list with progress, cancel and resume, live log, output files and
  report, validation summary. No external resources. `docs/service.md`.

### Added — job layer and local HTTP service (roadmap phase 3, first part)

* `rcwa/jobs.py`: computations as jobs in their own process, one folder each (`job.json`, `log.txt`,
  `out/`); progress from the pipeline's step lines, cancel, resume, crash detection, safe file
  access. Kind `recipe` runs `run_recipe`.
* `rcwa/service.py` and `rcwa-metalens serve`: local FastAPI service (127.0.0.1 only, no
  authentication) with jobs, logs, files, the JSON Schema of the recipe specification
  (generated from `SPEC_FIELDS`), materials and the V2 model spread. Optional dependency
  `pip install -e ".[service]"`. `docs/service.md`.
* `tests/test_jobs.py` (lifecycle, cancel, failure, crash, service endpoints); CI installs the
  service extra and runs it. Test marker `slow` for a quick check with `pytest -m "not slow"`.

### Added — measured spread of the high-fidelity mode in the recipe report

* `validation/neighbour_correction.json`: the mode's prediction for all seven V2 lenses (two
  independent). `budget.hf_model_term(vdir, NA)`: largest deviation from FDTD for the lenses with
  an NA at least the recipe's, and the LPA's on the same lenses. The high-fidelity section of the
  report quotes it instead of a fixed sentence. Draft rule for letting the mode into the budget in
  `docs/oda.md`.
* README: validation section brought up to date (reference catalogue, seven V2 lenses).

### Added — optional high-fidelity prediction in the recipe pipeline (`high_fidelity` in the specification)

* `recipe_run.high_fidelity`: neighbour correction with the aperture film, sub-cell near field and
  rim cells in the PML frame; focus, FWHM and relative efficiency next to the LPA values in R5 and
  in `recipe.json` (`performance_high_fidelity`). Experimental: no effect on the trust level or the
  budget; lenses above `max_pillars` (default 800) are skipped. Request notes: `high_fidelity: true`.
* Independent check on the D 10 / f 10 um TiO2 lens (25-step FDTD record, never used while the
  method was developed): focus 9.314 vs 9.220 um (+1.0 %; LPA +1.8 %), FWHM 671/721 vs 667/721 nm,
  relative efficiency 0.849 vs 0.850 (LPA 0.920). All six lenses now meet the V2 acceptance with
  this model (LPA: two of six).
* Specification values of type bool are accepted (`true` / `false`).
* First recipe run with the mode (TiO2 D 10 / f 20 um, NA 0.25), then a 25-step FDTD record of the
  same lens (10.46 FlexCredit): focus 16.176 (high fidelity) / 16.327 (LPA) vs 15.923 um FDTD
  (+1.6 % / +2.5 %), relative efficiency 0.904 / 0.936 vs 0.889, rim power 3.3 vs 5.2 %
  (docs/oda.md). Seven lenses now meet the V2 acceptance with the hybrid.

### Changed — neighbour correction: rim cells non-periodic, lens cells periodic (`pml_scope="rim"`)

* Default PML scope is now the rim cells only; the lens cells keep the periodic supercell
  (converged there; a PML frame cut their neighbourhood and moved their focus).
* Five small lenses (k = 2): all meet the V2 acceptance (focus -2.0 to +1.8 %, FWHM -1.3 to
  +2.5 %); the LPA meets it on one. Rim focus shift within 0.11 um of FDTD on every lens (mean
  error 0.05 um, half the periodic frame's). Efficiency still off on the f 12 lenses; k = 3 and
  the D 10 lens not run; still experimental (docs/oda.md).

### Added — non-periodic supercells with PML (`rcwa/pml2d.py`), in the neighbour correction (experimental)

* `pml2d.solve_pml`: normal-incidence 2D RCWA with a complex coordinate stretch at the supercell
  boundary (aperiodic Fourier modal method); field above the structure as Fourier coefficients,
  point samples and cell averages. Equals the periodic solver without stretch (1e-16) and leaves
  a uniform slab unchanged (1e-10); removes the coupling to periodic images of an isolated pillar.
* `oda_field(pml_cells=..., pml_strength=..., pml_edge_only=True)`: edge and rim neighbourhoods
  solved in a PML frame against a PML reference patch; `$RCWA_ODA_CACHE` stores each solved
  neighbourhood (interrupted runs resume). Not yet converged on a lens (docs/oda.md).

### Added — sub-cell near field from the neighbour correction (`oda_field(subsample=u, rim_margin=...)`)

* Every supercell also returns its central-cell field at u x u points (all orders, at height z),
  mirrored back from the deduplicated neighbourhood and normalised like E0; with the rim cells it
  forms a near-field mosaic propagated like the FDTD near field of the V2 records.
* Five small lenses at k = 2: focus within -0.1 to +2.9 % of FDTD (LPA -3.1 to +4.0 %), FWHM within
  5 %, efficiency gap smaller on four of five (Si3N4 D 6 / f 6: 0.865 vs FDTD 0.865, LPA 0.920).
* The rim term is not converged in the neighbourhood size (sign change from k = 1 to 2 on the
  a-Si lens): the periodic supercell repeats the edge scattering coherently. Experimental; not
  used by the pipeline (docs/oda.md).

### Changed — D 10 / f 10 um TiO2 small-lens record at 25 FDTD steps

* The 15-step record (focus 9.094 um, -3.1 %: failed) is superseded by a 25-step run (6.2 FC):
  FDTD focus 9.220 um against the LPA 9.382 um (-1.7 %), FWHM 667 vs 686 nm (-2.8 %), relative
  efficiency 0.850 vs 0.920: passed. 633 nm TiO2 now passes V2 at D 6 and D 10 um (NA 0.45), and
  the model term of its budget comes from 25-step records only. The neighbour correction gives
  9.160 um against the FDTD cell field 9.149 um (+0.1 %; LPA +2.5 %).

### Added — out-of-sample check of the neighbour correction; rim cells (`include_rim`)

* Three lenses not used while developing the correction (633 nm TiO2 D 10 / f 10; new FDTD records
  532 nm Si3N4 and 940 nm a-Si D 6 / f 12, NA 0.24): with the aperture film the corrected cell
  field gives the focus of the FDTD cell field within 0.8 % on all six lenses (LPA 2.7-6.8 %).
* The remaining difference to the full FDTD focus comes from light through the open rim between
  the cell grid and the aperture (+0.12 to +0.37 um in FDTD). `include_rim=True` solves the empty
  rim cells with neighbours and film; right sign, but it overshoots on a low-Fresnel-number lens
  (+0.65 vs +0.37 um), so the correction stays experimental (docs/oda.md).

### Added — small-lens FDTD records at NA 0.24 (D 6 / f 12 um) for 532 nm Si3N4 and 940 nm a-Si

* Si3N4: focus 8.569 vs 8.240 um (-3.8 %), FWHM -0.7 %, relative efficiency 0.932 vs 0.925.
  a-Si: focus -2.0 %, FWHM 1139 vs 1217 nm (+6.9 %), efficiency 0.945 vs 0.860. Both fail the
  V2 acceptance: the LPA error of these platforms is not an NA effect but the lens edge (both
  lenses have a Fresnel number near 1). The platforms stay at T1.

### Added — energy check in every solve; catalogue cases C2-C4

* `layer.check_energy`: every 1D and 2D result carries `energy_error` (R + T - 1 for lossless
  structures, None otherwise) and warns above 1e-6. No test or catalogue case triggers it.
* C2: 2D energy conservation at 625-961 orders (oblique, and the mirror-symmetric path),
  ~1e-13. C3: Lorentz reciprocity of the zeroth order for an absorbing rotated ellipse, all four
  polarization pairs, ~1e-13. C4: circular holes in a 50 nm absorbing film on glass (Schuster et
  al. 2007; FEM by Demesy et al.): R0 0.24378 at M = 20 against 0.24415-0.24420.

### Added — reference catalogue of published and analytic results (`rcwa/reference.py`)

* 16 cases, each with its source (DOI and table, or the closed-form theory), parameters,
  reference value, tolerance and the reason for it: Fresnel, quarter-wave layer and stack,
  Fabry-Perot slab, conical Fresnel through the 2D solver; the Granet metallic lamellar grating
  (TE and TM, lossy and lossless metal, 1D and 2D solver), a high-contrast and a TM dielectric
  grating (Edee 2011, Semenikhin & Zanuccoli 2015); Li's 1997 checkerboard crossed grating at
  the same 441 harmonics; on-axis Rayleigh-Sommerfeld field of a circular aperture; Airy spot;
  Malitson fused silica.
* tests/test_reference_catalog.py runs every case; examples/40_reference_catalog.py writes
  docs/reference_catalog.md (all numbers) with the Tidy3D cross-solver records alongside;
  docs/reference_sources.md lists the sources, why they are trusted and what each analysis is
  checked by.

### Fixed — 1D eigensolve at planar incidence

* With ky = 0 the TE and TM blocks of Omega^2 do not couple; they were diagonalized together
  with one general eig, which mixed nearly degenerate eigenvectors of the two polarizations. In
  the high-contrast reference case G4 (641 orders) this broke energy conservation (R + T up to
  1.005) and made R_0 depend on the BLAS build (CI on Python 3.10/3.11: 0.3954 and 0.3932 vs the
  published 0.3924). The blocks are now solved separately, the lossless TE block with eigh:
  R + T = 1 to 1e-14 and R_0 = 0.39243 on every platform tried. G4 now also checks R + T.

### Fixed — absorbing half-space on the growing branch

* The wave vector of a homogeneous reflection or transmission region was `conj(sqrt(x))`, which
  for an absorbing medium (e.g. a metal substrate) picks the growing root: reflectances above 1
  (bare metal 1.068 instead of the Fresnel 0.978). Now `layer.decaying_kz` (Im k_z <= 0); also
  in the scalar 1D solver. Identical for every lossless half-space, so recipes and records on
  glass in air are unchanged. Found by the reference catalogue (cases TF2, G1, G2).

### Added — aperture film in the neighbour correction (`oda_field(aperture_radius=...)`)

* The LPA focus error of the small-lens FDTD records sits in the outermost ring of cells, next to
  the opaque aperture film (ring-by-ring attribution, docs/oda.md); the open rim between the
  cell grid and the aperture is not the cause.
* Optional 0.1 µm conducting film at the bottom of the pillar layer outside the aperture radius
  in every supercell (insensitive to its permittivity), mirrored with the neighbourhood in the
  deduplication.
* 633 nm TiO2: converged at k = 2 → 3 (focus within 0.01 µm), focus 5.025 µm against FDTD 5.060
  (LPA 5.166); 532 nm Si3N4 and 940 nm a-Si at k = 2: focus error 1.2 % or less (LPA 3.9 % and
  3.2 %). FWHM and relative efficiency are not corrected. Still experimental: not used by the
  pipeline or the budget until checked out of sample.
* Tests: film raster geometry, a film outside every supercell changes nothing, deduplicated film
  neighbourhoods equal direct solves.

### Added — fabrication round tools (roadmap F4, preparation of T3; `rcwa/calibration.py`)

* SEM size ingest: least-squares fit measured = slope · design + bias with standard errors and
  residual spread; per-size table; pre-compensation of a second mask (inside the calibrated
  range only).
* Prediction of the lens as built (fitted size change + random error of the fitted spread) and
  comparison with measured optics within the recipe's error budget plus 2u; F4 record in
  `validation/`. T3 still needs real fabrication data; nothing is assigned automatically.
* `examples/30_fabrication_package.py` (calibration pads GDS, pad table, SEM and optics
  templates, measurement plan with the predicted values) and `examples/31_ingest_calibration.py`.
  Documentation: docs/fabrication_round.md. Tests: tests/test_calibration.py.

### Added — small-lens FDTD records for the 940 nm a-Si and 532 nm Si3N4 platforms (V2)

* D 6 / f 6 µm (NA 0.44–0.45), 25 steps per wavelength, PEC aperture, as for 633 nm TiO2.
  Both FAIL the V2 acceptance on the focus: a-Si 940 nm LPA 4.389 vs FDTD 4.528 µm (+3.2 %),
  Si3N4 532 nm 5.321 vs 5.116 µm (−3.9 %); FWHM within 3 %; relative efficiency (power) 0.946 vs
  0.789 (a-Si) and 0.920 vs 0.865 (Si3N4). The records enter the error budget as the model term
  of these platforms (measured LPA error); the platforms stay at T1 for lenses of this NA.

### Added — overlapping-domain neighbour correction, experimental (`rcwa/oda.py`)

* Each lens cell solved in a (2k+1)² RCWA supercell with its real neighbours, entering as a ratio
  to the uniform supercell; cell average of all or of the propagating orders; mirror dedup.
* Checked against the three small-lens FDTD records: the cell-level phase pattern follows FDTD.
  For 633 nm TiO2 the propagating-order variant converges at k = 2 → 3 and moves the FWHM and the
  efficiency part of the way toward FDTD, but leaves the focus at the LPA value; the remaining
  difference sits in the outermost ring next to the aperture. Kept as a diagnostic; not used by
  the pipeline or the budget (docs/oda.md).
* Tests: translation consistency and uniform supercell = single cell (tests/test_oda.py).

### Added — parametrized meta-cell optimization (`rcwa/cellopt.py`)

* Free shape parameters with bounds, targets on the zeroth-order Jones response (abs, re, im,
  power, phase; ratios such as `txx/tyy` for the retardance), weighted cost, full 2D RCWA per
  cell. Optimizers: grid, Bayesian (GP + expected improvement), CMA-ES, differential evolution,
  genetic, particle swarm, simulated annealing, finite-difference gradient descent; bounded,
  seeded, stop at a cost or an evaluation budget, full history.
* Experiment type `cell_optimize` for request notes; report with the cost history, the
  evaluated points and the Jones elements of the best cell.
* Tests: every optimizer on a bowl, CMA-ES and DE on Rosenbrock, reproducibility, stop
  condition, cost definitions, `cell_jones` against the library and under a 90 deg rotation,
  a one-parameter cell against a direct sweep.
* Benchmark (docs/cell_optimization.md): half-wave-plate rectangle at 633 nm, the Bayesian
  optimizer reaches the 441-cell grid optimum after 9 cells.

### Added — recipes from request notes (Obsidian experiment loop)

* Experiment type `recipe`: a note with `deney_tipi: recipe` (or `experiment_type: recipe`) and
  flat front matter (lam0, material, D_lens, f; optional unit cell, tolerances, numerics, field
  of view) runs the recipe pipeline. The report note carries the trust level, the performance
  table with RSS and worst-case budget (lower bounds flagged), the recipe folder and the full
  report; the figure shows the certified library and the efficiencies with their budget.
* In a vault the recipe folder goes to `recipes/<name>/` next to the code (ignored by git).
* `$RCWA_PROJECT_DIR` pointing at a folder with `Deneyler/` uses the vault folder names, so the
  repository can live outside the vault and be driven by a launcher inside it.
* Tests: the recipe runner end to end (T2 on the default platform), the front-matter mapping
  (accepted by `load_spec`), the vault folder names.

### Added — small-lens FDTD validation for square pillars (V2, grid-convergence pair)

* Example 20 with `--shape square`, the D 6 / f 6 um lens (NA 0.447) of the 633 nm TiO2 600/375
  platform, run at 25 and 35 FDTD steps per wavelength (`--tag s25`, `--tag s35`; new option so
  the two runs keep separate files). Both PASSED. LPA vs FDTD (25 / 35 steps): focus 5.194 vs
  5.082 / 5.102 um (-2.1 / -1.8 %), FWHM perpendicular 648 vs 622 / 621 nm (-4.1 / -4.3 %),
  FWHM parallel 678 vs 669 / 668 nm, relative efficiency (S_z) 0.918 vs 0.849 / 0.863. The finer
  grid moves the focus by 0.4 %, the FWHMs by 1 nm and the efficiency by 1.4 points: the
  comparison is grid-converged at this level. Fields decayed below 1e-5 in both runs.
  Estimated cost 1.795 + 6.301 FC.
* Records `validation/V2_lens_D6_f6_square_s{25,35}_TiO2_Siefke_2026-11-15.json`. Both are used
  by the model term (largest deviation over the records, so the coarser grid makes it
  conservative): focus 2.2 %, FWHM 4.3 %, FWHM parallel 1.5 %, relative efficiency 7.0 points.
* Square-pillar recipes of this platform with NA <= 0.447 now reach T2 (the example
  specification with `shape: square`: T2, budget complete). Corner rounding is still not
  modelled and the report keeps saying so; the FDTD runs, like RCWA, use sharp corners.

### Changed — example 18: robust constant-phase fit

* The constant phase between RCWA and FDTD is fitted on the judged sizes; a size that fails on
  its own is now left out of that fit (one at a time, the worst first) and still fails. Before,
  one outlier shifted every other size: in the first square-pillar run a resonance placed
  differently by the two solvers (272.5 nm) moved the fit from -0.026 to -0.117 rad and made
  two good sizes fail. Both fits are recorded. The circle records are unaffected (no outlier;
  same offset to 1e-6).
* Square-pillar unit cells (633 nm TiO2 600/375): at 20 FDTD steps per wavelength the gap
  resonance next to 280 nm sits about one FDTD cell (~13 nm) lower than in RCWA (FDTD |t| 0.61
  vs 0.98 at 272.5 nm); RCWA is converged there (M 9 to 17 unchanged) and FDTD at 40 steps agrees
  (0.965 vs 0.977, -0.02 rad). Sharp-cornered pillars near a gap resonance need >= 40 steps.
* Square unit cells validated (example 18, 40 steps, run time 4 ps, 0.452 FC estimate): the
  same six sizes 128-283 nm, PASSED, largest |d|t|| 0.012, largest dphase 0.033 rad, constant
  phase -0.023 rad with no size left out, all fields decayed below 1e-5. Record
  `validation/V1r_TiO2_Siefke_633_600_375_square_s40_2026-11-14.json`; the 20-step run and the
  two-size convergence run are kept in `validation/superseded/` as diagnostics. Square recipes
  now meet the unit-cell requirement; T2 also needs a square small-lens record (V2).

### Validated — angle-dependent library against FDTD (roadmap P2)

* `examples/21` run (0.300 FC estimate): TiO2_Siefke 600/375 on silica, TE, sizes 100-290 nm,
  10 and 20 deg (the -1 order propagates in the substrate at 20 deg). PASSED at both angles:
  largest |d|t|| 0.019 (290 nm, 20 deg, where |t| drops to 0.70), largest dphase 0.054 rad,
  fitted constant phase -0.04 / -0.03 rad. The projection ratio equals the plane-wave value
  sin(kx L) / (kx L) to four digits (0.9318 / 0.7510), so the sign and the analysis are right.
  Two 10-deg cells (250, 290 nm) did not decay fully (5e-4, 1.4e-4 vs the 1e-5 shutoff); both
  pass with |d|t|| <= 0.0009. Record `validation/V1a_TiO2_Siefke_633_600_375_2026-11-14.json`.
* Recipe pipeline: oblique records ("V1a") are listed separately and shown in the off-axis
  section; before, a file name starting with "V1" would have been counted as a normal-incidence
  unit-cell record. Example 20 takes `--shape square` (separate file names).

### Added — square pillars in the recipe pipeline (roadmap U3, first stage)

* `unit_cell.shape: square` (C4 symmetric, one parameter, polarization independent at normal
  incidence - checked: tx(x pol) = ty(y pol) to 1e-10). Raster, GDS, DRC gap (L - s along the
  axes, exact on a square lattice) and the symmetry-reduced solver already handled squares.
* 633 nm TiO2 platform, square vs circle (H 600 / L 375 nm): phase coverage 1.12 vs 1.05 x 2pi,
  robust FOM 0.950 vs 0.948, 1 vs 8 uncertified sizes. At H = 500 nm the square closes the
  phase circle (largest gap 0.29 rad, FOM 0.938) where the circle does not (1.02 rad).
* Reports note that square corners are modelled sharp (fabrication rounds them; not modelled).
* Validation records now match on the pillar shape too (records without "shape" are circular,
  as every FDTD example used cylinders); example 18 runs square cells (`--shape square`) and all
  FDTD examples write the shape into their records. No square record exists yet, so square
  recipes are T1.
* Two-parameter shapes (rect, ellipse, cross) are refused by the pipeline for now: size errors,
  sidewall taper and the DRC minimum feature act on one dimension only (second stage of U3).

### Added — vector focal-plane propagation and power-flow efficiencies (roadmap P1)

* `FocalField.vector_plane(z, pol)`: Ex, Ey, Ez (div E = 0), H = k x E / k0, S_z. Checks: one
  tilted plane wave is exact to 1e-10 (Ez / Ex = -kx / kz, S_z = k / 2kz); the plane sum of S_z
  equals the spectral power sum (Parseval) and is the same in every plane; Ez is antisymmetric
  about the x axis for a symmetric lens. `design.analyze_focus_vector`: FWHM perpendicular and
  parallel to the polarization, |Ez|^2 share, power-flow efficiencies.
* Recipe metrics and error budgets now use the vector focal plane: FWHM perpendicular (unchanged,
  Ez = 0 on that cut) and parallel to the polarization (new metric), and power-flow (S_z)
  efficiencies instead of |E_y|^2 ratios over the computation window. Example (V2 lens): FWHM
  646 / 675 nm, relative efficiency 0.917 (scalar 0.927), absolute 0.793 (scalar 0.791).
* Found while checking: the V2 relative efficiencies compared |E|^2 over different windows (LPA:
  8 x the aperture, FDTD: the 8 / 12 um monitor), which made the gap look like 2.3-2.7 points.
  Example 20 now also computes the window-independent comparison - S_z through the 3-FWHM focal
  disk / S_z through the near-field monitor over the lens - and the FWHM along the polarization.
  The saved FDTD runs were re-analysed (no new run; records dated 2026-11-14, the 2026-11-13
  ones moved to `validation/superseded/`):
  - FWHM along the polarization, vector LPA vs FDTD: 684 vs 676 nm (D 6), 730 vs 741 nm (D 10);
    the scalar model would be 3.3 % and 5.0 % off.
  - Relative efficiency (power flow): 0.918 vs 0.861 (D 6), 0.921 vs 0.841 (D 10). The FDTD
    lenses scatter more light to wide angles (their focal monitor holds 93.4 % / 92.2 % of the
    transmitted power, the LPA prediction 96.1 % / 97.1 %).
* Consequence: the relative-efficiency model term of the error budget is 8.0 points (was 2.7):
  V2 lens 0.917 +- 0.082. Recipes stay T2 (the budget is complete) with this larger, measured
  uncertainty. Records without the power-flow comparison are not used for that term.
* `examples/21_oblique_unitcell_validation.py`: FDTD check of the angle-dependent library (unit
  cells at 10 and 20 deg, Bloch boundaries with the substrate index, zeroth Fourier coefficient
  of E_y). The simulation set-up was checked (Bloch vectors equal sin(theta) L / lam0); not run yet.

### Added — angle-dependent atom library and off-axis analysis (roadmap P2)

* `rcwa/angular.py`: `angle_library(lib, angles, pol)` solves pillar sizes with RCWA at oblique
  incidence (field angle in air, substrate angle by Snell, plane x-z; TE: ty, TM: tx /
  cos(theta_sub), i.e. tangential field out / in; cached); `orders_at` / `first_order_angle`
  give the extra propagating diffraction orders; `fov_compare(d, angles)` gives the off-axis spot
  with the angle-dependent response and with the former fixed response.
* Checks: an oblique uniform film equals the analytic transfer matrix to < 1e-10 (TE, TM;
  0, 20, 35 deg); theta = 0 equals the normal library bit for bit (TE); a TiO2 pillar at
  20 deg agrees with grcwa in total transmission within 0.012 (measured 0.0070 at 20 deg,
  0.0049 at 0 deg, raster 256); M 9 -> 11 changes T by about 1e-3.
* Finding: the fixed-response assumption holds while only the zeroth order propagates; above
  the angle where a first order enters the substrate (13.4 deg for 633 nm, L = 375 nm on
  silica) it is optimistic. D 10 / f 20 um lens of the 633 nm recipe: relative peak 0.897
  vs 0.960 at 15 deg and 0.786 vs 0.893 at 20 deg (mean pillar transmission 0.874 / 0.822).
* `fov_analysis` has `atom_angle=1` (and `pol=`) for the RCWA response; by default it keeps the
  fixed response and says so, and it marks the substrate-order angle. Recipe specifications
  take an optional `field_of_view` section (report: off-axis table, marked as without error
  budget because V2 was at normal incidence).

### Fixed — distortion reference of the off-axis analysis

* Distortion is now measured against z0 tan(theta) (chief ray on the sensor plane at the
  normal-incidence focus z0) instead of f tan(theta). For lenses with a small Fresnel number
  the focus lies well before f and the old reference reported a large spurious distortion
  (D 4 / f 6 um at 20 deg: -29.2 % -> +8.8 %). The figure title of `fov_analysis` also shows the
  material again. Peak positions are resolved to the FFT grid step L/4 (reported).

### Added — error budget on the predicted performance (roadmap T2)

* `rcwa/budget.py`: for focus, FWHM, Strehl, absolute and relative efficiency, six terms - RCWA
  M vs M+2 (used sizes re-solved), FFT window doubled, film index +-dn, uniform size bias
  +-b and +-b/2, random size error (mean shift + 1 std), and the model term (largest
  FDTD - LPA difference of the platform's V2 records whose NA covers the lens). Totals: root
  sum of squares and linear sum. Strehl and absolute efficiency have no measured model term;
  their totals are flagged as lower bounds, and so are all totals when no record covers the NA.
* Recipe reports show the budget table in R5; the process window (R6) is built from the same
  scenarios and now also lists focus and FWHM. A complete budget is the last requirement of
  T2: recipes of the 633 nm TiO2 platform at NA <= 0.452 are now **T2**; at higher NA they stay
  T1 ("no V2 record covers NA ...").
* Example (V2 lens D 6 / f 6 um): focus 5.167 +- 0.172 um (RSS; model term 0.159 um of it),
  FWHM 646 +- 23 nm, relative efficiency 0.927 +- 0.030; the model term is systematic
  (mean FDTD - LPA: focus -2.6 %, FWHM -2.5 %, relative efficiency -0.024).
* Tests: model-term rules, budget totals, a T2 run against the repository records.

### Added — one-command recipe with manifest and trust level (roadmap S1-S3)

* `rcwa-metalens recipe spec.yaml [--out DIR] [--jobs N]` (`rcwa/recipe_run.py`,
  `docs/recipe_pipeline.md`, example `docs/recipe_spec_example.yaml`): specification -> recipe
  folder with `report.md` (plan sections R1-R10, trust level first), `recipe.json` (all
  numbers), `lens.gds` and `manifest.json` (code version and commit, normalized specification
  and hash, material data hash, validation record hashes, output hashes).
* Steps: validated specification (unknown keys refused); sourced platform data; unit cell
  fixed or searched under the DRC profile, the sub-wavelength condition and the lens NA
  (L <= lam0 / 2NA); refined library with convergence certificate, certified sizes only;
  robust design; focal analysis; process window (size bias, random size error, film index
  shift with RCWA re-solve of the used sizes); matching validation records; reproducible GDS
  read back; DRC with aspect ratio. An infeasible specification gives a report with the
  reason (exit code 3).
* Trust level T0-T2 from an explicit checklist (plan section 7); T3 needs fabrication data
  and is never assigned. T2 also needs a complete error budget (see the T2 entry above).
* Reproducibility checked: byte-identical `report.md`, `recipe.json`, `lens.gds` with a warm
  and an empty library cache and with 1 and 2 worker processes. `gds.layout_to_gds` and
  `gdswriter.write_gds` take `timestamp=` (default unchanged: now).
* Checked against V2: the specification of the V2 lens (D 6 / f 6 um) reproduces its LPA
  numbers exactly (focus 5.167 um, FWHM 646 nm, Strehl 0.914). A 2 x 2 search
  (H 0.55/0.60, L 0.35/0.375) picks 600/375 with robust FOM 0.948, as `recipe_search` did.
* Validation records: `lam0` (0.633 um, the example-20 default every V2 run used) added to the
  V2 records and written by example 20 from now on; the two V2 records analysed before the
  focal-analysis fix moved to `validation/superseded/` (README there).
* New tests `tests/test_recipe_run.py` (24), run in CI. `sigma_nm: 0` gives a nominal
  (complex-match) selection and, correctly, trust level T0.

### Fixed — focal analysis window bias (found by V2)

* `design.FocalField`: on-axis values (`on_axis`, `find_focus`, `strehl_at_focus`, depth of
  focus) now use the Rayleigh-Sommerfeld integral of the aperture samples - exact, no window.
  The FFT angular spectrum is periodic and its window was only 1.6 x the aperture, so light
  leaving at steep angles re-entered from the periodic images: the focus of NA 0.45 lenses
  moved by 2-5 % and zig-zagged with the window size (D 6 um: 5.28 / 5.38 / 5.07 / 5.20 um at
  pad 1.6 / 2 / 3 / 4; converged 5.17 um). A band-limited angular spectrum does not cure it.
  Plane fields (FWHM, efficiencies) keep the FFT, now padded 8 x by default (`FFT_PAD`, capped
  at `FFT_MAX_N` = 2048 samples with a warning); FWHM converges to < 1 % there (was up to 4 %
  off). The FFT is computed lazily, only when a plane field is requested.
* Changed results: every lens metric from `analyze_focus` and the generators that use it.
  Benchmark `lens_16um_default`: focus 19.50 -> 19.18 um, Strehl 0.989 -> 0.965, FWHM
  0.847 -> 0.842 um, absolute efficiency 0.830 -> 0.829 (baseline values updated; timings kept).
  Library and recipe figures of merit (`recipe.library_fom`) do not propagate and are unchanged.
* The achromatic-lens experiment uses `FocalField` instead of its own 1.6 x FFT window.
* New test `test_focal_field_on_axis_is_window_independent`.

### V2 lens validation (3D FDTD)

* `examples/20_lens_fdtd_aperture.py`: 633 nm recipe (TiO2_Siefke 600/375 on silica), PEC
  aperture, NA 0.45. Corrected focal analysis vs Tidy3D:
  - D 6 / f 6 um: focus 5.167 vs 5.006 um at 15 steps/wavelength (-3.1 %), 5.060 um at 25 steps
    (-2.1 %, passes 3 %); a second-order extrapolation gives ~5.09 um (~-1.5 %).
  - D 10 / f 10 um (15 steps only; 25 steps would cost ~6 FC): focus 9.382 vs 9.094 um (-3.1 %,
    misses 3 % by 0.1 point; at 15 steps D 6 also gave -3.1 % and improved to -2.1 % at 25).
  - FWHM in the FDTD monitor plane: 654 vs 637 / 631 nm (D 6, 15 / 25 steps), 704 vs 693 nm
    (D 10); relative efficiency 0.928 vs 0.905 (D 6), 0.929 vs 0.902 (D 10).
  The earlier report of this entry (focus -5.2 / -6.6 %, "unresolved sub-cell content") was
  the window bias above, not a limit of the locally periodic approximation; the "LPA" side of
  the near-field diagnostics used the same biased propagator. Remaining gap ~2 % (about half
  FDTD grid error at 15 steps). The per-cell field in FDTD matches the library within 0.15 rad
  rms (rim -0.12 rad, -17 % amplitude); light outside the cells carries 4.8 % of the power.
* The example now compares FWHM and efficiency in the FDTD monitor plane and computes its
  near-field diagnostics with the Rayleigh-Sommerfeld sum. Re-run on the saved data: the FDTD
  near field propagated gives 5.103 / 9.270 um (direct FDTD 5.060 / 9.094); the propagating
  FDTD field averaged per cell, through the LPA propagator, gives 5.043 / 9.192 um. So with
  the per-cell values taken from FDTD the LPA reproduces the FDTD focus; the remaining ~2 %
  comes from the per-cell values (neighbour coupling, phase rms 0.15-0.17 rad).
* Cost (estimates): 2 x 0.258 + 0.896 + ~1.8 FC.

### Changed defaults — the lens generators use the validated recipe

* `metalens_design_full`, `fov_analysis`, `index_robustness`, `lens_tolerance` and
  `metalens_large_tiled` now default to the 633 nm reference recipe (`docs/recipes`): material
  `TiO2_Siefke` (measured ALD film data) instead of the approximate `TiO2_t` table, period
  375 nm instead of 350 nm, fused-silica substrate (`substrate=SiO2_Malitson`; `substrate=air`
  or `n_sub=` to override) instead of none. `experiments.RECIPE` holds the values; the large
  tiled lens now passes the substrate to its look-up table. The CLI follows helper functions
  recursively when it lists a generator's parameters. Old behaviour:
  `material=TiO2_t period=0.35 substrate=air`.

### Validation — the LPA in 2D, metagratings against FDTD (roadmap P3)

* `examples/19_metagrating_lpa_fdtd.py`, `rcwa/lpa.py`: N-pillar metagratings of the 633 nm
  recipe (design order at sin θ = λ/NL), LPA vs supercell RCWA vs Tidy3D (DiffractionMonitor).

  | N | sin θ | LPA | supercell RCWA | FDTD |
  |---|---|---|---|---|
  | 4 | 0.42 | 0.787 | 0.828 | 0.820 |
  | 6 | 0.28 | 0.881 | 0.895 | 0.896 |
  | 8 | 0.21 | 0.918 | 0.909 | 0.902 |

  Supercell RCWA matches FDTD within 0.008; the LPA is within 3.5 points up to sin θ = 0.42 and
  pessimistic at the largest angle (as in the 1D study). Estimated maximum cost 0.109 FlexCredit.

### Your own process data — measured films and DRC profiles (roadmap M3, F1)

* `materials.register_cauchy`, `register_sellmeier` (ellipsometry fits, range-checked, labelled
  user-supplied) and `register_measured_csv` with a format template `docs/material_template.csv`
  (its numbers are marked as format examples, not data). Check: the Sellmeier form reproduces
  Malitson's fused silica to 1e-12. Tauc–Lorentz is not included (no reference implementation
  to verify it against yet).
* `exporting.drc_check(..., profile=, height=, max_aspect=)`: aspect ratio H / min(width, gap)
  per pillar; profiles by name (`DRC_PROFILES`: this package's own defaults, explicitly not
  foundry rules) or from a YAML file (`docs/drc_profile_template.yaml`, all values null — an
  unfilled profile is refused rather than guessed).

### Fabrication geometry — tapered sidewalls and residual film (roadmap P5, M4)

* `meta_atom_library(..., sidewall_deg=, n_steps=, residual=(material, thickness))`, also in
  `design_lens` and `recipe.evaluate_cell`; `design.pillar_layers` builds the stack (residual film
  on the substrate, then the pillar in n_steps slices whose width changes linearly; the size is
  the mid-height width). The default geometry keeps its cache keys.
* Checks: a residual film with the substrate's index adds exactly exp(+i k0 n_sub t); a vertical
  pillar cut into four slices equals the single layer (1e-9); a taper is widest at the bottom.
* **Process sensitivity of the 633 nm TiO₂ recipe** (atoms chosen for vertical walls and no
  residual, the used sizes re-solved with the defect, FOM of that fixed selection): nominal
  0.961; sidewall 88°: 0.912, 86°: 0.916; residual TiO₂ film 10 nm: 0.941, 20 nm: 0.889.
  A 2° taper costs more than a ±4 nm size bias.
* **Designing for the known process recovers it:** the same recipe designed and evaluated with an
  88° library gives FOM (nominal rule) 0.965 — the loss is gone; with a 20 nm residual film 0.921
  (the film's own reflection remains). Measure sidewall angle and residual thickness (SEM, cross
  section) and pass them to the design: `design_lens(..., sidewall_deg=, residual=)`.

### Recipes — certificate and material-index sensitivity (roadmap N1 in the search, M2)

* `recipe.evaluate_cell(..., certify=True)` / `recipe_search certify=1`: the library is
  certified (M vs M+2) and only certified sizes enter the FOM and the phase gap.
* `recipe.index_sensitivity` / `recipe_search index_dn=…`: atoms chosen at the nominal index,
  the used sizes re-solved at n ± Δn, FOM of that fixed selection. `materials.index_spread`
  compares datasets of one material at a wavelength.
* Findings for the reference recipes (details in `docs/recipes/README.md`): the 633 nm TiO₂
  recipe fails the certificate next to its resonances (11 of 61 sizes, up to 0.83 rad at 310 nm)
  but the robust selection never uses those sizes (FOM unchanged when they are excluded); its
  FOM drops from 0.961 to 0.932 for Δn = +0.02, the difference between the two ALD datasets.
  Si₃N₄ (532 nm) and a-Si (940 nm) pass the certificate; Si₃N₄ is the most index-tolerant
  (±0.02: −0.3 points), a-Si the least (±0.2: −9 to −13 points).

### Validation — all three reference recipes against FDTD (unit cell)

| Recipe | max \|Δ\|t\|\| | max \|Δphase\| | fitted constant phase | est. max cost |
|---|---|---|---|---|
| 633 nm ALD TiO₂, H 600 / L 375 | 0.0022 | 0.0094 rad | −0.027 rad | 0.175 + 0.075 FC |
| 532 nm Si₃N₄, H 800 / L 300 | 0.0025 | 0.030 rad | −0.023 rad | 0.150 FC |
| 940 nm a-Si (absorbing), H 420 / L 350 | 0.0035 | 0.028 rad | −0.031 rad | 0.150 FC |

Five sizes each, fused-silica substrate, bare-interface reference, Tidy3D 2.12.2, RCWA M = 11;
records in `validation/V1r_*`. All fields decayed below the shutoff except the two TiO₂ tasks
next to its 311 nm resonance (re-run, see below).

### Validation — the recommended 633 nm recipe against FDTD

* Recipe: ALD TiO₂ (Siefke data), circles, H = 600 nm, L = 375 nm, on fused silica, light from
  the substrate. `examples/18` picked five sizes spread over the phase circle (145–298 nm) and
  one 4 nm from the 311 nm resonance band (reported only); RCWA M = 11, Tidy3D 2.12.2, 20 steps
  per wavelength. Records: `validation/V1r_TiO2_Siefke_633_600_375_*.json`.
* **Passed:** largest |Δ|t|| 0.0022 and |Δphase| 0.0094 rad (limits 0.02 / 0.1). The fitted
  constant phase is −0.027 rad: with the bare-interface reference it should be ~0, an
  independent confirmation of the phase convention.
* Two tasks next to the resonance had not decayed to the 1e-5 shutoff (4.6e-4, 2.1e-4). Re-run
  with 6 ps: 298 nm still passes (|Δphase| 0.012 rad); 306 nm differs by 0.020 in |t| and 0.089
  rad — the locally periodic library is least reliable next to a resonance, which is what the
  guard/robust selection avoids.
* Cost: estimated maximum 0.175 + 0.075 FlexCredit.
* Examples 17/18 switch the console to UTF-8 (Tidy3D's progress arrows crashed a redirected
  cp1252 console after the batch had finished); example 18 gained `--load` (analyse a finished
  batch from disk), `--sizes`, `--run-time`, `--offset`, `--tag`.

### Recipes — unit-cell search (roadmap U1, U2)

* `rcwa.recipe` and the `recipe_search` generator: height × period scan for a material and
  wavelength under fabrication limits (min feature, min gap, aspect ratio) and the
  sub-wavelength condition; each candidate library is refined and scored by a lens figure of
  merit (focal efficiency of an ideal lens built from it with the robust rule; analytic check
  cos²(π/72) for 36 ideal phases). `recipe.recommend` picks, among candidates that close the
  phase circle (gap ≤ π/4) and are within 0.01 of the best FOM, the one with the fewest deep
  resonances, then the highest NA the period can sample (λ/2L).
* `examples/18_recipe_unitcell_validation.py`: FDTD check of any recipe (substrate incidence,
  bare-interface reference, test sizes picked away from resonances).
* **Reference recipes** (`docs/recipes/`, reports + maps, same limits, fused-silica substrate):
  633 nm ALD TiO₂ → H = 600, L = 375 nm (FOM 0.948, unit cell FDTD-validated); 532 nm LPCVD
  Si₃N₄ → H = 800, L = 300 nm (FOM 0.947, aspect 13.3; RCWA only); 940 nm amorphous Si →
  H = 420, L = 350 nm (FOM 0.880, absorbing; RCWA only, single old dataset — measure the film).
  This meets the 0.4 acceptance item "a recipe for each platform or a proof that none exists";
  the SiN and a-Si recipes still need certification and FDTD.
* Fixed: the aspect-ratio limit rejected H = 900 nm at 60 nm features (0.9/0.06 =
  15.000000000000002 > 15). Fixed: the library cache key used unrounded H, L, λ, so a grid from
  `np.linspace` (0.6000000000000001) missed results computed at 0.6.
* CLI: `--name N` names the figure and also writes the report as `N.md`.
* **633 nm, ALD TiO₂ (Siefke), fused-silica substrate, limits 60 nm / 60 nm / aspect ≤ 15,
  σ = 3 nm** (30 candidates, H 550–800 nm × L 300–400 nm): the current recipe H = 600 nm,
  L = 350 nm does **not** close the phase circle with the measured film index (0.88 × 2π, gap
  0.76 rad). Widening the period to 375 nm does (H = 600 nm: 1.05 × 2π, gap 0.30 rad, FOM 0.948,
  two shallow resonances: the library never drops below |t| = 0.61). The highest FOM, 0.955 at H = 650 / L = 400 nm, comes
  with three resonances, the deepest down to |t| = 0.006. The seven best candidates are within one FOM point.
* Docs: restored the "Focal analysis and metric definitions" heading in `docs/conventions.md`
  (lost in an earlier edit); new "Recipe search" section.

### Materials — sourced datasets (roadmap M1)

* 15 refractiveindex.info files shipped unchanged in `rcwa/materials_data/rii/` (CC0 1.0,
  references and DOIs in `SOURCES.md`): TiO₂ (Siefke ALD, Jolivet amorphous ALD, Sarkar film,
  Devore rutile), Si₃N₄ (Luke, Philipp), SiO₂ (Malitson), Al₂O₃ (Malitson, Boidin, Kischkat),
  GaN (Kawashima, Barker), amorphous Si (Pierce), crystalline Si (Green 2008, Schinke).
  `materials.info(name)` returns the reference and license.
* New full reader `materials.load_rii` / `register_rii` (also behind `register_yaml`):
  formulas 1–5, tabulated n / k / nk blocks merged, validity range = intersection, and no
  extrapolation for formulas either. **Fixed:** the old reader used only the first data block
  (a separate k block was ignored) and evaluated any formula as a Sellmeier formula
  (formula 4, e.g. Devore's rutile, gave wrong values); formulas had no range check.
* Checks: Malitson SiO₂ equals the in-code formula to 2e-16 and gives n_d = 1.4585; Devore
  (formula 4) equals its closed form exactly.
* **Finding for the recipe work (0.4):** the default `TiO2_t` table has n = 2.50 at 633 nm; the
  ALD TiO₂ films are 2.39 (Siefke) and 2.41 (Jolivet), another film 2.13 (Sarkar). The default
  recipe therefore assumes a ~0.1 higher index than measured ALD films. Not changed yet: a lower
  index needs a re-optimized height/period (U1).

### Tooling — benchmark suite (roadmap N5)

* `benchmarks/run.py`: four fixed problems (1D slab against Fresnel, 2D pillar at M = 9 with
  and without the symmetry reduction, the default 20-size library, the default 16 µm lens).
  `--check` fails when a value drifts from `benchmarks/baseline.json`; times are only reported.
  Runs in CI. Baseline from the reference laptop (Windows, i5-5200U): the M = 9 pillar takes
  0.64 s reduced vs 5.33 s full (8.3×); the whole default lens 40 s. Linux vs Windows values
  agree to 1e-12.

### Accuracy — Li factorization for circles (roadmap N4)

* Measured, no code change: with ≥ 60 nm between pillars the Li (zigzag) factorization
  converges geometrically for circles (phase error at M = 7 against M = 15: 0.005 rad at
  150 nm, 0.007 rad at 250 nm, 0.018 rad at 290 nm). The slow convergence at 300 nm came from a
  gap resonance, not from the factorization (see the defaults entry). A normal-vector
  factorization is therefore not needed now; revisit for metals or touching pillars.

### Changed defaults — results change (roadmap U4); re-run designs

Measured for the 16 µm TiO₂ test lens (λ = 633 nm, Λ = 350 nm, H = 600 nm, f = 20 µm) on the
reference laptop. Every change can be undone with a parameter.

| Default | 0.2.1 | now | Why |
|---|---|---|---|
| `M` (design, library) | 7 | 9 | passes the convergence certificate (M→M+2: 0.009 rad, M→M+4: 0.014 rad, all sizes); with N2 an M = 9 solve costs less than an M = 7 solve did |
| size range | 60–300 nm (gap 50 nm) | 60–290 nm (gap 60 nm) | a gap resonance at ~302 nm made the 300 nm pillar converge slowly: 0.16 rad error at M = 7 against M = 15, 0.04 rad still at M = 11 |
| selection | `complex` | `robust`, σ = 3 nm | |
| library | uniform 20 sizes | refined (resonances located) | |
| test lens: Strehl / abs. efficiency | 0.963 / 0.816 | 0.989 / 0.830 | |
| same lens, bias −4 / 0 / +4 nm + random σ = 2 nm (mean efficiency) | 0.798 / 0.810 / 0.802 (complex rule, new range) | 0.813 / 0.820 / 0.811 | |

* Old behaviour: `design_lens(..., mode="complex", refine=False, M=7,
  sizes=default_sizes(L, margin=0.05))`. The generators `metalens_design_full`,
  `metalens_layout_2d`, `fov_analysis`, `index_robustness` and `lens_tolerance` follow the new
  defaults (`selection=complex` restores the old rule); `metalens_large_tiled` keeps its own
  complex-rule LUT.
* `design_lens(..., certify=True)` uses only sizes that pass `certify_library`.

### Performance — mirror-symmetry reduction of the 2D solver (roadmap N2)

* `solve_rcwa_2d(..., symmetry="auto")` (default): at normal incidence, with a purely x- or
  y-polarized source and layer rasters that are mirror-symmetric in x and y, the problem is
  solved in the field-parity subspace ((Mx+1)(My+1) + Mx·My unknowns instead of
  2(2Mx+1)(2My+1)); `rcwa/symmetry.py`. The conditions are checked numerically (raster, the
  convolution matrices, the H-field subspace) and the full problem is used when any fails;
  `res["symmetry"]` says which path ran. `symmetry=False` forces the full problem.
* Same result as the full solve: largest difference in any order 1e-12 (tests cover x/y
  polarization, substrate, absorbing pillar, a three-layer stack; fall-back for oblique
  incidence, mixed polarization and an off-centre pillar).
* Speed (TiO₂ circle, one layer, 2-core VM): M = 5: 4.8×, M = 7: 7.3×, M = 9: 10× (6.2 s →
  0.62 s). The remaining time is mostly the (now small) eigenproblem.
* The full path was also made cheaper without changing a bit of its output: diagonal KX/KY
  products as scalings, and the Li matrices from one FFT per axis instead of one per line.

### Accuracy — convergence certificate (roadmap N1)

* `design.certify_library(lib, dM=2)`: re-solves every size at M + 2 and records the phase and
  |t| change per size (`lib["convergence"]`); default limits 0.02 rad and 0.01 outside
  resonance bands, 0.05 rad inside.
* **Finding:** the default library (TiO₂, 633 nm, Λ = 350 nm, H = 600 nm, M = 7, refined to 59
  sizes) does **not** pass: the largest pillar (300 nm, 50 nm gap to the neighbour) changes by
  0.045 rad from M = 7 to M = 9; the resonance shoulders (218–222 nm) by 0.012–0.022 rad. Large
  fill factors need more orders; with N2 that is now affordable.

### Performance — parallel library (roadmap N3)

* `meta_atom_library(..., n_jobs=)` and `refine_library(..., n_jobs=)`; default from the
  `RCWA_N_JOBS` environment variable, else 1 (serial, unchanged). `0` = all cores.
* `parallel_map` now starts workers with "spawn" and limits each worker to one BLAS thread.
  Without the limit the workers competed for the cores: 2 workers were 2x slower than serial
  on a 2-core machine.
* Measured on the reference laptop (i5-5200U, 2 cores / 4 threads, Windows, 8 sizes, M = 7):
  serial 14.6 s, 2 workers 14.2 s, 4 workers 11.3 s (1.3x). The serial solve already uses
  multi-threaded BLAS and spawn start-up costs ~1 s per worker, so the gain is small on this
  hardware; the roadmap target "≥ 3x on 4 cores" is not reachable on 2 physical cores. Results
  agree with the serial run to 1e-11 (not bit for bit: single-threaded BLAS sums in another
  order).

### Validation — unit cell against FDTD (roadmap V1)

* New `examples/17_unitcell_validation.py`: zeroth-order t from the cell-averaged field over
  an air reference, both sides in the physics convention (no sign guessing), six sizes plus a
  finer-grid FDTD check, cost estimate before any run, JSON record in `validation/`.
* Result (Tidy3D 2.12.2, record `validation/V1_unitcell_2026-11-13.json`): passed. Five
  off-resonance sizes agree within 0.0034 in |t| and 0.034 rad in phase (limits 0.02 and 0.1);
  FDTD grid refinement changes the result by 0.0007 / 0.011 rad. Estimated maximum cost of the
  9-task batch: 0.225 FlexCredit.

### Added — lens tolerance analysis (roadmap B4)

* `design.lens_tolerance` and `design.perturbed_field`: Strehl / absolute-efficiency
  distribution of a lens under a uniform size bias plus a random per-pillar error N(0, σ²).
  The size response is interpolated on a refined library (no extra solves). Against re-solved
  RCWA for uniform bias (same lens as below, ±8 nm, three selection rules, 18 cases) the
  interpolated efficiency agreed within 0.7 points, slightly pessimistic; one Strehl value
  differed by 0.017.
* New generator `lens_tolerance` (24th): default vs robust selection side by side. The existing
  `tolerance_analysis` (1D deflector) is unchanged.
* Measured with the generator defaults (D = 16 µm, f = 20 µm, σ = 2 nm random, 10 trials, bias
  −6…+6 nm): mean efficiency 0.749–0.798 (default selection) vs 0.797–0.821 (robust, σ_design =
  3 nm); Strehl 0.880–0.932 vs 0.944–0.958. Error-free values: 0.816 / 0.963 and 0.831 / 0.987.

### Added — resonance-aware, tolerance-robust atom selection (roadmap B1–B3)

* `design.refine_library`: adaptive refinement of a meta-atom library. Each interval is checked
  at its midpoint against complex linear interpolation and split until it agrees within `tol`.
  `design.find_resonances` records the transmission dips (`lib["resonances"]`: centre,
  half-depth band, width, minimum |t|).
* `design.resonance_mask` and `design_lens(guard_nm=...)`: exclude atoms near a resonance.
* `design.size_error_stats` and `mode="robust"` with `sigma_nm`: atoms are chosen by the expected
  squared error under a Gaussian size error, `|E[t]/A − e^{iφ}|² + Var[t]/A²`, from the refined
  library (no extra solves).
* `design.max_phase_gap`; `design_lens` warns when the usable atoms leave a phase gap > π/4.
* Defaults are unchanged (`mode="complex"`, no refinement, no guard). The default selection
  arithmetic is the same as in 0.2.1; the default lens above gives the 0.2.1 numbers.

Measured (TiO₂ circle, λ = 633 nm, Λ = 350 nm, H = 600 nm, M = 7, D = 16 µm, f = 20 µm; uniform
size bias, the shifted sizes re-solved with RCWA; LPA, no FDTD). Absolute efficiency:

| Selection | 0 | −3 nm | −4 nm | −8 nm | +3 nm | +4 nm |
|---|---|---|---|---|---|---|
| default (20 sizes) | 0.816 | 0.723 | 0.721 | 0.770 | 0.803 | 0.803 |
| refined + `guard_nm=4` | 0.831 | 0.830 | 0.824 | 0.768 | 0.816 | 0.821 |
| refined + `mode="robust", sigma_nm=3` | 0.831 | 0.832 | 0.832 | 0.807 | 0.825 | 0.822 |

The refinement found the guided-mode resonance at 221.05 nm with 39 extra solves (59 sizes in
total). The largest drop within ±4 nm goes from 9.5 points to 0.9 points (robust). The
near-resonance atoms are also where the LPA is least reliable, so avoiding them helps for a
second reason that this table does not measure.

## 0.2.1

* Fixed: on Windows the command line crashed with `UnicodeEncodeError` when its output was
  redirected or the console was not UTF-8 (reports contain λ, Σ, θ, ✅). All entry points now
  switch stdout/stderr to UTF-8. Found by the Windows CI job; a regression test was added.
* Fixed: `inverse_design_deflector` reseeded NumPy's global random generator as a side effect;
  it and `hologram` (new `seed` parameter) now use local generators, so results are reproducible
  without touching global state.
* Tests: the cache test uses a private temporary folder (it failed on a second run because of
  the reseeding above).

## 0.2.0

A correctness and structure release. Several results change with respect to 0.1.0 — in every
case because 0.1.0 was wrong or less accurate. Re-run designs made with 0.1.0.

### Fixed — physics

* **1D lens designers produced diverging lenses.** `lens_fullwave_1d`, `achromatic_analysis`
  and examples 08–11 used the raw solver phase (engineering convention `exp(+jωt)`) in a
  physics-convention lens profile; a matching sign error in the propagation hid it. Both are
  corrected, and `rcwa.convention` now defines the rule in one place. The 2D designers were
  already correct.
* **Absorbing materials produced gain** in the native solvers (`Im(eps) > 0` was treated with
  the wrong sign; a lossy film gave R + T ≈ 3). Inputs are now conjugated internally;
  results match the analytic absorbing film and grcwa. Lens designers now include
  absorption instead of silently dropping it.
* **`hiacc2d` passed angles in degrees to grcwa**, which expects radians (wrong results at
  oblique incidence). A polarization argument was added.
* **NaN at an exact Rayleigh anomaly** (period an integer multiple of the wavelength).
* **Strehl ratio could exceed 1** for small lenses; it is now referenced to an ideal lens
  focused at the same plane.
* **FWHM** was quantized to the grid and counted sidelobes above half maximum; it is now the
  interpolated main-lobe width.
* **DRC** inspected only one nearest neighbour and could miss a violation on a square
  lattice; it now checks the eight nearest and scales to millions of pillars.
* `run_fullwave(backend="meep", until=...)` raised `TypeError`.
* Material tables silently clamped outside their wavelength range; they now raise an error.
* `lens_fullwave_1d`: the focus is computed from the exit field windowed to the lens
  aperture (the plane wave leaking through the guard gaps and the periodic replicas used to
  corrupt the result); the largest energy-conserving order count is used.

### Changed — accuracy and speed

* 2D solver: **Li's Fourier factorization is the default** (`rule="li"`). At the same order
  count the library phase is several times closer to the converged value than with the
  plain Laurent rule (`rule="laurent"` is still available).
* Full-vector 1D solver: Li's inverse rule for TM (`rule="inverse"`, default).
* Designers rasterize meta-atoms at 512 samples per period instead of 48–100.
* Solver core: redundant matrix inversions removed, convolution matrices vectorized
  (about one third faster, identical results).
* Atom selection minimizes the complex error and optimizes the global phase offset
  (`selection=phase` restores nearest-phase matching).
* `solve_1d_auto` / `solve_2d_auto` return the largest stable order count.

### Added

* `rcwa.design` — shared design core (library, selection, `FocalField`, `analyze_focus`).
* `rcwa.convention` — `to_physical`, `physical_phase`, `propagate_orders_1d`.
* Command line `rcwa-metalens` (`list`, `help <type>`, `<type> key=value …`, `run`, `--out`);
  parameter help is generated from the generators themselves; unknown parameters are rejected.
* Hierarchical GDS output (default): about 36 bytes per pillar instead of about 415.
* Substrate index `n_sub` in the design generators and in the FDTD bridges.
* `materials.info()` — provenance and valid range; helpful errors for unknown names.
* End-to-end tests for all 23 generators, the CLI and the note workflow; lint in CI; CI
  installs the package and runs the installed command; Windows job.
* Note workflow accepts English front matter (`experiment_type`, `status: pending`).

### Moved / renamed

* `run_experiment.py` → `rcwa/experiments.py`, `metadesign.py` → `rcwa/cli.py` (thin launchers
  with the old names remain in the repository root).
* Outputs of a plain clone go to `./workspace/{experiments,reports,outputs}` (previously two
  folders above the repository). Inside an Obsidian vault the vault folders are still used.
  The cache moved to `~/.cache/rcwa-metalens` (`RCWA_CACHE_DIR`).
* `.bat` launchers: `setup_env.bat`, `run_experiments.bat`, `run_tests.bat`, `create_shortcuts.bat`.
* `examples/05_grcwa_karsilastirma.py` → `05_grcwa_comparison.py`; examples write to `examples/output/`.
* Result keys: `M_denenen` → `M_tried`; DRC violations `tip`/`deger` → `type`/`value`;
  `fullwave` `not` → `note`; lattice label `non-ortogonal` → `non-orthogonal`.
* Library phases in reports are given in the physics convention (increasing with delay).
* Code, comments and reports translated to English.

### Not re-validated in this release

* The FDTD comparisons (Tidy3D / Meep) were made with 0.1.0 and have not been repeated.
* FDTD bridges with a substrate and the GPU back-ends have not been run on real installations.

## 0.1.0

Initial public version.
