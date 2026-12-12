# Reference catalogue - sources and coverage

The catalogue (`rcwa/reference.py`) holds cases whose answer is known independently of this
code: either an exact closed-form result of the theory, or a converged value published in a
peer-reviewed paper and reproduced by several independent methods. Every change to the code is
checked against it (`pytest tests/test_reference_catalog.py`, about 2 min); the report with all
numbers is [reference_catalog.md](reference_catalog.md) (`python examples/40_reference_catalog.py`).

## Sources and why they can be trusted

| Cases | Source | Trust basis |
|---|---|---|
| TF1, TF2, TF6 | Fresnel equations (Born & Wolf, *Principles of Optics*, sec. 1.5) | exact closed form |
| TF3, TF5 | quarter-wave layer and stack admittance (Macleod, *Thin-Film Optical Filters*, ch. 3, 5) | exact closed form |
| TF4 | Airy function of a lossless slab (Born & Wolf sec. 7.6) | exact closed form |
| G1, G2, G2b | metallic lamellar grating, λ = d = h = 1 µm, f = 0.5, n = 0.22 + 6.71i, 30°: the standard TM-convergence benchmark since Granet & Guizal (JOSA A 13, 1019, 1996) and Lalanne & Morris (JOSA A 13, 779, 1996) | converged values agree across methods: TE R₋₁ = 0.73428 (PFMM and Gegenbauer modal method, Edee, JOSA A 28, 2006, 2011, doi:10.1364/JOSAA.28.002006, Tables 1-2); TM R₀ = 0.848481678905 (Semenikhin & Zanuccoli, arXiv:1502.02728, extrapolated), 0.84848-0.84849 (Edee Table 2), 0.8484782 (adaptive FEM, Bao, Chen & Wu) |
| G3 | the same grating with a lossless metal n = 6.71i | Edee 2011 Table 3, converged to 5 digits |
| G4 | high-contrast dielectric grating n = 5, d = 10λ, f = 0.1, 10° | Edee 2011 Tables 5-6 (TE converged to 0.3924-0.3925; the TM column is not converged in the source and is not used) |
| G5 | dielectric grating n = 2.3 on 1.5, d = 2λ, width 0.234 d, 30°, TM | Semenikhin & Zanuccoli 2015 (12 digits) |
| C1 | checkerboard crossed grating (Li, JOSA A 14, 2758, 1997, doi:10.1364/JOSAA.14.002758, example 1, Table 1) | the founding paper of the Li factorization for crossed gratings; compared at the same truncation (441 harmonics); an independent FEM (Demésy et al., arXiv:1302.1032) gives the same values within 1e-3 |
| C2 | energy conservation of the 2D solver, 625-961 orders, oblique and normal (mirror-symmetric path) | Poynting theorem - exact for lossless media |
| C3 | reciprocity of the zeroth transmitted order, absorbing rotated ellipse, both directions and both polarization conversions | Lorentz reciprocity - exact for any reciprocal medium, lossy included |
| C4 | circular holes in a 50 nm absorbing layer (n = 1.75 + 1.5i) on glass, 1 µm period, 0.5 µm | Schuster et al., JOSA A 24, 2880 (2007) normal-vector FMM R₀ = 0.24420, and FEM R₀ = 0.24415 (Demésy et al.); two independent methods agree to 5e-5 |
| P1 | on-axis Rayleigh-Sommerfeld field of a circular aperture | exact closed form |
| P2 | Airy pattern FWHM 1.02899 λ/(2NA) and peak (πa²/λf)² | exact in the paraxial limit; tested at NA 0.05 |
| M1 | fused silica, Malitson (J. Opt. Soc. Am. 55, 1205, 1965) | published Sellmeier formula |

Orientation conventions used to compare with the papers (order signs, the paper's exp(+iωt) metal
index 0.22 − 6.71i, Li's skewed unit cell B vs our square cell A) are written in the docstring of
`rcwa/reference.py` and in each case.

## What the catalogue found

The first run failed G1, G2 and TF2: with an absorbing half-space (here a metal substrate) the
homogeneous-region wave vector was taken on the growing branch (`conj(sqrt(x))`), giving
reflectances above 1. Fixed in `layer.decaying_kz` (Im k_z ≤ 0 in the solver convention); for
every lossless half-space the old and new expressions are identical, so all designs on glass
substrates in air (every recipe and validation record) are unaffected.

The second finding (CI, Python 3.10/3.11): in the high-contrast case G4 the 1D solver lost energy
conservation (R + T up to 1.005) and its R₀ depended on the BLAS build, because the TE and TM
blocks were diagonalized together. They are now solved separately (TE with `eigh`). Since then
every 1D and 2D solve records `energy_error` (R + T − 1 for lossless structures) and warns above
1e-6 (`layer.check_energy`); C2 checks the 2D solver at up to 961 orders.

## Coverage: which analysis is checked by what

| Analysis / module | Checked by |
|---|---|
| 1D RCWA (`grating`, `angle_sweep`, `wavelength_sweep`, `lens_fullwave_1d`) | TF1-TF5, G1-G5 |
| 2D RCWA (`grating2d`, `metalens_pillar_2d`, `param_map_2d`, libraries, recipes) | TF6, G2b, C1-C4; Tidy3D V1 unit-cell records (report) |
| Oblique / conical incidence (`angular.py`, `fov_analysis`) | TF1, TF2, TF6, G1-G5 (30°), C1; grcwa cross-check in tests/test_angular.py |
| Free-space propagation and focal metrics (`FocalField`, `analyze_focus`) | P1, P2 |
| Material data | M1; `test_sourced_materials_match_independent_formulas` |
| Lens prediction as a whole (LPA) | Tidy3D V2 small-lens records (report): passes at D 6/f 6 and D 10/f 10 µm (NA 0.45) for 633 nm TiO2; fails at NA 0.45 for 532 nm Si3N4 and 940 nm a-Si, and at NA 0.24 (D 6/f 12 µm) for Si3N4 (focus) and a-Si (FWHM) |
| Neighbour correction (`oda.py`) | the same FDTD records: corrected cell field within 0.8 % of the FDTD cell field in focus on six lenses, three of them out of sample (docs/oda.md) |

Not covered by an external reference (no published exact answer exists for them): the LPA lens
design itself beyond the FDTD records, tolerance and Monte Carlo budgets, inverse design, holograms, vortex beams and
polarization multiplexing. These are built from the covered parts (RCWA, propagation), and their
internal consistency is in the unit tests.
