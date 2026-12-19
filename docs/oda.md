# Neighbour coupling: overlapping-domain correction (`rcwa/oda.py`) — experimental

**Status: experimental, not a model term.** What is established:

1. The LPA focus error of the small-lens FDTD records sits in the outermost ring of cells, next to
   the opaque aperture film (section "Where the focus error comes from").
2. With the film in the supercells (`aperture_radius`), the corrected aperture field reproduces
   the FDTD aperture field: on six lenses - three studied, three checked afterwards without any
   change to the method - the focus it gives agrees within 0.8 % with the focus of the
   FDTD cell field through the same propagator (LPA: 2.7-6.8 %). It converges in the
   neighbourhood size (633 nm TiO2: k = 2 -> 3 within 0.01 um).
3. What it does not yet give is the full FDTD focus: light through the open rim between the cell
   grid and the circular aperture shifts the FDTD focus by +0.12 to +0.37 um, most for lenses of
   low Fresnel number. A first rim model (`include_rim`) has the right sign but overshoots
   (+0.65 um against +0.37 um for the D 6 / f 12 Si3N4 lens).

It is offered by the recipe pipeline as an optional, experimental second prediction
(`high_fidelity` in the specification, docs/recipe_pipeline.md); it does not enter the trust level
or the error budget until a k = 3 convergence check.
4. A sub-cell near field (`subsample`, with the rim cells) predicts focus, FWHM and efficiency
   together and is the closest full model so far (section "Sub-cell near field with the rim"),
   but its rim contribution is not converged in the neighbourhood size.

## Method

The locally periodic approximation (LPA) gives every pillar the response it has in an infinite
array of identical pillars. `oda.oda_field(design, k, Mc)` solves each lens cell instead in a
(2k+1) × (2k+1) RCWA supercell holding its real neighbours (overlapping domains, Lin & Johnson,
Opt. Express 27, 15765 (2019); with RCWA the domain is periodic, so the neighbourhood repeats at a
distance of 2k+1 cells). The cell field is the average over the central cell of the transmitted
orders, either all orders (`E0_all_orders`) or only the propagating ones (`E0_propagating`). The
supercell runs at Mc orders per cell and enters as a ratio, so its truncation error cancels to
first order:

    E_oda = E_lpa(M) * E_super(real neighbours, Mc) / E_super(identical neighbours, Mc)

Neighbourhoods related by a mirror are solved once (52 distinct neighbourhoods for the 208-cell
D 6 µm TiO2 lens).

Cell average: order m carries exp(+j 2π m x / L_sup) in raster coordinates (plain FFT, pixel p at
x = p dx), so the average over the central cell is sinc(m / (2k+1)) · exp(+j 2π m x_c / L_sup)
with x_c = L_sup/2 − dx/2. A first version omitted the phase factor, so odd orders entered with the
wrong sign (|ratio| ≈ 0.44, focus 4.92 µm); `tests/test_oda.py` now checks the bookkeeping with two
exact properties: translation (the central cell of a rolled neighbourhood equals the corresponding
off-centre cell of the original) and a uniform supercell equal to the periodic single cell.

## Without the film: results against the small-lens FDTD records (NA ≈ 0.45, D 6 µm, f 6 µm)

Focus from the exit surface (µm). "FDTD → LPA prop." is the FDTD cell field low-passed to the
propagating spectrum and propagated with the LPA propagator: the like-for-like target for a
corrected aperture field (it removes the propagator difference).

| Platform | LPA | ODA prop. k=1 | ODA prop. k=2 | ODA prop. k=3 | FDTD → LPA prop. | FDTD |
|---|---|---|---|---|---|---|
| 633 nm TiO2 600/375 | 5.166 | 5.131 | 5.174 | 5.169 | 5.043 | 5.060 |
| 940 nm a-Si 420/350 | 4.388 | 4.524 | 4.573 | – | 4.581 | 4.528 |
| 532 nm Si3N4 800/300 | 5.320 | 5.274 | – | – | 5.070 | 5.116 |

All orders instead of propagating only (633 nm TiO2): k=1 4.993, k=2 5.172, k=3 5.118 (not
converged). Mc = 2, 3, 4 agree within 0.02 µm at k = 1.

633 nm TiO2, propagating variant, other metrics in the FDTD focal plane (LPA → k=1 → k=2 → k=3 |
FDTD): FWHM 654 → 655 → 640 → 640 | 631 nm; FWHM along the polarization 684 → 704 → 686 → 689 |
676 nm; relative efficiency (power) 0.918 → 0.922 → 0.894 → 0.894 | 0.861. Converged at k = 2: the
FWHM moves 14 of the 23 nm toward FDTD, the efficiency 24 of the 57 points, the focus not at all.

Cell-level pattern (mean phase deviation from the design per radial bin): for 633 nm TiO2 at
k = 3 (all orders) +0.13, −0.08, +0.01, +0.07, −0.14 rad against the FDTD low-passed cell field
+0.13, −0.04, +0.02, +0.06, −0.23 rad; relative amplitude 1.09, 1.01, 0.92, 1.02, 0.99 against
1.15, 1.04, 0.95, 1.06, 0.80. The signs and the inner-bin values follow FDTD on all three platforms — e.g. Si3N4 +0.20, +0.18,
−0.31, +0.09 rad against FDTD +0.26, +0.17, −0.12, +0.03 rad; a-Si edge bin +0.44 (k=1) against
+0.37 rad. The correction therefore captures real neighbour coupling, but the focal metrics move
by different amounts and in different directions as k grows.

What remains: the largest disagreement is the outermost ring, where FDTD shows 20 % less
amplitude and a further −0.09 rad. The supercell cannot model it — the lens edge there meets the
PEC aperture film, which the supercell does not contain — so the aperture edge is the next
candidate for the remaining focus error. At k = 1 the periodic supercell also repeats the
neighbourhood 3 cells away, which is why k = 1 results differ from the converged ones. Cost of
k = 3: about 2 min and 4 GB per neighbourhood (one at a time on an 8 GB machine; 97 min for the
D 6 µm lens). The a-Si and Si3N4 rows are not yet checked for k-convergence.

## Use

    from rcwa import oda
    o = oda.oda_field(d, k=1, Mc=2, n_jobs=2)        # d = design.design_lens(...)
    o["E0_propagating"], o["E0_all_orders"], o["ratio"]
    o = oda.oda_field(d, k=2, Mc=2, n_jobs=1, aperture_radius=d["D_lens"] / 2 + d["L"] / 2)   # with the film

The fields have the normalisation of `d["E0"]` and can replace it in `design.analyze_focus`.

## Where the focus error comes from (633 nm TiO2, D 6 / f 6 µm)

The FDTD record holds the mean deviation of the FDTD cell field from the design per radial ring.
Applying one ring at a time to the LPA field and propagating it:

| Ring (µm) | cells | focus shift (phase + amplitude) |
|---|---|---|
| 0.00–0.68 | 12 | −0.026 µm |
| 0.68–1.35 | 32 | +0.018 µm |
| 1.35–2.03 | 44 | +0.002 µm |
| 2.03–2.70 | 76 | +0.021 µm |
| **2.70–3.38** | **44** | **−0.138 µm** (phase alone −0.115) |
| all rings | 208 | 5.166 → 5.051 µm (FDTD 5.060) |

The open rim between the square cell grid and the circular aperture (9 % of the lens area,
modelled as bare substrate) moves the focus by only −0.015 µm, and the film clipping cell
corners by −0.003 µm. The outermost ring is where the cells meet the film.

## With the aperture film in the supercells

`oda_field(..., aperture_radius=D/2 + L/2)` puts a 0.1 µm film at the bottom of the pillar layer
for r ≥ the radius, as in the FDTD records. RCWA cannot hold a PEC; the film is a good conductor
of permittivity −1000 + 100i, and the result does not depend on that choice (−300 + 30i,
−1000 + 0.1i and −3000 + 300i move the focus by ≤ 0.006 µm). Mc = 2 vs 3: ≤ 0.004 µm.
Mirror deduplication mirrors the film raster with the neighbourhood (checked against direct
solves in tests/test_oda.py).

Focus (µm), all-orders / propagating-orders cell average:

| Platform | LPA | k=1 | k=2 | k=3 | FDTD → LPA prop. | FDTD |
|---|---|---|---|---|---|---|
| 633 nm TiO2 | 5.166 | 4.937 / 5.061 | 5.024 / 5.108 | **5.025 / 5.099** | 5.043 | 5.060 |
| 532 nm Si3N4 | 5.320 | 5.104 / 5.173 | 5.057 / 5.094 | – | 5.070 | 5.116 |
| 940 nm a-Si | 4.388 | 4.411 / 4.486 | 4.489 / 4.509 | – | 4.581 | 4.528 |

633 nm TiO2 at k = 3, cell field per ring against FDTD (mean phase deviation rad / relative
amplitude), all orders: +0.14/1.10, −0.06/1.02, +0.03/0.92, +0.08/1.05, −0.26/0.80; FDTD
+0.13/1.15, −0.04/1.04, +0.02/0.95, +0.06/1.06, −0.23/0.80.

Other metrics in the FDTD focal plane (FWHM ⊥ / ∥ in nm, relative efficiency S_z):

| Platform | LPA | ODA + film (all orders) | FDTD |
|---|---|---|---|
| 633 nm TiO2 (k=3) | 654 / 684, 0.918 | 659 / 694, 0.909 | 631 / 676, 0.861 |
| 532 nm Si3N4 (k=2) | 558 / 582, 0.920 | 565 / 593, 0.893 | 551 / 584, 0.865 |
| 940 nm a-Si (k=2) | 873 / 924, 0.946 | 875 / 999, 0.899 | 850 / 1012, 0.789 |

The FWHM is not improved, and the efficiency gap shrinks only partly (a-Si: 0.157 → 0.110).
Cost: k = 3 with the film took 170 min for the D 6 µm lens (one solve at a time, about 4 GB).

## Out-of-sample check (three lenses not used while developing the method)

Focus from the exit surface (um). "FDTD cells" is the FDTD near field averaged over the lens
cells and propagated with our propagator - the like-for-like target of a corrected cell field
(record key `z_focus_lpa_of_fdtd_cells`). ODA: film, all orders, k = 2, Mc = 2, cells only.

| Lens | NA | LPA | ODA + film | FDTD cells | FDTD | ODA - FDTD cells | LPA - FDTD cells |
|---|---|---|---|---|---|---|---|
| 633 nm TiO2 D 6 / f 6 (studied) | 0.45 | 5.166 | 5.024 | 4.989 | 5.060 | +0.7 % | +3.5 % |
| 532 nm Si3N4 D 6 / f 6 (studied) | 0.45 | 5.320 | 5.057 | 5.027 | 5.116 | +0.6 % | +5.8 % |
| 940 nm a-Si D 6 / f 6 (studied) | 0.44 | 4.388 | 4.489 | 4.510 | 4.528 | -0.5 % | -2.7 % |
| **633 nm TiO2 D 10 / f 10** | 0.45 | 9.382 | 9.160 | 9.149 | 9.220 | +0.1 % | +2.5 % |
| **532 nm Si3N4 D 6 / f 12** | 0.24 | 8.569 | 8.002 | 8.021 | 8.240 | -0.2 % | +6.8 % |
| **940 nm a-Si D 6 / f 12** | 0.24 | 6.128 | 5.832 | 5.788 | 6.003 | +0.8 % | +5.9 % |

The D 10 / f 10 row uses the 25-step record of 2026-12-13; the earlier 15-step record (FDTD
focus 9.094 um, cells 9.139 um) is in validation/superseded.

The ring profile of the cell field follows FDTD on the new lenses as well (Si3N4 D 6 / f 12, mean
phase / relative amplitude per ring: +0.09/0.99, +0.09/0.98, +0.07/1.02, -0.02/1.05, -0.20/0.71;
FDTD +0.09/1.02, +0.09/1.01, +0.06/1.01, +0.00/1.04, -0.20/0.72). On the a-Si D 6 / f 12 lens the
FWHM moves from 1139 nm (LPA) to 1234 nm (FDTD 1217 nm).

Against the full FDTD focus the remaining differences are -2.9 to -0.7 %; they come from the rim
(record keys `z_focus_fdtd_nearfield_propagated` vs `z_focus_fdtd_nearfield_cells_only`: +0.16,
+0.12, +0.37 and +0.30 um for the D 6 / f 6 TiO2, D 6 / f 6 Si3N4, D 6 / f 12 Si3N4 and D 6 / f 12
a-Si lenses). `include_rim=True` adds the empty cells whose square meets the opening, each solved
with its neighbours and the film: +0.13 um for the D 6 / f 6 TiO2 lens (k = 1; FDTD +0.16) but
+0.65 um for the D 6 / f 12 Si3N4 lens (k = 2; FDTD +0.37). A cell average is too coarse for a field
that changes within the half cell between the grid and the aperture edge.

## Sub-cell near field with the rim (`subsample`, `include_rim`)

The cell average throws away how the field varies inside a cell, which is what the half cell
between the square grid and the circular aperture consists of. With `subsample=u` every
supercell also returns its central-cell field at u x u points at height z (all orders,
evanescent ones decayed), mirrored back from the deduplicated neighbourhood and normalised per
cell like E0; the mosaic is propagated with `FocalField(fine, L/u, u=1)` exactly like the FDTD
near-field diagnostic of the V2 records (u = 16, z = 0.05 um). Tests: the mosaic keeps the lens
symmetry to 1e-9 and averages to the cell field.

Results, k = 2, Mc = 2 (Mc = 3 changes the focus by < 0.003 um), against FDTD (focus um /
FWHM nm / relative efficiency S_z):

| Lens | LPA | sub-cell ODA + film + rim | FDTD |
|---|---|---|---|
| 633 nm TiO2 D 6 / f 6 | 5.167 / 654 / 0.918 | 5.089 / 634 / 0.845 | 5.060 / 631 / 0.861 |
| 532 nm Si3N4 D 6 / f 6 | 5.321 / 558 / 0.920 | 5.112 / 543 / 0.865 | 5.116 / 551 / 0.865 |
| 940 nm a-Si D 6 / f 6 | 4.389 / 873 / 0.946 | 4.659 / 838 / 0.848 | 4.528 / 850 / 0.789 |
| 532 nm Si3N4 D 6 / f 12 | 8.569 / 838 / 0.932 | 8.376 / 836 / 0.950 | 8.240 / 832 / 0.925 |
| 940 nm a-Si D 6 / f 12 | 6.128 / 1139 / 0.945 | 6.133 / 1275 / 0.923 | 6.003 / 1217 / 0.860 |

Focus error: -0.1 to +2.9 % (LPA: -3.1 to +4.0 %); the FWHM moves to within 5 % everywhere and
the efficiency gap shrinks on four of the five lenses (it grows from 0.007 to 0.025 on the Si3N4 D 6 / f 12 lens). The D 10 / f 10 lens was not run (about
2.5 h at k = 2).

**Not converged:** the rim part of the focus shift (full minus lens cells) is +0.11, +0.16, +0.22,
+0.54 and +0.42 um against +0.16, +0.12, +0.06, +0.37 and +0.30 um in FDTD, and for the a-Si
D 6 / f 6 lens it changes sign from k = 1 (-0.20 um) to k = 2 (+0.22 um). The light that crosses
the rim is scattered by the lens edge, and a periodic supercell of (2k+1) L > lambda repeats that
edge coherently: its diffraction orders propagate and interfere in the rim. The lens cells
themselves are converged (k = 2 -> 3 within 0.01 um for TiO2). Removing the artefact needs either
non-periodic supercells (absorbing layers at the supercell boundary, as in the aperiodic Fourier
modal method) or larger neighbourhoods for the edge cells only (k = 3 costs about 2 min and 4 GB
per neighbourhood).

## Non-periodic supercells (`rcwa/pml2d.py`, `oda_field(pml_cells=1)`) - in progress

To remove the periodic repetition of the edge scattering, `pml2d.solve_pml` is a 2D RCWA with
perfectly matched layers as a complex coordinate stretch at the supercell boundary (aperiodic
Fourier modal method: Lalanne & Silberstein, Opt. Lett. 25, 1092 (2000); Silberstein et al.,
JOSA A 18, 2865 (2001); Hugonin & Lalanne, JOSA A 22, 1844 (2005)): d/dx -> (1/s_x) d/dx with
s = 1 + i a (d/w)^2 in a layer of width w, so K_x becomes [[1/s_x]] K_x and every homogeneous
region is solved as an eigenproblem (the gap and half-space modes are cached per supercell size).

Checks (tests/test_pml2d.py): with a = 0 it is the periodic solver (difference 1e-16); a uniform
slab is unchanged by the PML (1e-10). Isolation: one TiO2-like pillar in the middle of a
supercell of 5 and of 7 cells - the cell-averaged field above it is 0.049+0.570i and
-0.224+0.493i in a periodic supercell (the images 5 and 7 cells away still couple), but
0.037+0.593i and 0.029+0.594i with the PML (a = 3, w = one cell).

In `oda_field`, `pml_cells = 1` surrounds a neighbourhood by one empty cell (film continued)
holding the PML; `pml_scope` chooses which cells: "edge" puts every cell whose window reaches the aperture film
are solved this way, against a reference patch of (2k+1)^2 identical cells in the same frame.
`$RCWA_ODA_CACHE` keeps every solved neighbourhood on disk, so long runs resume.

Status: not yet converged. On the 633 nm TiO2 D 6 / f 6 lens at k = 1 the focus is 4.81 um at
Mc = 2 (every cell non-periodic) and 4.91 um at Mc = 1.5 (edge cells only), against FDTD 5.06 um;
the rim part of the shift is +0.08 / +0.10 um (FDTD +0.16). k = 2 costs about 5 min per
neighbourhood (1089 orders, ~3.5 GB) on a 2-core machine - about 7 h per lens - and has not
been completed yet.

## Hybrid: lens cells periodic, rim cells non-periodic (`pml_scope="rim"`, default)

Solving the lens cells near the edge in a PML frame cuts their neighbourhood two cells into the
lens and moved their focus (D 6 / f 6 TiO2, k = 2: lens cells 5.034 um against 4.980 periodic and
4.944 FDTD), while the rim, whose light is what the periodic frame repeats, came out right. The
default therefore solves the lens cells in the periodic frame (converged there) and only the rim
cells outside the lens in the PML frame (reference: an empty patch, i.e. the bare substrate).
k = 2, Mc = 2, u = 16, z = 0.05 um, PML one cell wide, a = 3 (focus um / FWHM nm / relative
efficiency S_z):

| Lens | LPA | periodic sub-cell | **hybrid** | FDTD | hybrid - FDTD (focus, FWHM) |
|---|---|---|---|---|---|
| 633 nm TiO2 D 6 / f 6 | 5.167 / 654 / 0.918 | 5.089 / 634 / 0.845 | **5.151 / 638 / 0.854** | 5.060 / 631 / 0.861 | +1.8 %, +1.1 % |
| 532 nm Si3N4 D 6 / f 6 | 5.321 / 558 / 0.920 | 5.112 / 543 / 0.865 | **5.107 / 544 / 0.871** | 5.116 / 551 / 0.865 | -0.2 %, -1.3 % |
| 940 nm a-Si D 6 / f 6 | 4.389 / 873 / 0.946 | 4.659 / 838 / 0.848 | **4.436 / 844 / 0.824** | 4.528 / 850 / 0.789 | -2.0 %, -0.7 % |
| 532 nm Si3N4 D 6 / f 12 | 8.569 / 838 / 0.932 | 8.376 / 836 / 0.950 | **8.308 / 832 / 0.956** | 8.240 / 832 / 0.925 | +0.8 %, 0.0 % |
| 940 nm a-Si D 6 / f 12 | 6.128 / 1139 / 0.945 | 6.133 / 1275 / 0.923 | **6.047 / 1248 / 0.940** | 6.003 / 1217 / 0.860 | +0.7 %, +2.5 % |
| **633 nm TiO2 D 10 / f 10** (independent check) | 9.382 / 686 / 0.920 | - | **9.314 / 671 / 0.849** | 9.220 / 667 / 0.850 | +1.0 %, +0.6 % |
| **940 nm a-Si D 10 / f 10** (pre-registered) | 8.775 / 956 / 0.924 | - | **8.836 / 912 / 0.904** | 8.666 / 923 / 0.882 | +2.0 %, -1.2 % |

The D 10 / f 10 lens (673 cells, 25-step FDTD record) was run only after the method was fixed:
focus +1.0 % (+0.4 % against the FDTD near field through the same propagator), FWHM 671/721 nm
against 667/721 nm, relative efficiency 0.849 against 0.850 (LPA 0.920); lens cells alone 9.149
against 9.148 um; rim shift +0.17 against +0.13 um, rim power 4.2 against 4.8 %.

All six lenses meet the V2 acceptance (focus within 3 %, FWHM within 5 %); the LPA meets it on
two. Mean focus error 1.1 % (LPA 2.8 %).

The rim part of the focus shift (full minus lens cells) against FDTD: +0.17 / +0.16, +0.15 / +0.12,
-0.01 / +0.06, +0.47 / +0.37, +0.33 / +0.30 um (periodic frame: +0.11, +0.16, +0.22, +0.54,
+0.42 um) - the mean error halves (0.05 against 0.11 um), the largest is 0.10 um. The rim power share is lower than in FDTD on four lenses (2.8-6.0 % against 4.7-9.6 %).

Limits that remain: the relative efficiency is not corrected on the two f 12 lenses (0.956 and
0.940 against FDTD 0.925 and 0.860); against the FDTD near field propagated with the same
propagator (record key z_focus_fdtd_nearfield_propagated) the focus differs by -2.5 to +0.9 %;
k = 3 has not been run for the hybrid. Cost: the rim
neighbourhoods dominate (about 5 min each at 1089 orders); 25 min to 2 h per lens on a 4-thread
PC with the cache.

## First recipe run with the high-fidelity mode: 633 nm TiO2 D 10 / f 20 um (second independent check)

The recipe `Reçete_01_-_TiO2_633nm_D10_f20` (577 pillars, NA 0.25) was rerun with `high_fidelity.enabled = true`
(k = 2, Mc = 2, u = 16; 215 supercell solves, 13246 s on the 4-thread PC). The prediction was
written down first; the 25-step FDTD record
(`validation/V2_lens_D10_f20_s25_TiO2_Siefke_2026-12-18.json`, 10.46 FlexCredit) was run
afterwards, so this is a second check the method was not tuned on.

| | LPA | high fidelity | FDTD | LPA - FDTD | high fidelity - FDTD |
|---|---|---|---|---|---|
| Focus (um) | 16.327 | 16.176 | 15.923 | +2.5 % | +1.6 % |
| FWHM perp. to E (nm) | 1111 | 1096 | 1113 | -0.2 % | -1.5 % |
| FWHM par. to E (nm) | 1126 | 1154 | 1157 | -2.7 % | -0.3 % |
| Relative efficiency (S_z) | 0.936 | 0.904 | 0.889 | +0.047 | +0.015 |
| Rim power share | - | 3.3 % | 5.2 % | | |

Both models meet the V2 acceptance on this lens (focus within 3 %, FWHM within 5 %); the LPA only
just. The high-fidelity mode is closer on focus and efficiency and cuts the efficiency error to a
third; against the FDTD near field propagated with the same propagator (16.043 um) its focus differs
by +0.8 %. As on the other lenses it gives less power to the rim than FDTD (3.3 against 5.2 %).
The FDTD FWHM is read in the monitor plane at the LPA focus (16.327 um), 0.4 um past the FDTD focus.

## Model term of the high-fidelity mode and the rule for the trust level (draft)

`validation/neighbour_correction.json` holds the prediction of the mode for every V2 lens (the
values in the tables above) and `budget.hf_model_term(vdir, NA)` turns them into the largest
deviation from FDTD, with the same NA rule as the LPA model term: a lens counts when its NA is
at least the recipe's. On all eight lenses: focus 2.0 %, FWHM 2.5 % / 3.3 % (perpendicular /
parallel), relative efficiency 0.080; the LPA on the same lenses 4.0 %, 6.5 % / 8.6 %, 0.157.
The recipe report quotes these numbers under the high-fidelity table.

Proposed rule before the mode may replace the LPA term in the error budget (not implemented):

1. k = 3 agrees with k = 2 within 0.5 % in focus on at least one lens (convergence in k).
2. At least two independent records (run after the method was fixed) at an NA at least the
   recipe's, on the recipe's platform or on two platforms.
3. The rim power share is within a factor 1.5 of FDTD on those lenses, or its effect on the focus
   is bounded separately.

Status (2026-12-19): 2 holds for TiO2 recipes with NA <= 0.245 (the D 10 / f 20 and D 10 / f 10
lenses) and for recipes up to NA 0.45 on two platforms (TiO2 and a-Si D 10 / f 10); 1 is not met (next section); 3 holds inside the aperture but not above the film outside it
(section after next).

## Convergence in k: not reached at k = 2 (lens cells)

A full k = 3 run of the D 6 / f 6 lens was stopped after 1.5 h on the 4-thread PC without a
single finished rim neighbourhood (7 x 7 cells, 35 x 35 orders in a PML frame); with 88
neighbourhoods it would take days. `examples/41_oda_k_convergence.py` checks the lens cells
instead: the corrected ratio t_super / t_uniform of single cells (periodic frame, no film,
Mc = 2) at k = 1, 2, 3, six distinct cells of the TiO2 D 6 / f 6 lens:

| Cell (from the centre) | r (um) | k = 1 | k = 2 | k = 3 | \|r2 - r1\| | \|r3 - r2\| |
|---|---|---|---|---|---|---|
| (0, 0) | 0.00 | 1.046 + 0.039i | 1.012 - 0.019i | 1.038 + 0.031i | 0.067 | 0.056 |
| (2, 0) | 0.75 | 1.055 + 0.065i | 1.114 + 0.037i | 1.018 - 0.072i | 0.065 | 0.146 |
| (2, 2) | 1.06 | 1.037 + 0.107i | 1.000 + 0.083i | 1.134 + 0.113i | 0.044 | 0.138 |
| (3, 0) | 1.13 | 1.001 + 0.094i | 1.094 + 0.385i | 1.174 + 0.126i | 0.305 | 0.271 |
| (4, 0) | 1.50 | 0.864 + 0.171i | 0.592 + 0.405i | 0.522 + 0.346i | 0.359 | 0.091 |
| (3, 3) | 1.59 | 0.844 + 0.095i | 0.844 + 0.107i | 0.638 + 0.070i | 0.012 | 0.210 |

The step from k = 2 to k = 3 is as large as the step from k = 1 to k = 2 (larger on three of six
cells): the per-cell correction has not converged in k. The agreement with FDTD on eight lenses
is therefore empirical - per-cell errors that partly average out in the focus - and not a
converged result. Consequences: the mode stays out of the trust level and the budget; a converged
correction needs either much cheaper solves (roadmap phase 2) or a formulation without the
artificial period of the supercell.

## Where the rim power goes

FDTD near field at z = 0.05 um against the high-fidelity sub-cell field, as a share of the power
in the plane (scripts in `workspace/pml_runs/`, they need the FDTD data files, which are not in
the repository):

| Lens | over the lens cells, FDTD / model | open rim inside the aperture | above the film outside the aperture |
|---|---|---|---|
| TiO2 D 6 / f 6 | 0.952 / 0.951 | 0.020 / 0.028 | 0.028 / 0.020 |
| Si3N4 D 6 / f 6 | 0.946 / 0.972 | 0.021 / 0.017 | 0.033 / 0.010 |
| a-Si D 6 / f 6 | 0.907 / 0.941 | 0.046 / 0.036 | 0.047 / 0.022 |
| Si3N4 D 6 / f 12 | 0.953 / 0.970 | 0.022 / 0.018 | 0.026 / 0.012 |
| a-Si D 6 / f 12 | 0.904 / 0.940 | 0.050 / 0.042 | 0.046 / 0.017 |
| TiO2 D 10 / f 10 | 0.952 / 0.958 | 0.025 / 0.029 | 0.023 / 0.013 |

Inside the aperture the model's rim power is within a factor 1.4 of FDTD (0.8 to 1.4). The
deficit is above the opaque film outside the aperture: FDTD has 2.3 to 4.7 %, the model 1.0 to
2.2 %, because its sub-cell grid ends about one cell beyond the aperture (the FDTD monitor
extends 1 um beyond the lens). That light is not negligible for the focus: propagating the FDTD
near field with and without it moves the focus by +0.003 to +0.12 um on the TiO2 and Si3N4
lenses and by -0.17 um on both a-Si lenses (up to 3.7 %). A run with the rim widened by
`rim_margin = 0.75` um (two more rings of cells over the film) on the Si3N4 D 6 / f 6 lens is in
progress.

## Third independent check: 940 nm a-Si D 10 / f 10 (prediction committed before the FDTD run)

The high-fidelity prediction (`validation/hf_predictions/aSi_Pierce_940_D10_f10_2026-12-18.json`,
commit 851705e, k = 2, Mc = 2, 248 supercell solves) was committed and pushed before the FDTD run
started (record `validation/V2_lens_D10_f10_s25_aSi_Pierce_2026-12-19.json`, 25 steps per
wavelength, 4.27 FlexCredit billed). 665 pillars, NA 0.45.

| | LPA | high fidelity | FDTD | LPA - FDTD | high fidelity - FDTD |
|---|---|---|---|---|---|
| Focus (um) | 8.775 | 8.836 | 8.666 | +1.3 % | +2.0 % |
| FWHM perp. to E (nm) | 956 | 912 | 923 | +3.6 % | -1.2 % |
| FWHM par. to E (nm) | 1003 | 991 | 997 | +0.6 % | -0.6 % |
| Relative efficiency (S_z) | 0.924 | 0.904 | 0.882 | +0.042 | +0.022 |
| Rim power share | - | 2.6 % | 3.7 % | | |

Both pass V2. The high-fidelity mode halves the efficiency error and is closer on the FWHM, but
on this lens its focus is further from FDTD than the LPA's (+2.0 against +1.3 %; against the FDTD
near field propagated with the same propagator, 8.727 um: +1.2 against +0.6 %). It is the first
lens where the mode does not improve the focus. With eight lenses the largest deviations are
unchanged (focus 2.0 %, FWHM 2.5 / 3.3 %, efficiency 0.080); the mean focus deviation is +0.7 %.
Unlike the D 6 a-Si lenses (focus -3.1 % and FWHM -6.4 %), the LPA passes on this larger lens.

## Speed and accuracy: measurements and literature (2026-12-19)

### Where the time goes

One supercell, profiled on the 2-core cloud machine (k = 2, Mc = 2, with the aperture film):

| Part | periodic frame (35 s) | PML frame (377 s) |
|---|---|---|
| eigenproblems of the patterned layers | 8 s | 42 s |
| eigenproblems of the homogeneous media (cached after the first call) | - | 93 s |
| S-matrix star products | 11 s | 79 s |
| other linear solves | 10 s | 75 s |
| layer S-matrices | 9 s | 68 s |

The rim (PML) supercells dominate: on the a-Si D 10 lens 29 of 248 solves took about half the time.

### Done

* Transmission-only cascade (`redheffer.transmit_cascade`): the neighbour correction never needs
  the reflection, so only the S22 blocks and the transmitted vector are carried through the
  chain. Same results within 1e-9; 24-27 % less time per periodic or PML supercell.
* Parallel supercell solves by default (min(3, cores - 1, free GB / 2.5)) and one persistent solve
  cache for all recipes, jobs and resumed runs, which now also keeps the inputs of every solve.
  Measured on 2 cores: four periodic k = 2 supercells in 70 s serial (BLAS on both cores) and 36 s
  with two workers (one BLAS thread each), 1.95 times faster. For the large rim (PML) supercells
  on the 4-thread PC a clean measurement is still missing; each holds about 2.4 GB, which is why
  the worker count is capped by the free memory.

### Convergence per cell: neither orders, nor the frame, nor k = 3 settle it

Corrected ratio t_super / t_uniform of three lens cells of the TiO2 D 6 / f 6 lens
(`workspace/pml_runs/mc_probe.py`, `pml_probe.py`, `examples/41_oda_k_convergence.py`):

| Cell | frame | k = 1 | k = 2 | k = 3 |
|---|---|---|---|---|
| (2, 0) | periodic, Mc 2 | 1.055+0.065i | 1.114+0.037i | 1.018-0.072i |
| | periodic, Mc 3 / 4 | 1.053+0.060i / 1.055+0.064i | 1.125+0.015i / 1.130+0.014i | - |
| | PML, Mc 2 | 1.113+0.134i | 1.013-0.026i | - |
| (3, 0) | periodic, Mc 2 | 1.001+0.094i | 1.094+0.385i | 1.174+0.126i |
| | periodic, Mc 3 / 4 | 1.005+0.096i / 1.000+0.095i | 1.146+0.380i / 1.163+0.371i | 1.169+0.130i (Mc 3) |
| | PML, Mc 2 | 0.998+0.207i | 1.126+0.111i | 1.255+0.162i |
| (4, 0) | periodic, Mc 2 | 0.864+0.171i | 0.592+0.405i | 0.522+0.346i |
| | periodic, Mc 3 / 4 | 0.875+0.143i / 0.876+0.132i | 0.652+0.426i / 0.689+0.419i | - |
| | PML, Mc 2 | 0.587+0.212i | 0.562+0.257i | 0.643+0.321i |

* Orders per cell (Mc) are not the cause: at fixed k they move the ratio by 0.01-0.07 (0.1 on
  the small pillars of cell (4, 0)), the step in k is 0.1-0.36 and stays at Mc = 3.
* The periodic frame oscillates in k: its periodic images interfere with the central cell, and
  moving them changes the interference.
* The PML frame of Lin and Johnson - the cell and its neighbours surrounded by absorbers, only the
  central cell kept ([Opt. Express 27, 32445 (2019)](https://arxiv.org/pdf/1906.05376)) - removes
  the images but does not converge by k = 3 either (steps 0.05-0.19), and at k = 3 the two frames
  still differ by 0.08-0.12.
* The absorber is itself a parameter. On two rim cells (k = 1): with our quadratic complex
  stretch the ratio moves by 0.03-0.04 between strengths 1.5 and 12, and by 0.014-0.017 from one
  to two PML cells. A Hugonin-Lalanne type transform - a real stretch to infinity (tan map, 1/s =
  cos^2(pi t / 2)) times a complex factor 1 / (1 + i gamma) - moves it by 0.010-0.022 between
  gamma 0.5 and 2 and by 0.012-0.015 from one to two cells; at two cells the two profiles agree
  within 0.009-0.014 ([JOSA A 22, 1844 (2005)](https://hal-iogs.archives-ouvertes.fr/hal-00869730);
  `workspace/pml_runs` scripts). So one PML cell leaves an absorber error of about 0.015 on the
  rim field either way; the nonlinear transform halves the dependence on the strength but does
  not remove the width error. Not adopted: changing the profile changes every rim result, and the
  eight validated lenses would have to be recomputed.

So the per-cell correction needs domains well beyond 7 x 7 cells (about 4 wavelengths) to
converge, which is days per lens with this solver on a 4-thread PC. The agreement of the
high-fidelity prediction with FDTD on eight lenses is empirical, and it is measured as such: the
report quotes its spread against FDTD.

### A learned coupling model: first test on the cached solves

The solve cache now keeps inputs (and `examples/42_oda_cache_inputs.py` added them for 929 older
results). From it, periodic lens-cell neighbourhoods without film (k = 2): 41 at 532 nm, 224 at
633 nm, 148 at 940 nm. Predicting the corrected ratio from the 5 x 5 pillar sizes, 5-fold random
cross-validation (optimistic: neighbourhoods of one lens can fall on both sides):

| Wavelength | samples | correction size, median / 90 % | best model (extra trees), median / 90 % error |
|---|---|---|---|
| 532 nm | 41 | 0.061 / 0.136 | 0.033 / 0.052 (ridge, degree 2: 0.025 / 0.047) |
| 633 nm | 224 | 0.088 / 0.272 | 0.046 / 0.110 |
| 940 nm | 148 | 0.152 / 0.299 | 0.096 / 0.201 |

A few hundred solves already predict about half of the correction. That is the route to lenses
too large for supercells (published versions: [An et al., arXiv 2102.01761](https://arxiv.org/pdf/2102.01761);
60 % less LPA error against FDTD with a DNN, [MERL TR2021-140](https://merl.com/publications/docs/TR2021-140.pdf);
physics-informed networks with overlapping boundaries,
[Zhelyeznyakov et al. 2023](https://www.nature.com/articles/s44172-023-00107-x)), but it needs
thousands of solves per platform and a test on whole lenses against FDTD before it can be used.
A different solver altogether - a GPU T-matrix method with exact interactions for 600 x 600
wavelength surfaces ([Skarda et al., npj Comput. Mater. 2022](https://www.nature.com/articles/s41524-022-00774-y)) -
is the other route and not an extension of this code.

### Next steps, in order of value

1. More independent FDTD records (1-4 FlexCredit each): the high-fidelity prediction's accuracy
   is empirical, so its spread against FDTD is what the report can stand on.
2. The rim above the film outside the aperture: a widened rim was tested (below); it fixes the
   efficiency but not the focus, at three to four times the cost.
3. Training data for a learned coupling model: about 1000 more k = 2 solves per platform
   (roughly 3 h each with three parallel solves), then a test on whole lenses.
4. A wider PML (two cells) or the nonlinear transform for the rim supercells, adopted only
   together with a recomputation of the eight validated lenses: the absorber error is about
   0.015 on the rim field, the width costs about 7 times per rim solve.

### Widened rim over the film (`rim_margin = 0.75` um), a-Si D 6 / f 6

Two more rings of rim cells over the film (437 cells in the job list, 147 solves,
16 010 s with two parallel solves on the 4-thread PC):

| | rim 1 cell (validated) | rim + 0.75 um | FDTD |
|---|---|---|---|
| Focus (um) | 4.436 (-2.0 %) | 4.410 (-2.6 %) | 4.528 |
| FWHM perp. / par. (nm) | 844 / 1045 | 826 / 1035 | 850 / 1012 |
| Relative efficiency | 0.824 (+0.035) | 0.796 (+0.007) | 0.789 |
| Rim power share | 5.9 % | 7.6 % | 9.3 % |

The wider rim brings the light over the film and the efficiency close to FDTD, but the focus
moves the wrong way (the FDTD near field says that light should lengthen the focus, here it
shortens it) and the perpendicular FWHM gets worse. Not adopted as the default: mixed effect at
three to four times the rim cost. It stays available as `rim_margin`.
