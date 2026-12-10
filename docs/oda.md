# Neighbour coupling: overlapping-domain correction (`rcwa/oda.py`) — experimental

**Status: diagnostic tool, not a model term.** The correction reproduces the cell-level phase
deviation that FDTD shows, and for 633 nm TiO2 its propagating-order variant is converged in the
neighbourhood size (k = 2 → 3). But the converged correction leaves the focus where the LPA puts
it, so neighbour coupling as captured here does not explain the focus error. It is therefore not
used by the recipe pipeline or the error budget, and the NA limit of the validated platforms is
unchanged.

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

## Results against the small-lens FDTD records (NA ≈ 0.45, D 6 µm, f 6 µm)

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

The fields have the normalisation of `d["E0"]` and can replace it in `design.analyze_focus`.
