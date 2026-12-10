"""Overlapping-domain correction (rcwa/oda.py): cell-average bookkeeping checks.

Both checks are exact properties of a periodic supercell, independent of the truncation:
 * translation: the field averaged over the central cell of a cyclically rolled neighbourhood
   must equal the average over the corresponding (off-centre) cell of the original raster;
 * uniform: a supercell of identical cells must give the periodic single-cell value.
"""
import numpy as np

from rcwa import oda
from rcwa.solver2d import solve_rcwa_2d

L, N, H, LAM, NP, NS, MC = 0.375, 32, 0.6, 0.633, 2.4, 1.457, 2


def _solve(sizes):
    n = sizes.shape[0]
    eps = np.empty((n * N, n * N), complex)
    for i in range(n):
        for j in range(n):
            eps[i * N:(i + 1) * N, j * N:(j + 1) * N] = oda._raster("circle", sizes[i, j], L, N, NP, 1.0)
    M = n * MC + (n - 1) // 2
    return solve_rcwa_2d(LAM, 0, 0, NS ** 2, 1.0, n * L, n * L, [(eps, H)], M, M, pol=(0., 1.))


def _avg_block(r, ci, cj, n):
    mx, my = r["orders"]
    d = L / N
    xc, yc = (ci + 0.5) * L - d / 2, (cj + 0.5) * L - d / 2
    w = np.sinc(mx / n) * np.sinc(my / n) * np.exp(1j * 2 * np.pi * (mx * xc + my * yc) / (n * L))
    return complex(np.sum(r["ty"] * w))


def test_translation_consistency():
    sizes = np.array([[0.10, 0.20, 0.28], [0.15, 0.25, 0.12], [0.30, 0.0, 0.18]])
    r0 = _solve(sizes)
    for a, b in [(0, 0), (2, 1)]:
        rolled = np.roll(np.roll(sizes, 1 - a, 0), 1 - b, 1)
        central = oda._cell_average(_solve(rolled), 3 * L, 3, LAM, 1.0, 0.0, "y", N=N)
        assert abs(central - _avg_block(r0, a, b, 3)) < 1e-6


def test_uniform_supercell_equals_single_cell():
    for s in (0.12, 0.27):
        sup = oda._cell_average(_solve(np.full((3, 3), s)), 3 * L, 3, LAM, 1.0, 0.0, "y", N=N)
        single = oda._super_job((np.full((1, 1), s), "circle", L, N, NP, NS, 1.0, H, LAM, MC, 0.0, "y", False))[0]
        r1 = solve_rcwa_2d(LAM, 0, 0, NS ** 2, 1.0, L, L, [(oda._raster("circle", s, L, N, NP, 1.0), H)], MC, MC, pol=(0., 1.))
        assert abs(single - r1["ty"][r1["i0"]]) < 1e-9
        assert abs(sup / single - 1) < 1e-6
