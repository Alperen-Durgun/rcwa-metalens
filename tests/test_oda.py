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


def test_film_mask_geometry():
    F = oda._film_mask(0.0, 0.0, 3, L, 8, 0.5)
    x = (np.arange(24) // 8 - 1) * L + ((np.arange(24) % 8 + 0.5) / 8 - 0.5) * L
    X, Y = np.meshgrid(x, x, indexing="ij")
    assert np.array_equal(F, np.hypot(X, Y) >= 0.5)
    assert np.array_equal(F, F[::-1, :]) and np.array_equal(F, F.T)      # centred cell: symmetric


def test_film_far_outside_changes_nothing_and_film_inside_acts():
    from rcwa import design as dz
    d = dz.design_lens(LAM, 0.35, H, 1.4, 3.0, material="TiO2_t", n_sub=NS, sizes=dz.default_sizes(0.35, 8))
    kw = dict(k=1, Mc=1, N=N, n_jobs=1)
    a = oda.oda_field(d, **kw)
    b = oda.oda_field(d, aperture_radius=50.0, **kw)
    assert np.allclose(a["E0"], b["E0"], atol=1e-12)
    c = oda.oda_field(d, aperture_radius=d["D_lens"] / 2 + 0.35 / 2, **kw)
    edge = d["inside"] & (np.abs(c["E0"] - a["E0"]) > 1e-6)
    assert edge.any()


def test_film_dedup_matches_direct_solve():
    from rcwa import design as dz
    d = dz.design_lens(LAM, 0.35, H, 1.4, 3.0, material="TiO2_t", n_sub=NS, sizes=dz.default_sizes(0.35, 8))
    Lc = 0.35; R = d["D_lens"] / 2 + Lc / 2; lib = d["lib"]
    c = oda.oda_field(d, k=1, Mc=1, N=N, n_jobs=1, aperture_radius=R)
    S = np.where(d["inside"], d["size_map"], 0.0); Nc = S.shape[0]
    pad = np.zeros((Nc + 2, Nc + 2)); pad[1:-1, 1:-1] = S
    ci = (np.arange(Nc) - (Nc - 1) / 2) * Lc
    common = ("circle", Lc, N, complex(lib["n"]), float(lib["n_sub"]), 1.0, float(lib["H"]), LAM, 1, 0.0, "y", False)
    i0 = int(np.nonzero(d["inside"].any(axis=1))[0][0]); j0 = int(np.nonzero(d["inside"][i0])[0][0])
    for i, j in ((i0, j0), (Nc - 1 - i0, j0), (i0, Nc - 1 - j0)):       # an edge cell and two mirror images
        F = oda._film_mask(ci[i], ci[j], 3, Lc, N, R)
        sup = oda._super_job((pad[i:i + 3, j:j + 3],) + common + ((F, 0.1, -1000 + 100j),))[0]
        uni = oda._super_job((np.full((1, 1), S[i, j]),) + common)[0]
        assert abs(np.conj(sup / uni) * d["E0"][i, j] - c["E0_all_orders"][i, j]) < 1e-9


def test_rim_cells_leave_the_lens_cells_unchanged():
    from rcwa import design as dz
    d = dz.design_lens(LAM, 0.35, H, 1.4, 3.0, material="TiO2_t", n_sub=NS, sizes=dz.default_sizes(0.35, 8))
    R = d["D_lens"] / 2 + 0.35 / 2
    a = oda.oda_field(d, k=1, Mc=1, N=N, n_jobs=1, aperture_radius=R)
    b = oda.oda_field(d, k=1, Mc=1, N=N, n_jobs=1, aperture_radius=R, include_rim=True)
    assert b["pad"] == 1 and b["E0"].shape[0] == a["E0"].shape[0] + 2
    inner = b["E0"][1:-1, 1:-1]
    assert np.allclose(np.where(d["inside"], inner, 0), a["E0"], atol=1e-12)
    rim = b["cells"] & ~np.pad(d["inside"], 1)
    assert rim.any() and np.all(np.abs(b["E0"][rim]) > 0)


def test_subsampled_near_field_is_symmetric_and_averages_to_the_cell_field():
    from rcwa import design as dz
    d = dz.design_lens(LAM, 0.35, H, 1.4, 3.0, material="TiO2_t", n_sub=NS, sizes=dz.default_sizes(0.35, 8))
    S = d["size_map"] * d["inside"]
    assert np.allclose(S, S[::-1, :]) and np.allclose(S, S[:, ::-1])      # the test needs a symmetric lens
    R = d["D_lens"] / 2 + 0.35 / 2
    o = oda.oda_field(d, k=1, Mc=1, N=N, n_jobs=1, aperture_radius=R, include_rim=True, subsample=16, z=0.05)
    F = o["fine"]
    # deduplicated neighbourhoods are solved once and mirrored back: the field must keep the lens symmetry
    assert np.allclose(F, F[::-1, :], atol=1e-9 * np.abs(F).max()) and np.allclose(F, F[:, ::-1], atol=1e-9 * np.abs(F).max())
    Nc = o["E0"].shape[0]
    avg = F.reshape(Nc, 16, Nc, 16).mean(axis=(1, 3))
    m = o["cells"]
    assert np.max(np.abs(avg[m] - o["E0_all_orders"][m])) < 0.02 * np.abs(o["E0_all_orders"][m]).max()


def test_transmission_only_cascade_equals_full_solve():
    """solve_rcwa_2d(transmission_only=True) (redheffer.transmit_cascade) gives the same
    transmitted orders as the full S-matrix cascade, also with a two-layer (film) stack."""
    rng = np.random.default_rng(3)
    sizes = rng.uniform(0.08, 0.3, (3, 3))
    eps = np.empty((3 * N, 3 * N), complex)
    for i in range(3):
        for j in range(3):
            eps[i * N:(i + 1) * N, j * N:(j + 1) * N] = oda._raster("circle", sizes[i, j], L, N, NP, 1.0)
    film = eps.copy(); film[:N, :] = -1000 + 100j
    for layers in ([(eps, H)], [(film, 0.1), (eps, H - 0.1)]):
        a = solve_rcwa_2d(LAM, 0, 0, NS ** 2, 1.0, 3 * L, 3 * L, layers, 6, 6, pol=(0., 1.), symmetry=False)
        b = solve_rcwa_2d(LAM, 0, 0, NS ** 2, 1.0, 3 * L, 3 * L, layers, 6, 6, pol=(0., 1.), symmetry=False,
                          transmission_only=True)
        assert np.allclose(a["ty"], b["ty"], atol=1e-12) and np.allclose(a["tx"], b["tx"], atol=1e-12)
        assert b["transmission_only"] and "Rtot" not in b


def test_cache_keeps_the_inputs_beside_each_result(tmp_path, monkeypatch):
    """With $RCWA_ODA_CACHE every solved neighbourhood is stored with its job (training data for
    a learned coupling model); the stored job hashes to its result's file name."""
    import hashlib
    import os
    import pickle
    from rcwa import design as dz
    monkeypatch.setenv("RCWA_ODA_CACHE", str(tmp_path)); monkeypatch.setenv("RCWA_RUNS_DIR", str(tmp_path / "runs"))
    d = dz.design_lens(LAM, 0.35, H, 1.4, 3.0, material="TiO2_t", n_sub=NS, sizes=dz.default_sizes(0.35, 8))
    oda.oda_field(d, k=1, Mc=1, N=N, n_jobs=1)
    res = sorted(f for f in os.listdir(tmp_path) if f.endswith(".pkl") and not f.endswith(".job.pkl"))
    jobs = sorted(f for f in os.listdir(tmp_path) if f.endswith(".job.pkl"))
    assert res and len(jobs) == len(res)
    for f in jobs:
        job = pickle.load(open(tmp_path / f, "rb"))
        assert hashlib.sha256(pickle.dumps(oda._job_key(job))).hexdigest()[:32] + ".job.pkl" == f
