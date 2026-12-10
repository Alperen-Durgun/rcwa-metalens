"""Overlapping-domain correction of the lens aperture field (roadmap: neighbour coupling).

EXPERIMENTAL - a diagnostic, not a model term: against the small-lens FDTD records it reproduces
the cell-level phase pattern, but the converged correction does not remove the focus error
(docs/oda.md).

The locally periodic approximation (LPA) gives every pillar the response it has in an infinite
array of identical pillars. Here each lens cell is instead solved in a (2k+1) x (2k+1) supercell
holding its real neighbours (overlapping domains in the sense of Lin & Johnson, Opt. Express 27,
15765 (2019); with RCWA the domain is periodic rather than PML-terminated, so the neighbourhood
repeats at a distance of 2k+1 cells). The field kept for the cell is the cell average of the
transmitted orders at a height z above the pillar tops: all orders (evanescent ones decayed to z)
or only the propagating ones (|k_t| < k0 n_exit); both are returned.

Supercell solves are expensive, so the supercell runs at a reduced order count Mc per cell
(supercell orders M = (2k+1) Mc + k) and enters as a ratio:

    E_oda = E_lpa(M) * E_super(real neighbours, Mc) / E_super(identical neighbours, Mc)

The denominator is the periodic single cell at the same truncation and the same raster (exact:
a uniform supercell couples only orders that are multiples of 2k+1), so the truncation error of
the supercell cancels to first order and the converged LPA value carries the rest. Cells outside
the lens and outside the grid are empty (no pillar). Neighbourhoods related by a mirror in x or
in y give the same cell average for x- or y-polarized light and are solved once.
"""
import numpy as np

from . import shapes
from .solver2d import solve_rcwa_2d
from .convention import to_physical
from .parallel import parallel_map


def _raster(shape, s, L, N, n_pillar, n_exit):
    if s <= 0:
        return np.full((N, N), n_exit ** 2, complex)
    return shapes.rasterize(shape, (float(s),) if np.ndim(s) == 0 else tuple(s), L, N, n_pillar=n_pillar, n_bg=n_exit)


def _cell_average(r, Lsup, n_cells, lam0, n_exit, z, pol, propagating_only=False, N=None):
    """Average over the central cell of the transmitted field at height z (all orders, the
    evanescent ones decayed to z; or only the propagating orders).

    Order m carries exp(+j 2 pi m x / Lsup) in raster coordinates (convmat: plain FFT, pixel p at
    x = p * dx), so the average over a cell of width Lsup / n_cells centred at xc is
    sinc(m / n_cells) * exp(+j 2 pi m xc / Lsup). The central cell's pillar is centred at
    xc = Lsup / 2 - dx / 2 (half a pixel, from the pixel-centred raster); without this phase
    factor the odd orders enter with the wrong sign (checked by a translation test: tests/test_oda.py)."""
    mx, my = r["orders"]
    t = np.asarray(r["ty"] if pol == "y" else r["tx"])
    k0 = 2 * np.pi / lam0
    kx = 2 * np.pi * mx / Lsup; ky = 2 * np.pi * my / Lsup
    kt2 = kx ** 2 + ky ** 2
    prop = kt2 < (k0 * n_exit) ** 2 if propagating_only else np.ones_like(kt2, bool)
    kz = np.sqrt((k0 * n_exit) ** 2 - kt2 + 0j)
    kz = np.where(np.imag(kz) < 0, -kz, kz)                    # decaying branch for evanescent orders
    dx = 0.0 if N is None else Lsup / (n_cells * N)
    xc = Lsup / 2 - dx / 2
    w = np.sinc(mx / n_cells) * np.sinc(my / n_cells) * np.exp(1j * 2 * np.pi * (mx + my) * xc / Lsup)
    # solver convention exp(+j w t): propagation exp(-j kz z), evanescent exp(-|Im kz| z)
    ph = np.exp(-1j * np.real(kz) * z - np.abs(np.imag(kz)) * z)
    return complex(np.sum(t[prop] * w[prop] * ph[prop]))


def _super_job(job):
    (sizes, shape, L, N, n_pillar, n_sub, n_exit, H, lam0, Mc, z, pol, prop_only) = job
    sizes = np.asarray(sizes, float); n = sizes.shape[0]; k = (n - 1) // 2
    eps = np.empty((n * N, n * N), complex)
    for i in range(n):
        for j in range(n):
            eps[i * N:(i + 1) * N, j * N:(j + 1) * N] = _raster(shape, sizes[i, j], L, N, n_pillar, n_exit)
    M = n * Mc + k
    p = (0.0, 1.0) if pol == "y" else (1.0, 0.0)
    r = solve_rcwa_2d(lam0, 0, 0, n_sub ** 2, n_exit ** 2, n * L, n * L, [(eps, H)], M, M, pol=p)
    return (_cell_average(r, n * L, n, lam0, n_exit, z, pol, False, N=N),
            _cell_average(r, n * L, n, lam0, n_exit, z, pol, True, N=N))


def _canonical(P):
    cands = [P, P[::-1, :], P[:, ::-1], P[::-1, ::-1]]
    keys = [tuple(np.round(c, 9).ravel()) for c in cands]
    return min(keys)


def oda_field(design, k=1, Mc=4, N=96, z=0.0, pol="y", propagating_only=False, n_jobs=None, log=None):
    """Overlapping-domain aperture field of a lens design (rcwa.design.design_lens output).
    Returns dict(E0 (cell field, physics convention, same normalisation as design["E0"]),
    ratio (E_super / E_uniform per cell), n_solves, settings)."""
    lib = design["lib"]
    L, H, lam0 = float(design["L"]), float(lib["H"]), float(design["lam0"])
    n_pillar = complex(lib["n"]); n_sub = float(lib["n_sub"]); n_exit = float(lib.get("n_bg", 1.0))
    shape = lib.get("shape", "circle")
    S = np.asarray(design["size_map"], float); ins = np.asarray(design["inside"], bool)
    Sz = np.where(ins, S, 0.0)
    Nc = S.shape[0]; n = 2 * k + 1
    pad = np.zeros((Nc + 2 * k, Nc + 2 * k)); pad[k:k + Nc, k:k + Nc] = Sz
    jobs, index, cell_key = [], {}, {}
    common = (shape, L, N, n_pillar, n_sub, n_exit, H, lam0, Mc, z, pol, bool(propagating_only))
    for i, j in zip(*np.nonzero(ins)):
        P = pad[i:i + n, j:j + n]
        key = _canonical(P)
        cell_key[(i, j)] = key
        if key not in index:
            index[key] = len(jobs); jobs.append((np.array(key).reshape(n, n),) + common)
    uniq_sizes = sorted({float(Sz[i, j]) for i, j in zip(*np.nonzero(ins))})
    ujobs = [(np.full((1, 1), s),) + common for s in uniq_sizes]      # periodic single cell = uniform supercell
    if log:
        log(f"ODA: {int(ins.sum())} cells, {len(jobs)} distinct {n}x{n} neighbourhoods, {len(ujobs)} sizes, Mc = {Mc}")
    from .design import resolve_jobs
    nj = min(resolve_jobs(n_jobs), max(1, len(jobs)))
    vals = parallel_map(_super_job, jobs + ujobs, n_jobs=nj)
    uni = dict(zip(uniq_sizes, [v[0] for v in vals[len(jobs):]]))
    # the uniform reference is its zeroth order alone either way (the other orders vanish or
    # carry sinc(integer) = 0 weight), so both variants share it
    out = {}
    for sel, name in ((0, "all"), (1, "prop")):
        ratio = np.ones_like(S, complex)
        for (i, j), key in cell_key.items():
            ratio[i, j] = vals[index[key]][sel] / uni[float(Sz[i, j])]
        ratio = np.conj(ratio)      # solver -> physics convention (a ratio: conj of the solver ratio)
        out[name] = (np.where(ins, np.asarray(design["E0"]) * ratio, 0.0), ratio)
    main = out["prop" if propagating_only else "all"]
    return {"E0": main[0], "ratio": main[1],
            "E0_all_orders": out["all"][0], "E0_propagating": out["prop"][0],
            "n_solves": len(jobs) + len(ujobs),
            "settings": {"k": k, "Mc": Mc, "N": N, "z": z, "pol": pol, "propagating_only": bool(propagating_only), "supercell_orders": n * Mc + k}}
