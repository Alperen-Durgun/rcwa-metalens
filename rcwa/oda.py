"""Overlapping-domain correction of the lens aperture field (roadmap: neighbour coupling).

EXPERIMENTAL - not a model term yet (docs/oda.md). With the aperture film (aperture_radius) the
corrected cell field matches the FDTD cell field of six small lenses (three out of sample) within
0.8 % in focus, where the LPA is off by 2.7-6.8 %; the light through the open rim around the cell
grid, which moves the full FDTD focus by up to 0.37 um, is not yet modelled reliably (include_rim
overshoots).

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
    """Cell average(s) (and samples) of one neighbourhood. With $RCWA_ODA_CACHE set, results are
    kept on disk under that folder (one file per job), so an interrupted run resumes."""
    import os
    cdir = os.environ.get("RCWA_ODA_CACHE")
    if cdir:
        import hashlib, pickle
        h = hashlib.sha256(pickle.dumps(_job_key(job))).hexdigest()[:32]
        fn = os.path.join(cdir, h + ".pkl")
        if os.path.exists(fn):
            with open(fn, "rb") as fh:
                return pickle.load(fh)
        out = _super_job_compute(job)
        os.makedirs(cdir, exist_ok=True)
        with open(fn + ".tmp", "wb") as fh:
            pickle.dump(out, fh)
        os.replace(fn + ".tmp", fn)
        try:                                  # the inputs beside the result: training data for a learned
            with open(os.path.join(cdir, h + ".job.pkl"), "wb") as fh:     # coupling model (docs/oda.md)
                pickle.dump(job, fh)
        except OSError:
            pass
        return out
    return _super_job_compute(job)


def _pml_spec(cells, strength, profile):
    """The PML part of a job; the quadratic profile keeps the two-field form of earlier runs, so
    their cached solves stay valid."""
    return (int(cells), float(strength)) if profile == "quadratic" else (int(cells), float(strength), str(profile))


def _tracked_job(arg):
    """_super_job plus a progress marker for the run registry (rcwa/runs.py)."""
    import time
    job, marker_dir, index, kind = arg
    t0 = time.time()
    out = _super_job(job)
    from .runs import mark
    mark(marker_dir, index, kind, time.time() - t0)
    return out


def _job_key(job):
    """Hashable, exact description of a job (arrays as bytes)."""
    out = []
    for x in job:
        if isinstance(x, np.ndarray):
            out.append((x.shape, str(x.dtype), x.tobytes()))
        elif isinstance(x, tuple):
            out.append(_job_key(x))
        else:
            out.append(repr(x))
    return tuple(out)


def _super_job_compute(job):
    (sizes, shape, L, N, n_pillar, n_sub, n_exit, H, lam0, Mc, z, pol, prop_only) = job[:13]
    film = job[13] if len(job) > 13 else None          # None or (mask (nN x nN), thickness, eps)
    u = int(job[14]) if len(job) > 14 and job[14] else 0   # > 0: also return u x u samples of the central cell
    pml = job[15] if len(job) > 15 else None           # None or (cells, strength[, profile]): non-periodic supercell
    sizes = np.asarray(sizes, float); n = sizes.shape[0]; k = (n - 1) // 2
    eps = np.empty((n * N, n * N), complex)
    for i in range(n):
        for j in range(n):
            eps[i * N:(i + 1) * N, j * N:(j + 1) * N] = _raster(shape, sizes[i, j], L, N, n_pillar, n_exit)
    if film is not None and np.any(film[0]):
        mask, t_f, eps_f = film                        # opaque film in the bottom t_f of the pillar layer
        layers = [(np.where(mask, eps_f, eps), t_f), (eps, H - t_f)]
    else:
        layers = [(eps, H)]
    M = int(round(n * Mc)) + k
    p = (0.0, 1.0) if pol == "y" else (1.0, 0.0)
    if pml:
        from . import pml2d
        r = pml2d.solve_pml(lam0, n_sub ** 2, n_exit ** 2, n * L, n * L, layers, M, M,
                            pml=(pml[0] * L, pml[0] * L, pml[1]), pol=p, z=z,
                            profile=pml[2] if len(pml) > 2 else "quadratic")
        comp = "ey" if pol == "y" else "ex"; dx = L / N; x0 = k * L - dx / 2
        a = pml2d.cell_average(r, x0, x0, L, comp)
        if not u:
            return (a, a)
        xs = x0 + (np.arange(u) + 0.5) * L / u
        return (a, a, pml2d.sample(r, xs, xs, comp))
    r = solve_rcwa_2d(lam0, 0, 0, n_sub ** 2, n_exit ** 2, n * L, n * L, layers, M, M, pol=p, transmission_only=True)
    avg = (_cell_average(r, n * L, n, lam0, n_exit, z, pol, False, N=N),
           _cell_average(r, n * L, n, lam0, n_exit, z, pol, True, N=N))
    return avg + (_cell_samples(r, n * L, n, lam0, n_exit, z, pol, N, u),) if u else avg


def _cell_samples(r, Lsup, n_cells, lam0, n_exit, z, pol, N, u):
    """Transmitted field (solver convention, all orders, evanescent ones decayed to z) at u x u
    points of the central cell, at the centres of a u x u grid over the cell. Raster coordinates
    as in _cell_average: the central cell spans [k L - dx/2, (k+1) L - dx/2)."""
    mx, my = r["orders"]
    t = np.asarray(r["ty"] if pol == "y" else r["tx"])
    k0 = 2 * np.pi / lam0; kx = 2 * np.pi * mx / Lsup; ky = 2 * np.pi * my / Lsup
    kz = np.sqrt((k0 * n_exit) ** 2 - kx ** 2 - ky ** 2 + 0j)
    kz = np.where(np.imag(kz) < 0, -kz, kz)
    a = t * np.exp(-1j * np.real(kz) * z - np.abs(np.imag(kz)) * z)
    L = Lsup / n_cells; k = (n_cells - 1) // 2; dx = L / N
    xs = k * L - dx / 2 + (np.arange(u) + 0.5) * L / u
    Ex = np.exp(1j * 2 * np.pi * np.outer(mx, xs) / Lsup); Ey = np.exp(1j * 2 * np.pi * np.outer(my, xs) / Lsup)
    return np.einsum("m,mi,mj->ij", a, Ex, Ey)


def _film_mask(xc, yc, n, L, N, R):
    """Film raster of the supercell around the cell centred at (xc, yc): True where r >= R."""
    k = (n - 1) // 2
    off = (np.arange(n * N) // N - k) * L + ((np.arange(n * N) % N + 0.5) / N - 0.5) * L
    X, Y = np.meshgrid(xc + off, yc + off, indexing="ij")
    return np.hypot(X, Y) >= R


def _canonical(P):
    cands = [P, P[::-1, :], P[:, ::-1], P[::-1, ::-1]]
    keys = [tuple(np.round(c, 9).ravel()) for c in cands]
    return min(keys)


def oda_field(design, k=1, Mc=4, N=96, z=0.0, pol="y", propagating_only=False, n_jobs=None, log=None,
              aperture_radius=None, film_thickness=0.1, film_eps=-1000 + 100j, include_rim=False,
              subsample=0, rim_margin=0.0, pml_cells=0, pml_strength=3.0, pml_scope="rim", run_label=None,
              pml_profile="quadratic"):
    """Overlapping-domain aperture field of a lens design (rcwa.design.design_lens output).
    Returns dict(E0 (cell field, physics convention, same normalisation as design["E0"]),
    ratio (E_super / E_uniform per cell), n_solves, settings).

    aperture_radius: if given (um, from the lens centre), an opaque film of film_thickness at the
    bottom of the pillar layer covers r >= aperture_radius in every supercell (the aperture of
    the V2 FDTD records: radius D/2 + L/2, 0.1 um PEC). The film is a good conductor of
    permittivity film_eps (RCWA cannot hold a PEC; check the sensitivity to film_eps). The
    uniform reference has no film, so the ratio carries the film's effect.

    include_rim (needs aperture_radius): also return the field of the empty cells outside the
    lens whose square meets the aperture opening (the open rim between the square cell grid and
    the circular aperture), each solved with its real neighbours and the film; their reference
    is the bare substrate (an empty periodic cell). The returned arrays then have one extra cell
    on every side (out["pad"] = 1) and out["cells"] marks every cell with a field.

    subsample = u > 0: also return out["fine"], the near field at height z sampled u x u times
    per cell (all orders; physics convention; cells mirrored back from their deduplicated
    neighbourhood), normalised per cell like E0 (design t of the cell / uniform supercell), and
    out["fine_dx"] = L / u. rim_margin (um) extends the rim to the cells over the film within that
    distance of the opening: light scattered at the lens edge reaches the plane z above the film.

    pml_cells = w > 0: non-periodic supercells (rcwa/pml2d.py). Every neighbourhood, and the
    uniform reference patch of (2k+1)^2 identical cells, is surrounded by w empty cells (film
    continued where it applies) that hold a perfectly matched layer of strength pml_strength, so
    the neighbourhood is not repeated; the "propagating" variant then equals the all-orders one.
    pml_profile: "quadratic" (default, the validated runs) or "tan" (real stretch to infinity times a
    complex factor, after Hugonin & Lalanne 2005; pml2d.stretch_profile).
    pml_scope: which cells get the non-periodic frame - "rim" (default: the rim cells outside the
    lens, whose light comes from the edge scattering a periodic frame repeats; the lens cells keep
    the periodic supercell, converged there), "edge" (every cell whose padded window reaches the
    aperture film) or "all". "rim" matched FDTD best (docs/oda.md). Unlike the cell average it keeps the field's variation within a cell,
    which matters at the aperture edge; propagate it with design.FocalField(fine, L / u, ..., u=1)
    and add z to the focal distance."""
    lib = design["lib"]
    L, H, lam0 = float(design["L"]), float(lib["H"]), float(design["lam0"])
    n_pillar = complex(lib["n"]); n_sub = float(lib["n_sub"]); n_exit = float(lib.get("n_bg", 1.0))
    shape = lib.get("shape", "circle")
    S = np.asarray(design["size_map"], float); ins = np.asarray(design["inside"], bool)
    E0d = np.asarray(design["E0"], complex)
    gp = (1 + int(np.ceil(rim_margin / L))) if include_rim else 0
    if include_rim and aperture_radius is None:
        raise ValueError("include_rim needs aperture_radius")
    if gp:
        S = np.pad(S, gp); ins = np.pad(ins, gp); E0d = np.pad(E0d, gp)
    Sz = np.where(ins, S, 0.0)
    Nc = S.shape[0]; n = 2 * k + 1
    ci = (np.arange(Nc) - (Nc - 1) / 2) * L
    cells = ins.copy()
    if include_rim:
        from .design import _atom_t
        from .convention import to_physical as _phys
        XC, YC = np.meshgrid(ci, ci, indexing="ij")
        near = np.hypot(np.maximum(np.abs(XC) - L / 2, 0), np.maximum(np.abs(YC) - L / 2, 0)) < float(aperture_radius) + rim_margin
        rim = near & ~ins
        t_empty = _phys(_atom_t((lam0, L, H, shape, 0.0, 64, n_pillar, n_exit, n_sub, int(lib["M"]))))
        E0d = np.where(rim, t_empty, E0d); cells = ins | rim
    pad = np.zeros((Nc + 2 * k, Nc + 2 * k)); pad[k:k + Nc, k:k + Nc] = Sz
    jobs, index, cell_key = [], {}, {}
    common = (shape, L, N, n_pillar, n_sub, n_exit, H, lam0, Mc, z, pol, bool(propagating_only))
    film_eps = complex(film_eps)
    flips = (lambda A: A, lambda A: A[::-1, :], lambda A: A[:, ::-1], lambda A: A[::-1, ::-1])
    cell_op, cell_mode = {}, {}
    for i, j in zip(*np.nonzero(cells)):
        P0 = pad[i:i + n, j:j + n]
        mode = "per"
        if pml_cells:
            Pp = np.pad(P0, pml_cells)
            Fp = None if aperture_radius is None else _film_mask(ci[i], ci[j], Pp.shape[0], L, N, float(aperture_radius))
            if (pml_scope == "all" or (pml_scope == "edge" and Fp is not None and Fp.any())
                    or (pml_scope == "rim" and not ins[i, j])):
                mode = "pml"
        P = Pp if mode == "pml" else P0
        F = None if aperture_radius is None else (Fp if mode == "pml" else _film_mask(ci[i], ci[j], n, L, N, float(aperture_radius)))
        if F is not None and not F.any():
            F = None
        cands = []
        for op, fl in enumerate(flips):
            key = (mode,) + tuple(np.round(fl(P), 9).ravel())
            if F is not None:                           # mirror P and its film raster together
                key = key + (np.packbits(fl(F)).tobytes(),)
            cands.append((key, op))
        key, op = min(cands, key=lambda c: c[0])
        cell_key[(i, j)] = key; cell_op[(i, j)] = op; cell_mode[(i, j)] = mode
        if key not in index:
            index[key] = len(jobs)
            film = None if F is None else (flips[op](F).copy(), float(film_thickness), film_eps)
            if mode == "pml":
                extra = (film, int(subsample), _pml_spec(pml_cells, pml_strength, pml_profile))
            else:
                extra = ((film,) if film is not None else ()) if not subsample else (film, int(subsample))
            jobs.append((flips[op](P).copy(),) + common + extra)
    uniq = sorted({(cell_mode[c], float(Sz[c])) for c in cell_key})
    ujobs = []
    for mode, sz in uniq:
        if mode == "pml":   # the uniform reference: a (2k+1)^2 patch of the size, in the same PML frame
            ujobs.append((np.pad(np.full((n, n), sz), pml_cells),) + common + (None, 0, _pml_spec(pml_cells, pml_strength, pml_profile)))
        else:
            ujobs.append((np.full((1, 1), sz),) + common)          # periodic single cell = uniform supercell
    if log:
        npml = sum(m == "pml" for m in cell_mode.values())
        log(f"ODA: {int(cells.sum())} cells ({int((cells & ~ins).sum())} rim, {npml} non-periodic), {len(jobs)} distinct "
            f"{n}x{n} neighbourhoods, {len(ujobs)} references, Mc = {Mc}")
    from .design import resolve_jobs
    nj = min(resolve_jobs(n_jobs), max(1, len(jobs)))
    from . import runs as _runs                 # live progress for `rcwa-metalens monitor`
    kinds = [("PML" if len(j) > 15 and j[15] else "periodic") + (" ref" if i >= len(jobs) else "")
             for i, j in enumerate(jobs + ujobs)]
    counts = {}
    for kk in kinds:
        counts[kk] = counts.get(kk, 0) + 1
    run = _runs.Run("high-fidelity", run_label or f"neighbour correction k = {k}, {int(cells.sum())} cells",
                    total=len(kinds), kinds=counts, workers=nj)
    try:
        vals = parallel_map(_tracked_job, [(j, run.marker_dir, i, kk) for i, (j, kk) in enumerate(zip(jobs + ujobs, kinds))],
                            n_jobs=nj)
    finally:
        run.close()
    uni_m = dict(zip(uniq, [v[0] for v in vals[len(jobs):]]))
    uni = {c: uni_m[(cell_mode[c], float(Sz[c]))] for c in cell_key}
    # the uniform reference is its zeroth order alone either way (the other orders vanish or
    # carry sinc(integer) = 0 weight), so both variants share it
    out = {}
    for sel, name in ((0, "all"), (1, "prop")):
        ratio = np.ones_like(S, complex)
        for (i, j), key in cell_key.items():
            ratio[i, j] = vals[index[key]][sel] / uni[(i, j)]
        ratio = np.conj(ratio)      # solver -> physics convention (a ratio: conj of the solver ratio)
        out[name] = (np.where(cells, E0d * ratio, 0.0), ratio)
    fine = None
    if subsample:
        u = int(subsample); fine = np.zeros((Nc * u, Nc * u), complex)
        for (i, j), key in cell_key.items():
            smp = flips[cell_op[(i, j)]](vals[index[key]][2])      # undo the mirror of the representative
            fine[i * u:(i + 1) * u, j * u:(j + 1) * u] = E0d[i, j] * np.conj(smp / uni[(i, j)])
    main = out["prop" if propagating_only else "all"]
    return {"E0": main[0], "ratio": main[1],
            "E0_all_orders": out["all"][0], "E0_propagating": out["prop"][0],
            "n_solves": len(jobs) + len(ujobs), "cells": cells, "pad": gp,
            "fine": fine, "fine_dx": (L / int(subsample)) if subsample else None,
            "settings": {"k": k, "Mc": Mc, "N": N, "z": z, "pol": pol, "aperture_radius": aperture_radius, "film_thickness": film_thickness, "film_eps": [film_eps.real, film_eps.imag], "propagating_only": bool(propagating_only), "supercell_orders": n * Mc + k}}
