"""Non-periodic supercells: 2D RCWA with perfectly matched layers at the cell boundary.

A periodic supercell repeats whatever it contains; when it is larger than the wavelength, light
scattered by an edge inside it (the lens edge, the aperture film) is repeated coherently and its
diffraction orders interfere - an artefact for a structure that is not periodic. The aperiodic
Fourier modal method (P. Lalanne & E. Silberstein, Opt. Lett. 25, 1092 (2000); E. Silberstein,
P. Lalanne, J.-P. Hugonin & Q. Cao, JOSA A 18, 2865 (2001); J.-P. Hugonin & P. Lalanne, JOSA A 22,
1844 (2005)) removes it with a complex coordinate stretch near the cell boundary:

    d/dx -> (1 / s_x(x)) d/dx,   s_x = 1 + i a (d / w)^2 inside a layer of width w (d: depth into it)

in the optics convention exp(-i omega t) (absorbing for a > 0); s_y likewise. In Fourier space
K_x becomes [[1 / s_x]] K_x (a convolution matrix times the diagonal wave-vector matrix), so the
homogeneous regions are no longer diagonal and every region is solved as an eigenproblem.

`solve_pml` handles normal incidence (what the neighbour correction needs) and returns the
transmitted field at a height z above the structure, as Fourier coefficients and, on request,
sampled at given points and averaged over a given cell. Layers keep the Li factorization of the
periodic solver; inside the PML the structure should be invariant along the stretched direction
(e.g. plain background), otherwise the PML reflects a little.
"""
import numpy as np

from .convmat import convmat2d, convmat2d_li
from .layer import modes_from_ER, layer_smatrix
from .redheffer import transmit_cascade


def stretch_profile(N, L, w, a, profile="quadratic"):
    """1/s at the N raster points x_p = p L / N (FFT positions, as convmat2d assumes) of a period L
    with a PML of width w at both ends (the cell is centred at L/2 - L/(2N), like a raster of N
    pixel centres). Optics convention; returns 1/s.
    profile "quadratic": s = 1 + i a t^2 (t = depth into the PML / w).
    profile "tan": a real stretch of the PML to infinity (x' = w tan(pi t / 2) / (pi / 2)) times a
    complex factor, 1/s = cos^2(pi t / 2) / (1 + i a / 3), after Hugonin & Lalanne, JOSA A 22, 1844
    (2005); a = 3 gives the factor 1 + i. Less sensitive to the strength (docs/oda.md)."""
    x = (np.arange(N) + 0.5) * L / N                    # pixel centres, as the eps rasters
    d = np.maximum(np.maximum(w - x, x - (L - w)), 0.0) / w if w > 0 else np.zeros(N)
    if profile == "tan":
        return np.where(d > 0, np.cos(np.pi * d / 2) ** 2 / (1 + 1j * a / 3.0), 1.0).astype(complex)
    if profile != "quadratic":
        raise ValueError(f"unknown PML profile {profile!r}")
    s = 1.0 + 1j * a * d ** 2
    return 1.0 / s


_HCACHE = {}


def _homog_modes(er, KX, KY, P, key=None):
    """Modes of a homogeneous region; cached by `key` (the stretched K matrices are the same for
    every supercell of one size, so the gap and the half-space modes are solved once)."""
    if key is not None and (key, er) in _HCACHE:
        return _HCACHE[(key, er)]
    I = np.eye(P, dtype=complex)
    out = modes_from_ER(er * I, KX, KY)
    if key is not None:
        if len(_HCACHE) > 8:
            _HCACHE.clear()
        _HCACHE[(key, er)] = out
    return out


def solve_pml(lam0, er_ref, er_trn, Lx, Ly, layers, Mx, My, pml=(0.0, 0.0, 0.0), pol=(0., 1.), z=0.0,
              Nstretch=512, profile="quadratic"):
    """Normal incidence from the reference medium (below) through `layers` into the transmission
    medium. pml = (w_x, w_y, a): PML widths (um) at both ends of each direction and strength.
    Returns dict(orders=(mx, my), ex, ey (Fourier coefficients of the transmitted field at height
    z above the last layer, solver convention exp(+j omega t), same order layout and sign as
    solver2d), k0). With a = 0 the result equals the periodic solver."""
    er_ref = np.conj(complex(er_ref)); er_trn = np.conj(complex(er_trn))
    layers = [(np.conj(np.asarray(e, dtype=complex)), d) for e, d in layers]
    k0 = 2 * np.pi / lam0
    MX, MY = np.meshgrid(np.arange(-Mx, Mx + 1), np.arange(-My, My + 1), indexing="ij")
    MXf, MYf = MX.flatten(), MY.flatten()
    Px, Py = 2 * Mx + 1, 2 * My + 1; P = Px * Py
    kx = (-MXf * (lam0 / Lx)).astype(complex); ky = (-MYf * (lam0 / Ly)).astype(complex)
    wx, wy, a = pml
    # stretch (optics convention), then the solver convention: conjugate
    ix = np.conj(stretch_profile(Nstretch, Lx, wx, a, profile)); iy = np.conj(stretch_profile(Nstretch, Ly, wy, a, profile))
    Fx = convmat2d(np.tile(ix[:, None], (1, 2 * Py + 1)), Px, Py) if (wx > 0 and a) else np.eye(P, dtype=complex)
    Fy = convmat2d(np.tile(iy[None, :], (2 * Px + 1, 1)), Px, Py) if (wy > 0 and a) else np.eye(P, dtype=complex)
    KX = Fx * kx[None, :]; KY = Fy * ky[None, :]          # [[1/s]] @ diag(k)
    hkey = (lam0, Lx, Ly, Mx, My, tuple(pml), Nstretch, profile)
    Wg, Vg, _ = _homog_modes(1.0 + 0j, KX, KY, P, hkey)
    Sls = []
    for eps2d, d in layers:
        ER, ERx, ERy = convmat2d_li(np.asarray(eps2d, dtype=complex), Px, Py)
        W, V, lam = modes_from_ER(ER, KX, KY, ERx, ERy)
        Sls.append(layer_smatrix(W, V, lam, k0, d, Wg, Vg))
    n2 = 2 * P
    Wgi = np.linalg.inv(Wg); Vgi = np.linalg.inv(Vg)
    Wr, Vr, _ = _homog_modes(er_ref, KX, KY, P, hkey)
    A = Wgi @ Wr + Vgi @ Vr; B = Wgi @ Wr - Vgi @ Vr; Ai = np.linalg.inv(A)
    ref21_22 = (0.5 * (A - B @ Ai @ B), B @ Ai)          # S21, S22 of the incidence side
    Wt, Vt, lt = _homog_modes(er_trn, KX, KY, P, hkey)
    A = Wgi @ Wt + Vgi @ Vt; B = Wgi @ Wt - Vgi @ Vt; Ai = np.linalg.inv(A)
    trn11_21 = (B @ Ai, 2 * Ai)                          # S11, S21 of the exit side
    i0 = int(np.where((MXf == 0) & (MYf == 0))[0][0])
    esrc = np.zeros(n2, complex)
    esrc[i0] = pol[0]; esrc[P + i0] = pol[1]            # normal incidence: TM = x, TE = y
    csrc = np.linalg.solve(Wr, esrc)
    ct = transmit_cascade(ref21_22, Sls, trn11_21, csrc)  # only the transmitted field is needed
    et = Wt @ (np.exp(-lt * k0 * z) * ct)
    return {"orders": (MXf, MYf), "ex": et[:P], "ey": et[P:], "k0": k0, "Lx": Lx, "Ly": Ly}


def sample(res, xs, ys, comp="ey"):
    """Field on the grid xs x ys (raster coordinates: the FFT origin is the first pixel centre)."""
    mx, my = res["orders"]; c = res[comp]
    Ex = np.exp(1j * 2 * np.pi * np.outer(mx, xs) / res["Lx"]); Ey = np.exp(1j * 2 * np.pi * np.outer(my, ys) / res["Ly"])
    return np.einsum("m,mi,mj->ij", c, Ex, Ey)


def cell_average(res, x0, y0, L, comp="ey"):
    """Average of the field over the square cell [x0, x0 + L) x [y0, y0 + L) (raster coordinates)."""
    mx, my = res["orders"]; c = res[comp]
    def w(m, x0_, P):
        q = m * L / P
        return np.sinc(q) * np.exp(1j * 2 * np.pi * m * (x0_ + L / 2) / P)
    return complex(np.sum(c * w(mx, x0, res["Lx"]) * w(my, y0, res["Ly"])))
