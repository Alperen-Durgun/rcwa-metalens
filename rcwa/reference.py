"""Reference catalogue: published or analytic results that the code must reproduce.

Every case names its source (an exact formula from the textbook theory, or a converged value
published in a peer-reviewed paper, cited with DOI and table), the parameters, the quantity
compared, the reference value and the tolerance, and why that tolerance. The catalogue is run
by tests/test_reference_catalog.py (every case must pass) and by
examples/40_reference_catalog.py (writes the report docs/reference_catalog.md).

Order labels: the solvers number orders p with k_x = k_x,inc - p * lambda / period, i.e. the
physical order m (k_x = k_x,inc + m * lambda / period) is m = -p. Cases below state physical
orders. Permittivities use the optics convention eps = (n + i k)^2 (Im > 0: absorption); the
papers quoting nu = 0.22 - 6.71i use exp(+i omega t) and describe the same metal.
"""
import json
import time

import numpy as np

CASES = []


def case(cid, title, category, modules, source, params):
    def deco(fn):
        CASES.append({"id": cid, "title": title, "category": category, "modules": modules,
                      "source": source, "params": params, "run": fn})
        return fn
    return deco


def _check(name, value, ref, tol, why=""):
    return {"quantity": name, "value": float(value), "reference": float(ref), "tol": float(tol),
            "error": float(value - ref), "ok": bool(abs(value - ref) <= tol), "why": why}


def _lamellar(N, fill, eps_ridge, eps_groove=1.0):
    """One period sampled with N points, ridge of width fill centred in the period."""
    x = (np.arange(N) + 0.5) / N
    return np.where(np.abs(x - 0.5) < fill / 2, eps_ridge, eps_groove).astype(complex)


# --------------------------------------------------------------------------- thin films (exact)
@case("TF1", "Fresnel reflection, air / glass n = 1.5, 45 deg", "thin film (analytic)",
      ["solver.solve_rcwa_1d", "layer.homogeneous_modes"],
      "Fresnel equations (Born & Wolf, Principles of Optics, sec. 1.5.2) - exact",
      {"n1": 1.0, "n2": 1.5, "theta_deg": 45.0, "lam_um": 1.0})
def _tf1():
    from .solver import solve_rcwa_1d
    n2, th = 1.5, np.deg2rad(45.0)
    c1 = np.cos(th); c2 = np.sqrt(1 - (np.sin(th) / n2) ** 2)
    rs = (c1 - n2 * c2) / (c1 + n2 * c2); rp = (n2 * c1 - c2) / (n2 * c1 + c2)
    out = []
    for pol, nm, ref in (((0., 1.), "R_s", abs(rs) ** 2), ((1., 0.), "R_p", abs(rp) ** 2)):
        r = solve_rcwa_1d(1.0, 45.0, 1.0, n2 ** 2, 1.0, [(np.ones(8, complex), 0.0)], 3, pol=pol)
        out.append(_check(nm, r["R"][1], ref, 1e-10, "exact; no truncation"))
    return out


@case("TF2", "Fresnel reflection of a metal half-space (n = 0.22 + 6.71i), 30 deg", "thin film (analytic)",
      ["solver.solve_rcwa_1d", "layer.homogeneous_modes (lossy half-space branch)"],
      "Fresnel equations - exact; same metal as cases G1/G2",
      {"n_metal": "0.22+6.71i", "theta_deg": 30.0, "lam_um": 1.0})
def _tf2():
    from .solver import solve_rcwa_1d
    em = (0.22 + 6.71j) ** 2; n2 = np.sqrt(em); th = np.deg2rad(30.0)
    c1 = np.cos(th); c2 = np.sqrt(1 - (np.sin(th) / n2) ** 2)
    rs = (c1 - n2 * c2) / (c1 + n2 * c2); rp = (n2 * c1 - c2) / (n2 * c1 + c2)
    out = []
    for pol, nm, ref in (((0., 1.), "R_s", abs(rs) ** 2), ((1., 0.), "R_p", abs(rp) ** 2)):
        r = solve_rcwa_1d(1.0, 30.0, 1.0, em, 1.0, [(np.ones(8, complex), 0.0)], 3, pol=pol)
        out.append(_check(nm, r["R"][1], ref, 1e-10, "exact; no truncation"))
    return out


@case("TF3", "Quarter-wave antireflection layer n = sqrt(1.5) on n = 1.5, normal incidence",
      "thin film (analytic)", ["solver.solve_rcwa_1d"],
      "Thin-film interference, quarter-wave AR condition (Macleod, Thin-Film Optical Filters, ch. 3) - R = 0 exactly",
      {"n_sub": 1.5, "n_layer": "sqrt(1.5)", "thickness": "lam/(4 n_layer)", "lam_um": 0.633})
def _tf3():
    from .solver import solve_rcwa_1d
    nl = np.sqrt(1.5); lam = 0.633
    r = solve_rcwa_1d(lam, 0.0, 1.0, 1.5 ** 2, 1.0, [(np.full(8, nl ** 2, complex), lam / (4 * nl))], 3, pol=(0., 1.))
    return [_check("R", r["R"][1], 0.0, 1e-12, "exact")]


@case("TF4", "Fabry-Perot slab n = 2, d = 0.3 um, in air, 0.633 um, 20 deg (s)", "thin film (analytic)",
      ["solver.solve_rcwa_1d"], "Airy transmission function of a lossless slab (Born & Wolf sec. 7.6.1) - exact",
      {"n": 2.0, "d_um": 0.3, "lam_um": 0.633, "theta_deg": 20.0, "pol": "s"})
def _tf4():
    from .solver import solve_rcwa_1d
    n, d, lam, th = 2.0, 0.3, 0.633, np.deg2rad(20.0)
    ct = np.sqrt(1 - (np.sin(th) / n) ** 2); c1 = np.cos(th)
    r12 = (c1 - n * ct) / (c1 + n * ct); Rf = abs(r12) ** 2
    delta = 4 * np.pi * n * d * ct / lam
    T = (1 - Rf) ** 2 / ((1 - Rf) ** 2 + 4 * Rf * np.sin(delta / 2) ** 2)
    r = solve_rcwa_1d(lam, 20.0, 1.0, 1.0, 1.0, [(np.full(8, n ** 2, complex), d)], 3, pol=(0., 1.))
    return [_check("T", r["T"][1], T, 1e-10, "exact")]


@case("TF5", "Quarter-wave Bragg mirror (HL)^5, n_H = 2.3, n_L = 1.38, on glass 1.52", "thin film (analytic)",
      ["solver.solve_rcwa_1d (multilayer S-matrix)"],
      "Quarter-wave stack admittance Y = (n_H/n_L)^(2N) n_s, R = ((1-Y)/(1+Y))^2 (Macleod ch. 5) - exact",
      {"n_H": 2.3, "n_L": 1.38, "pairs": 5, "n_sub": 1.52, "lam_um": 0.633})
def _tf5():
    from .solver import solve_rcwa_1d
    nH, nL, ns, lam, N = 2.3, 1.38, 1.52, 0.633, 5
    layers = []
    for _ in range(N):
        layers += [(np.full(8, nH ** 2, complex), lam / (4 * nH)), (np.full(8, nL ** 2, complex), lam / (4 * nL))]
    r = solve_rcwa_1d(lam, 0.0, 1.0, ns ** 2, 1.0, layers, 3, pol=(0., 1.))
    Y = (nH / nL) ** (2 * N) * ns
    return [_check("R", r["R"][1], ((1 - Y) / (1 + Y)) ** 2, 1e-10, "exact")]


@case("TF6", "Fresnel reflection through the 2D solver, glass n = 1.5, theta 40 deg, azimuth 30 deg",
      "thin film (analytic)", ["solver2d.solve_rcwa_2d (conical incidence)", "layer.homogeneous_modes"],
      "Fresnel equations - exact; s and p defined by the plane of incidence at any azimuth",
      {"n2": 1.5, "theta_deg": 40.0, "phi_deg": 30.0, "lam_um": 1.0})
def _tf6():
    from .solver2d import solve_rcwa_2d
    n2, th = 1.5, np.deg2rad(40.0)
    c1 = np.cos(th); c2 = np.sqrt(1 - (np.sin(th) / n2) ** 2)
    rs = (c1 - n2 * c2) / (c1 + n2 * c2); rp = (n2 * c1 - c2) / (n2 * c1 + c2)
    out = []
    for pol, nm, ref in (((0., 1.), "R_s", abs(rs) ** 2), ((1., 0.), "R_p", abs(rp) ** 2)):
        r = solve_rcwa_2d(1.0, 40.0, 30.0, 1.0, n2 ** 2, 1.0, 1.0, [(np.ones((8, 8), complex), 0.0)], 1, 1, pol=pol)
        out.append(_check(nm, r["Rtot"], ref, 1e-10, "exact"))
    return out


# --------------------------------------------------------------------------- 1D gratings (published)
_GRANET = {"period_um": 1.0, "lam_um": 1.0, "depth_um": 1.0, "fill": 0.5, "theta_deg": 30.0,
           "cover": "air", "grooves": "air", "ridge_and_substrate": "metal n = 0.22 + 6.71i"}


@case("G1", "Metallic lamellar grating (Granet benchmark), TE: reflected order -1", "1D grating (published)",
      ["solver.solve_rcwa_1d", "layer.grating_modes", "layer.homogeneous_modes (metal substrate)"],
      "K. Edee, J. Opt. Soc. Am. A 28, 2006 (2011), doi:10.1364/JOSAA.28.002006, Tables 1-2: 0.73428 "
      "(PFMM and Gegenbauer modal method agree to 5 digits); G. Granet, JOSA A 16, 2510 (1999)", _GRANET)
def _g1():
    from .solver import solve_rcwa_1d
    em = (0.22 + 6.71j) ** 2
    r = solve_rcwa_1d(1.0, 30.0, 1.0, em, 1.0, [(_lamellar(2048, 0.5, em), 1.0)], 321, pol=(0., 1.))
    return [_check("R_-1 (TE)", r["R"][160 + 1], 0.73428, 2e-4, "P = 321 orders; TE converges to ~1e-5, reference has 5 digits")]


@case("G2", "Metallic lamellar grating (Granet benchmark), TM: reflected order 0", "1D grating (published)",
      ["solver.solve_rcwa_1d (Li inverse rule)", "layer.homogeneous_modes (metal substrate)"],
      "I. Semenikhin, M. Zanuccoli, arXiv:1502.02728 (2015): R0 = 0.848481678905 (extrapolated); "
      "K. Edee, JOSA A 28, 2006 (2011) Table 2: 0.84848-0.84849; G. Bao et al., adaptive FEM: 0.8484782", _GRANET)
def _g2():
    from .solver import solve_rcwa_1d
    em = (0.22 + 6.71j) ** 2
    r = solve_rcwa_1d(1.0, 30.0, 1.0, em, 1.0, [(_lamellar(2048, 0.5, em), 1.0)], 321, pol=(1., 0.))
    return [_check("R_0 (TM)", r["R"][160], 0.848481678905, 5e-4,
                   "P = 321 orders; TM converges as ~1/P for a metal at f = 0.5 (0.84824 at 321, 0.84785 at 161)")]


@case("G3", "Lossless-metal lamellar grating (n = 6.71i), TE order -1 and TM order 0", "1D grating (published)",
      ["solver.solve_rcwa_1d", "layer.homogeneous_modes (evanescent half-space)"],
      "K. Edee, JOSA A 28, 2006 (2011), doi:10.1364/JOSAA.28.002006, Table 3: TE R_-1 = 0.84899, TM R_0 = 0.89298",
      {**_GRANET, "ridge_and_substrate": "lossless metal n = 6.71i (eps = -45.02)"})
def _g3():
    from .solver import solve_rcwa_1d
    em = (6.71j) ** 2
    out = []
    r = solve_rcwa_1d(1.0, 30.0, 1.0, em, 1.0, [(_lamellar(2048, 0.5, em), 1.0)], 321, pol=(0., 1.))
    out.append(_check("R_-1 (TE)", r["R"][161], 0.84899, 2e-4, "P = 321"))
    r = solve_rcwa_1d(1.0, 30.0, 1.0, em, 1.0, [(_lamellar(2048, 0.5, em), 1.0)], 321, pol=(1., 0.))
    out.append(_check("R_0 (TM)", r["R"][160], 0.89298, 6e-4, "P = 321; TM oscillates by ~4e-4 with P"))
    out.append(_check("R + T (TM, lossless)", r["Rtot"] + r["Ttot"], 1.0, 1e-9, "energy conservation"))
    return out


@case("G4", "High-contrast dielectric grating n = 5, period 10 lam, fill 0.1, TE order 0", "1D grating (published)",
      ["solver.solve_rcwa_1d"],
      "K. Edee, JOSA A 28, 2006 (2011), Tables 5-6: R_0 (TE) = 0.3924-0.3925 (converged subsectional modal method)",
      {"period_um": 10.0, "lam_um": 1.0, "depth_um": 1.0, "fill": 0.1, "ridge_and_substrate": "n = 5",
       "cover": "air", "theta_deg": 10.0})
def _g4():
    from .solver import solve_rcwa_1d
    r = solve_rcwa_1d(1.0, 10.0, 1.0, 25.0, 10.0, [(_lamellar(10000, 0.1, 25.0), 1.0)], 641, pol=(0., 1.))
    return [_check("R_0 (TE)", r["R"][320], 0.39245, 5e-4, "P = 641; reference spread 0.3924-0.3925"),
            _check("R + T (lossless)", r["Rtot"] + r["Ttot"], 1.0, 1e-9,
                   "energy conservation; caught an ill-conditioned joint TE/TM eigensolve (CI, other BLAS)")]


@case("G5", "Dielectric lamellar grating n = 2.3 on n = 1.5, period 2 lam, TM transmitted order +1",
      "1D grating (published)", ["solver.solve_rcwa_1d (Li inverse rule)"],
      "I. Semenikhin, M. Zanuccoli, arXiv:1502.02728 (2015): T_1 = 0.510592363200",
      {"period_um": 2.0, "lam_um": 1.0, "depth_um": 1.0, "ridge_width": "0.234 period", "ridge": "n = 2.3",
       "substrate": "n = 1.5", "cover_and_grooves": "air", "theta_deg": 30.0, "pol": "TM"})
def _g5():
    from .solver import solve_rcwa_1d
    r = solve_rcwa_1d(1.0, 30.0, 1.0, 2.25, 2.0, [(_lamellar(4000, 0.234, 2.3 ** 2), 1.0)], 161, pol=(1., 0.))
    return [_check("T_+1 (TM)", r["T"][80 - 1], 0.510592363200, 3e-4, "P = 161 (0.51068); 0.51186 at 41"),
            _check("R + T", r["Rtot"] + r["Ttot"], 1.0, 1e-6, "energy conservation (lossless; the inverse rule conserves it to ~1e-8 here)")]


@case("G2b", "Granet benchmark (TE and TM) through the 2D solver, grating uniform along y",
      "1D grating (published)", ["solver2d.solve_rcwa_2d", "convmat.convmat2d_li (1D limit)"],
      "same references as G1 and G2", _GRANET)
def _g2b():
    from .solver2d import solve_rcwa_2d
    em = (0.22 + 6.71j) ** 2
    e2 = np.tile(_lamellar(2048, 0.5, em)[:, None], (1, 8))
    out = []
    for pol, nm, p, ref, tol in (((0., 1.), "R_-1 (TE)", 1, 0.73428, 2e-4), ((1., 0.), "R_0 (TM)", 0, 0.848481678905, 5e-4)):
        r = solve_rcwa_2d(1.0, 30.0, 0.0, 1.0, em, 1.0, 1.0, [(e2, 1.0)], 160, 0, pol=pol)
        mx, my = r["orders"]
        out.append(_check(nm, float(r["R"][(mx == p) & (my == 0)][0]), ref, tol, "Mx = 160 (321 orders), My = 0"))
    return out


# --------------------------------------------------------------------------- 2D grating (published)
@case("C1", "Checkerboard crossed grating (Li 1997, example 1), transmitted orders", "2D grating (published)",
      ["solver2d.solve_rcwa_2d", "convmat.convmat2d_li"],
      "L. Li, JOSA A 14, 2758 (1997), doi:10.1364/JOSAA.14.002758, Table 1 (441 harmonics, unit cell B); "
      "the same values within 1e-3 by FEM in G. Demesy et al., arXiv:1302.1032, sec. 5.3.4.1 (psi = 45 deg in "
      "the frame of cell B, i.e. along an axis of our cell A)",
      {"cell": "square cell A, 2.5 lam x 2.5 lam, 2 x 2 squares of 1.25 lam", "eps_squares": "2.25 / 1",
       "depth_um": 1.0, "lam_um": 1.0, "incidence": "normal, from the eps = 2.25 half-space",
       "exit": "vacuum", "harmonics": "21 x 21 = 441 (M = 10), as in the table"})
def _c1():
    from .solver2d import solve_rcwa_2d
    N = 400; x = (np.arange(N) + 0.5) / N * 2.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    eps = np.where((X < 1.25) ^ (Y < 1.25), 2.25, 1.0).astype(complex)
    r = solve_rcwa_2d(1.0, 0, 0, 2.25, 1.0, 2.5, 2.5, [(eps, 1.0)], 10, 10, pol=(0., 1.))
    mx, my = r["orders"]; T = r["T"]
    g = lambda p, q: 100 * float(T[(mx == p) & (my == q)][0])
    # Li's cell-B order (i, j) is cell-A order (i + j, i - j); see the module docstring for the sign
    why = "equal truncation (441 harmonics); table printed to 3 decimals"
    return [_check("T(0,0) %", g(0, 0), 17.486, 2e-3, why),
            _check("T B(+-1,0),(0,+-1) = A(+-1,+-1) %", g(1, 1), 12.860, 2e-3, why),
            _check("T B(1,1),(-1,-1) = A(+-2,0) %", g(2, 0), 4.308, 2e-3, why),
            _check("T B(1,-1),(-1,1) = A(0,+-2) %", g(0, 2), 6.196, 2e-3, why)]


@case("C2", "Energy conservation of the 2D solver at high order counts, oblique incidence",
      "2D grating (exact property)", ["solver2d.solve_rcwa_2d (full and mirror-symmetric paths)", "layer.check_energy"],
      "Poynting theorem: for lossless media R + T = 1 exactly - a necessary condition the 1D solver "
      "violated before the TE/TM block split (case G4)",
      {"checkerboard": "C1 structure, M = 12 (625 orders), theta 20 deg, phi 30 deg",
       "pillar": "TiO2-like n = 2.4 circle d = 0.25 um, L = 0.375 um, H = 0.6 um on n = 1.457, 0.633 um, M = 15 "
                 "(961 orders), normal (symmetric path) and theta 25 deg, phi 10 deg"})
def _c2():
    from .solver2d import solve_rcwa_2d
    from . import shapes
    N = 400; x = (np.arange(N) + 0.5) / N * 2.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    eps = np.where((X < 1.25) ^ (Y < 1.25), 2.25, 1.0).astype(complex)
    out = []
    r = solve_rcwa_2d(1.0, 20.0, 30.0, 2.25, 1.0, 2.5, 2.5, [(eps, 1.0)], 12, 12, pol=(0., 1.))
    out.append(_check("checkerboard R + T", r["Rtot"] + r["Ttot"], 1.0, 1e-9, "exact"))
    e = shapes.rasterize("circle", (0.25,), 0.375, 256, n_pillar=2.4, n_bg=1.0)
    for th, ph, pol, nm in ((0.0, 0.0, (0., 1.), "pillar normal"), (25.0, 10.0, (1., 0.), "pillar oblique")):
        r = solve_rcwa_2d(0.633, th, ph, 1.457 ** 2, 1.0, 0.375, 0.375, [(e, 0.6)], 15, 15, pol=pol)
        out.append(_check(f"{nm} R + T", r["Rtot"] + r["Ttot"], 1.0, 1e-9, "exact"))
    return out


@case("C3", "Reciprocity of the zeroth transmitted order: rotated absorbing ellipse, both directions",
      "2D grating (exact property)", ["solver2d.solve_rcwa_2d (full path, polarization conversion, lossy layer)"],
      "Lorentz reciprocity: T(a -> b) from the substrate equals T(b -> a) from the air side for the zeroth "
      "order at normal incidence, for any linear reciprocal medium, lossy or not - exact",
      {"cell": "L = 0.375 um, ellipse 0.28 x 0.14 um rotated 30 deg, n = 3.6 + 0.05i, H = 0.42 um",
       "media": "substrate n = 1.457 / air", "lam_um": 0.94, "M": 9})
def _c3():
    from .solver2d import solve_rcwa_2d
    from . import shapes
    e = shapes.rasterize("ellipse", (0.28, 0.14), 0.375, 256, n_pillar=3.6 + 0.05j, n_bg=1.0, angle=30.0)
    ns = 1.457; T = {}
    for d, (er_in, er_out) in (("fwd", (ns ** 2, 1.0)), ("bwd", (1.0, ns ** 2))):
        for a, pol in (("x", (1., 0.)), ("y", (0., 1.))):
            r = solve_rcwa_2d(0.94, 0, 0, er_in, er_out, 0.375, 0.375, [(e, 0.42)], 9, 9, pol=pol, symmetry=False)
            i = r["i0"]; f = np.sqrt(er_out).real / np.sqrt(er_in).real
            T[d, a, "x"] = abs(r["tx"][i]) ** 2 * f; T[d, a, "y"] = abs(r["ty"][i]) ** 2 * f
    out = []
    for a in "xy":
        for b in "xy":
            out.append(_check(f"T_fwd({a}->{b}) - T_bwd({b}->{a})", T["fwd", a, b] - T["bwd", b, a], 0.0, 1e-10, "exact"))
    return out


@case("C4", "Circular holes in a thin absorbing layer on glass (Schuster et al. 2007), reflected order 0",
      "2D grating (published)", ["solver2d.solve_rcwa_2d", "convmat.convmat2d_li (curved lossy boundary)"],
      "T. Schuster et al., JOSA A 24, 2880 (2007), doi:10.1364/JOSAA.24.002880 (normal-vector FMM: R0 = 0.24420); "
      "G. Demesy et al., arXiv:1302.1032, sec. 5.3.4.1 (FEM: R0 = 0.24415, sum R = 0.26761, sum T = 0.29110; "
      "Li FMM 0.24339)",
      {"period_um": "1.0 x 1.0", "hole": "circle, diameter 0.5 um, air", "layer": "n = 1.75 + 1.5i, 50 nm",
       "substrate": "n = 1.5", "cover": "air (incident side)", "lam_um": 0.5, "incidence": "normal",
       "M": "20 (41 x 41 orders)"})
def _c4():
    from .solver2d import solve_rcwa_2d
    from . import shapes
    e = shapes.rasterize("circle", (0.5,), 1.0, 512, n_pillar=1.0, n_bg=1.75 + 1.5j)
    r = solve_rcwa_2d(0.5, 0, 0, 1.0, 2.25, 1.0, 1.0, [(e, 0.05)], 20, 20, pol=(0., 1.))
    why = "M = 20; Li's rule converges ~1/M^2 for this curved lossy boundary (0.24255, 0.24328, 0.24361, 0.24378 at M = 8, 12, 16, 20)"
    return [_check("R_00", r["R"][r["i0"]], 0.24418, 6e-4, why),
            _check("sum R", r["Rtot"], 0.26761, 6e-4, "FEM value; M = 20"),
            _check("sum T", r["Ttot"], 0.29110, 3e-3, "FEM value; T converges more slowly (0.2950 -> 0.2930 for M 8 -> 20)")]


# --------------------------------------------------------------------------- propagation (exact)
@case("P1", "On-axis field of a uniformly lit circular aperture (a = 5 um, 0.633 um)", "propagation (analytic)",
      ["design.FocalField.on_axis_field (Rayleigh-Sommerfeld)"],
      "Closed form of the first Rayleigh-Sommerfeld integral on axis: U = exp(ikz) - z/R exp(ikR), "
      "R = sqrt(z^2 + a^2) (e.g. Goodman, Introduction to Fourier Optics, problem 4) - exact",
      {"a_um": 5.0, "lam_um": 0.633, "sampling_um": 0.025, "z_um": [2.0, 10.0, 39.5, 80.0]})
def _p1():
    from .design import FocalField
    lam, a, dx = 0.633, 5.0, 0.025
    n = int(round(2 * a / dx)) + 4; c = (np.arange(n) - (n - 1) / 2) * dx
    X, Y = np.meshgrid(c, c, indexing="ij"); E = (np.hypot(X, Y) < a).astype(complex)
    ff = FocalField(E, dx, lam, u=1, pad=2)
    aeff = np.sqrt(E.real.sum() * dx * dx / np.pi)            # the sampled disk's area
    k = 2 * np.pi / lam; out = []
    for z in (2.0, 10.0, 39.5, 80.0):
        R = np.sqrt(z * z + aeff * aeff); U = np.exp(1j * k * z) - (z / R) * np.exp(1j * k * R)
        out.append(_check(f"|U(z={z:g})|^2", abs(ff.on_axis_field(z)) ** 2, abs(U) ** 2, 5e-4,
                          "sampling 0.025 um; equal-area disk"))
    return out


@case("P2", "Focal spot of an ideal lens at NA 0.05: Airy FWHM and peak", "propagation (analytic)",
      ["design.FocalField (angular spectrum)", "design.lens_phase", "metrics.focal_metrics"],
      "Airy pattern: FWHM = 1.02899 lam / (2 NA), peak I = (pi a^2 / (lam f))^2 for unit illumination "
      "(Born & Wolf sec. 8.5.2; Fresnel-regime focal plane) - exact in the paraxial limit",
      {"a_um": 25.0, "f_um": 500.0, "lam_um": 0.633, "sampling_um": 0.2})
def _p2():
    from .design import FocalField, lens_phase
    from . import metrics
    lam, a, f, dx = 0.633, 25.0, 500.0, 0.2
    n = int(round(2 * a / dx)) + 2; c = (np.arange(n) - (n - 1) / 2) * dx
    X, Y = np.meshgrid(c, c, indexing="ij"); R = np.hypot(X, Y)
    E = np.where(R < a, np.exp(1j * lens_phase(R, lam, f)), 0)
    ff = FocalField(E, dx, lam, u=1, pad=8)
    I = ff.intensity(f); m = metrics.focal_metrics(I, ff.x)
    aeff = np.sqrt((R < a).sum() * dx * dx / np.pi)
    fw = 1.028993 * lam * f / (2 * aeff); pk = (np.pi * aeff ** 2 / (lam * f)) ** 2
    return [_check("FWHM / Airy", m["fwhm_x"] / fw, 1.0, 5e-3, "NA 0.05: non-paraxial terms ~3e-4"),
            _check("peak / Airy", float(ff.on_axis(f)) / pk, 1.0, 5e-3, "on-axis RS value at z = f")]


# --------------------------------------------------------------------------- materials (published)
@case("M1", "Fused silica index (Malitson Sellmeier) at 0.532, 0.633, 0.94 um", "material data (published)",
      ["materials.eps_of('SiO2_Malitson')"],
      "I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965), Sellmeier coefficients as listed by refractiveindex.info",
      {"B": [0.6961663, 0.4079426, 0.8974794], "C_um": [0.0684043, 0.1162414, 9.896161]})
def _m1():
    from .materials import eps_of
    B = (0.6961663, 0.4079426, 0.8974794); C = (0.0684043, 0.1162414, 9.896161)
    out = []
    for lam in (0.532, 0.633, 0.94):
        n_ref = np.sqrt(1 + sum(b * lam ** 2 / (lam ** 2 - c ** 2) for b, c in zip(B, C)))
        out.append(_check(f"n({lam:g} um)", float(np.sqrt(eps_of("SiO2_Malitson", lam)).real), n_ref, 1e-5,
                          "formula; tabulated data interpolation if any"))
    return out


def run(ids=None, log=None):
    """Run the catalogue (all cases, or the ids given). Returns a list of case results."""
    res = []
    for c in CASES:
        if ids and c["id"] not in ids:
            continue
        t = time.time()
        try:
            checks = c["run"](); err = None
        except Exception as e:                            # a crash is a failed case, not a skipped one
            checks, err = [], f"{type(e).__name__}: {e}"
        item = {k: c[k] for k in ("id", "title", "category", "modules", "source", "params")}
        item.update({"checks": checks, "error": err, "seconds": round(time.time() - t, 1),
                     "ok": err is None and bool(checks) and all(k["ok"] for k in checks)})
        res.append(item)
        if log:
            log(f"{'PASS' if item['ok'] else 'FAIL'}  {c['id']:4s} {c['title']}  ({item['seconds']} s)"
                + (f"  {err}" if err else ""))
    return res


def to_json(res, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
