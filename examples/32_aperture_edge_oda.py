"""Example 32 - where the LPA focus error of a V2 record comes from, and the overlapping-domain
correction with the aperture film (docs/oda.md). No FDTD run, no credits: uses the record.

Usage: python examples/32_aperture_edge_oda.py validation/V2_lens_D6_f6_TiO2_Siefke_2026-11-14.json
           [--k 2] [--Mc 2] [--jobs 1] [--no-oda]
1. ring attribution: the FDTD per-ring cell deviation of the record applied one ring at a time
2. oda.oda_field with the film (radius D/2 + L/2) - k = 2 takes ~20 min for a D 6 um lens,
   k = 3 about 3 h and 4 GB per worker
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from rcwa import design, materials, oda
from rcwa.cli import utf8_stdio
utf8_stdio()

ap = argparse.ArgumentParser()
ap.add_argument("record"); ap.add_argument("--k", type=int, default=2); ap.add_argument("--Mc", type=int, default=2)
ap.add_argument("--jobs", type=int, default=1); ap.add_argument("--no-oda", action="store_true")
a = ap.parse_args()
rec = json.load(open(a.record, encoding="utf-8"))
n_sub = float(np.sqrt(materials.eps_of("SiO2_Malitson", rec["lam0"])).real)
d = design.design_lens(rec["lam0"], rec["L"], rec["H"], rec["D"], rec["f"], shape=rec.get("shape", "circle"),
                       material=rec["material"], n_sub=n_sub, certify=True)
Nc = d["E0"].shape[0]; ci = (np.arange(Nc) - (Nc - 1) / 2) * d["L"]
X, Y = np.meshgrid(ci, ci, indexing="ij"); R = np.hypot(X, Y)
prof = rec["diagnostic"]["cell_profile_lowpass"]


def focus(E):
    return design.analyze_focus({**d, "E0": E}, nz=161)["z_focus"]


z0 = focus(d["E0"]); f = rec["fdtd"]
print(f"LPA focus {z0:.3f} um, FDTD {f['z_focus']:.3f} um")
print("1. ring attribution (FDTD cell deviation applied to one ring):")
corr = np.ones_like(d["E0"])
for b in prof:
    r0, r1 = b["r_um"]; m = (R >= r0) & (R < r1 + (1e-9 if b is prof[-1] else 0))
    c = b["rel_amp"] * np.exp(1j * b["mean_phase_err_rad"]); corr[m] = c
    E = d["E0"].copy(); E[m] *= c
    print(f"   ring {r0:.2f}-{r1:.2f} um ({int((m & d['inside']).sum())} cells): focus shift {focus(E) - z0:+.3f} um")
print(f"   all rings: focus {focus(d['E0'] * corr):.3f} um")
if a.no_oda:
    sys.exit()
print(f"2. ODA with the aperture film, k = {a.k}, Mc = {a.Mc}:", flush=True)
o = oda.oda_field(d, k=a.k, Mc=a.Mc, n_jobs=a.jobs, log=print, aperture_radius=d["D_lens"] / 2 + d["L"] / 2)
zp = f["xy_plane_z"]
for nm in ("E0_all_orders", "E0_propagating"):
    dd = {**d, "E0": o[nm]}
    v = design.analyze_focus_vector(dd, z=zp)
    print(f"   {nm:15s} focus {focus(o[nm]):.3f} um, FWHM {1e3 * v['fwhm_perp']:.0f}/{1e3 * v['fwhm_par']:.0f} nm, "
          f"eff_rel(S_z) {v['eff_relative_Sz']:.3f}")
print(f"   FDTD            focus {f['z_focus']:.3f} um, FWHM {1e3 * f['fwhm']:.0f}/{1e3 * f['fwhm_par']:.0f} nm, eff_rel(S_z) {f['eff_relative_Sz']:.3f}")
