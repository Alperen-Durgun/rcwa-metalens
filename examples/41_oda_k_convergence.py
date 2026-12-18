"""Example 41 - convergence in k of the neighbour correction, lens cells (periodic frame, no film): for sample
cells of the TiO2 D 6 / f 6 lens the corrected transmission ratio t_super / t_uniform at
k = 1, 2, 3 (Mc = 2). If |r3 - r2| is much smaller than |r2 - r1|, k = 2 has converged there.

Usage: python examples/41_oda_k_convergence.py [out.json]   (about 30 min on a 4-thread PC)
"""
import os, sys, json, time, numpy as np, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rcwa import design, materials, oda
rec = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation", "V2_lens_D6_f6_TiO2_Siefke_2026-11-14.json"), encoding="utf-8"))
n_sub = float(np.sqrt(materials.eps_of("SiO2_Malitson", rec["lam0"])).real)
d = design.design_lens(rec["lam0"], rec["L"], rec["H"], rec["D"], rec["f"], material=rec["material"], n_sub=n_sub, certify=True)
lib = d["lib"]; L = float(d["L"]); H = float(lib["H"]); lam0 = float(d["lam0"])
common = (lib.get("shape", "circle"), L, 96, complex(lib["n"]), float(lib["n_sub"]), float(lib.get("n_bg", 1.0)), H, lam0, 2.0, 0.05, "y", False)
S = np.where(d["inside"], d["size_map"], 0.0); Nc = S.shape[0]; c0 = (Nc - 1) // 2
cells = [(c0, c0), (c0 + 1, c0), (c0 + 2, c0), (c0 + 3, c0), (c0 + 4, c0), (c0 + 2, c0 + 2), (c0 + 3, c0 + 3)]
out = []
for (i, j) in cells:
    r = {"cell": [int(i - c0), int(j - c0)], "r_um": float(np.hypot(i - c0, j - c0) * L), "size": float(S[i, j])}
    tu = oda._super_job_compute((np.full((1, 1), S[i, j]),) + common)[0]
    for k in (1, 2, 3):
        n = 2 * k + 1; pad = np.zeros((Nc + 2 * k, Nc + 2 * k)); pad[k:k + Nc, k:k + Nc] = S
        t0 = time.time(); a = oda._super_job_compute((pad[i:i + n, j:j + n].copy(),) + common)[0]
        r[f"ratio_k{k}"] = [float(np.real(a / tu)), float(np.imag(a / tu))]; r[f"sec_k{k}"] = round(time.time() - t0, 1)
    q = {k: complex(*r[f"ratio_k{k}"]) for k in (1, 2, 3)}
    r["d12"] = abs(q[2] - q[1]); r["d23"] = abs(q[3] - q[2]); r["dphase23_rad"] = float(abs(np.angle(q[3] / q[2])))
    out.append(r); print(json.dumps(r), flush=True)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "k_probe.json", "w"), indent=1)
