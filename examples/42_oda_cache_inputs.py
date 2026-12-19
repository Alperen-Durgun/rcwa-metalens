"""Example 42 - store the inputs beside results already in the neighbour-correction solve cache.

Results solved before the cache kept inputs (rcwa/oda.py writes <hash>.job.pkl since 2026-12-19)
have no input file. This rebuilds the job list of every V2 lens in
validation/neighbour_correction.json with the settings used there (nothing is solved) and writes
the missing <hash>.job.pkl for every result that exists. The pairs (neighbourhood, corrected
field) are the training data for a learned coupling model (docs/oda.md).

Usage: python examples/42_oda_cache_inputs.py [cache folder]   (default $RCWA_ODA_CACHE or
       ~/.rcwa_metalens/odacache)
"""
import os, sys, json, pickle, hashlib, warnings
import numpy as np
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from rcwa import design, materials, oda
from rcwa.recipe_run import hf_cache_dir

cdir = sys.argv[1] if len(sys.argv) > 1 else hf_cache_dir()
hfc = json.load(open(os.path.join(ROOT, "validation", "neighbour_correction.json"), encoding="utf-8"))
st = hfc["settings"]


class _Got(Exception):
    pass


total = have = written = 0
for e in hfc["entries"]:
    rec = json.load(open(os.path.join(ROOT, "validation", e["record"]), encoding="utf-8"))
    n_sub = float(np.sqrt(materials.eps_of(rec.get("substrate", "SiO2_Malitson"), rec["lam0"])).real)
    d = design.design_lens(rec["lam0"], rec["L"], rec["H"], rec["D"], rec["f"], shape=rec.get("shape", "circle"),
                           material=rec["material"], n_sub=n_sub, certify=True)
    got = {}

    def grab(fn, args, n_jobs=None):
        got["a"] = list(args); raise _Got
    orig = oda.parallel_map; oda.parallel_map = grab
    try:
        oda.oda_field(d, k=st["k"], Mc=st["Mc"], z=st["z_um"], n_jobs=1, aperture_radius=d["D_lens"] / 2 + d["L"] / 2,
                      include_rim=True, subsample=st["subsample"], pml_cells=st["pml_cells"],
                      pml_strength=st["pml_strength"], pml_scope=st["pml_scope"])
    except _Got:
        pass
    finally:
        oda.parallel_map = orig
    n0 = written
    for job, _m, _i, _k in got["a"]:
        total += 1
        h = hashlib.sha256(pickle.dumps(oda._job_key(job))).hexdigest()[:32]
        if os.path.exists(os.path.join(cdir, h + ".pkl")):
            have += 1
            jp = os.path.join(cdir, h + ".job.pkl")
            if not os.path.exists(jp):
                with open(jp, "wb") as fh:
                    pickle.dump(job, fh)
                written += 1
    print(f"{e['record']}: {len(got['a'])} neighbourhoods, inputs written for {written - n0}", flush=True)
print(f"cache {cdir}: {have} of {total} neighbourhoods solved, {written} input files written")
