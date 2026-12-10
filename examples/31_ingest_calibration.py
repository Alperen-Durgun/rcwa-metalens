"""Example 31 - ingest of a fabrication round (roadmap F4): SEM sizes and measured optics.

Usage: python examples/31_ingest_calibration.py <recipe folder> --sem sem.csv [--optics optics.json]
           [--offset] [--trials 20] [--record path]
Fits measured = slope * design + bias to the SEM file (--offset: bias only), predicts the lens
as built (systematic change from the fit + random size error of the fitted spread), compares
the measured optics with that prediction within the recipe's error budget combined with the
measurement uncertainty, and writes validation/F4_<recipe name>.json.
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rcwa import calibration as cal
from rcwa.cli import utf8_stdio
utf8_stdio()

ap = argparse.ArgumentParser()
ap.add_argument("recipe"); ap.add_argument("--sem", required=True); ap.add_argument("--optics")
ap.add_argument("--offset", action="store_true"); ap.add_argument("--trials", type=int, default=20)
ap.add_argument("--record", default=None, help="record path (default validation/F4_<recipe>.json)")
a = ap.parse_args()
with open(os.path.join(a.recipe, "recipe.json"), encoding="utf-8") as fh:
    r = json.load(fh)
fit = cal.fit_sem(cal.read_sem_csv(a.sem), linear=not a.offset)
print(f"SEM fit ({fit['model']}, n = {fit['n']}): slope {fit['slope']:.4f} +- {fit['se_slope']:.4f}, "
      f"bias {fit['bias_nm']:+.2f} +- {fit['se_bias_nm']:.2f} nm, mean bias {fit['bias_mid_nm']:+.2f} nm, "
      f"spread sigma {fit['sigma_nm']:.2f} nm")
spec_sigma = r["spec"]["tolerance"]["sigma_nm"]
if fit["sigma_nm"] > spec_sigma:
    print(f"NOTE: measured spread {fit['sigma_nm']:.2f} nm exceeds the recipe's design sigma {spec_sigma} nm")
print("rebuilding the design (same call as the recipe) ...", flush=True)
d = cal.rebuild_design(r)
pred = cal.predict_as_fabricated(d, fit, n_trial=a.trials)
use = pred.get("random_mean", pred["systematic"])
for k in cal.METRIC_KEYS:
    print(f"  {k:13s} design {pred['nominal'][k]:.4f}  as built {use[k]:.4f}")
optics = None
if a.optics:
    with open(a.optics, encoding="utf-8") as fh:
        meas = {k: v for k, v in json.load(fh).items() if not k.startswith("_") and v and v.get("value") is not None}
    tot = ((r.get("performance") or {}).get("error_budget") or {}).get("total") or {}
    budget = {k: (v.get("rss") if isinstance(v, dict) else None) for k, v in tot.items()}
    if not budget:
        print("NOTE: the recipe has no error budget; the comparison uses the measurement uncertainty only")
    optics = cal.compare_optics(use, meas, budget)
    for k, v in optics["metrics"].items():
        print(f"  {k:13s} measured {v['measured']:.4f} vs {v['predicted']:.4f}: diff {v['difference']:+.4f}, "
              f"tolerance {v['tolerance']:.4f} -> {'consistent' if v['consistent'] else 'NOT consistent'}")
cell = r["unit_cell"]
platform = {"material": r["platform"].get("material"), "lam0": r["spec"]["wavelength_um"], "H": cell["H"],
            "L": cell["L"], "substrate": r["spec"].get("substrate"), "recipe": r["name"]}
vdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation")
path = a.record or os.path.join(vdir, f"F4_{r['name']}.json".replace(" ", "_"))
rec = cal.calibration_record(platform, fit, optics, {"nominal": pred["nominal"], "as_built": use,
                             "out_of_range": pred["out_of_range"]}, path=path)
print(f"record written: {path} - {'consistent: T3 reached' if rec['consistent'] else 'not (yet) consistent: stays T2'}")
