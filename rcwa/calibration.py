"""Fabrication calibration (roadmap F4, trust level T3): ingest of measured data.

Nothing here measures anything: it reads what a fabrication and measurement round produced and
confronts the model with it. Three inputs, each optional:

1. SEM sizes (CSV): the written (design) size and the measured size of pillars, e.g. from the
   calibration pads of `calibration_layout`. `fit_sem` fits measured = slope * design + bias and
   reports the residual spread (random size error) with standard errors.
2. Pre-compensation: `precompensate` inverts the fit, so a second mask writes sizes that come
   out at the design values (sizes outside the fitted range are refused, not extrapolated).
3. Measured optics (focus, FWHM, efficiency with their uncertainties): `compare_optics` checks
   each against the prediction for the as-fabricated lens (`predict_as_fabricated`: the design
   with the measured bias and random size error) within the error budget combined with the
   measurement uncertainty.

`calibration_record` bundles the three into a JSON record (validation/F4_*.json). A record is
"consistent" when every compared metric lies within its combined uncertainty; that, with a T2
recipe, is what T3 means. The record never changes the recipe by itself.

CSV format of the SEM file (header required, one pillar per row, nm):
    design_nm,measured_nm[,x_um,y_um,u_nm]
u_nm (measurement uncertainty per pillar) is optional and only reported.
"""
import csv
import json
import datetime

import numpy as np

METRIC_KEYS = ("z_focus", "fwhm", "fwhm_par", "strehl", "eff_absolute", "eff_relative")   # = budget.METRICS


def read_sem_csv(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        need = {"design_nm", "measured_nm"}
        if not need.issubset(rd.fieldnames or []):
            raise ValueError(f"{path}: needs columns {sorted(need)}, has {rd.fieldnames}")
        for r in rd:
            if not r.get("design_nm") or not r.get("measured_nm"):
                continue
            rows.append({k: float(v) for k, v in r.items() if v not in (None, "")})
    if len(rows) < 3:
        raise ValueError(f"{path}: at least 3 measured pillars are needed, got {len(rows)}")
    return rows


def fit_sem(rows, linear=True):
    """Fit measured = slope * design + bias (linear=True) or measured = design + bias.
    rows: list of dicts with design_nm, measured_nm (read_sem_csv). Returns dict with slope,
    bias_nm (at design 0 for the linear fit), bias_mid_nm (mean measured - design, i.e. the
    uniform bias at the mean design size), sigma_nm (residual standard deviation, n - p dof),
    standard errors, the design range covered and the per-size table."""
    d = np.array([r["design_nm"] for r in rows], float)
    m = np.array([r["measured_nm"] for r in rows], float)
    n = d.size
    if linear and np.ptp(d) > 0 and n >= 4:
        A = np.vstack([d, np.ones(n)]).T
        coef, *_ = np.linalg.lstsq(A, m, rcond=None)
        slope, bias = float(coef[0]), float(coef[1]); p = 2
        res = m - A @ coef
        s2 = float(res @ res / max(n - p, 1))
        cov = s2 * np.linalg.inv(A.T @ A)
        se_slope, se_bias = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    else:
        slope, bias = 1.0, float(np.mean(m - d)); p = 1
        res = m - d - bias
        s2 = float(res @ res / max(n - p, 1))
        se_slope, se_bias = 0.0, float(np.sqrt(s2 / n))
    table = []
    for s in np.unique(d):
        k = d == s
        table.append({"design_nm": float(s), "n": int(k.sum()), "mean_measured_nm": float(m[k].mean()),
                      "std_nm": float(m[k].std(ddof=1)) if k.sum() > 1 else None})
    return {"model": "linear" if p == 2 else "offset", "n": int(n), "slope": slope, "bias_nm": bias,
            "se_slope": se_slope, "se_bias_nm": se_bias,
            "bias_mid_nm": float(np.mean(m - d)), "sigma_nm": float(np.sqrt(s2)),
            "design_range_nm": [float(d.min()), float(d.max())], "per_size": table}


def size_error_map(design, fit):
    """Systematic size change (um) of every cell of the design implied by the fit."""
    s_nm = np.asarray(design["size_map"], float) * 1e3
    return ((fit["slope"] - 1.0) * s_nm + fit["bias_nm"]) * 1e-3


def predict_as_fabricated(design, fit, n_trial=20, seed=0):
    """Lens metrics of the design as fabricated: systematic change from the fit plus a random
    per-pillar error of the fitted sigma (Monte Carlo). Returns dict(nominal, systematic,
    random_mean, random_std, out_of_range)."""
    from . import design as dz
    from .budget import lens_metrics
    lib = design["lib"] if design["lib"].get("refined") else dz.refine_library(design["lib"])
    nom = lens_metrics(design)
    dmap = size_error_map(design, fit)
    E0, oor = dz.perturbed_field(design, lib, dmap)
    sysm = lens_metrics(design, E0)
    rng = np.random.default_rng(seed); runs = []
    for _ in range(int(n_trial) if fit["sigma_nm"] > 0 else 0):
        E0, o = dz.perturbed_field(design, lib, dmap + rng.normal(0.0, fit["sigma_nm"] * 1e-3, dmap.shape))
        oor = max(oor, o); runs.append(lens_metrics(design, E0))
    out = {"nominal": nom, "systematic": sysm, "out_of_range": float(oor), "n_trial": len(runs)}
    if runs:
        out["random_mean"] = {k: float(np.mean([r[k] for r in runs])) for k in nom}
        out["random_std"] = {k: float(np.std([r[k] for r in runs])) for k in nom}
    return out


def precompensate(placements, fit, key="params"):
    """Sizes to write so that the fitted process delivers the design sizes:
    s_write = (s_design - bias) / slope. Sizes outside the fitted design range are refused
    (ValueError): the fit is not extrapolated. Returns a new placement list."""
    lo, hi = fit["design_range_nm"]
    out = []
    for p in placements:
        s = float(np.ravel([p[key]])[0]) * 1e3
        w = (s - fit["bias_nm"]) / fit["slope"]
        if w < lo - 1e-6 or w > hi + 1e-6:
            raise ValueError(f"pre-compensated size {w:.1f} nm (design {s:.1f} nm) is outside the "
                             f"calibrated range {lo:.0f}-{hi:.0f} nm")
        q = dict(p); q[key] = w * 1e-3 if np.ndim(p[key]) == 0 else (w * 1e-3,)
        out.append(q)
    return out


def compare_optics(predicted, measured, budget_rss=None):
    """predicted: metric -> value; measured: metric -> {"value", "u"} (u: standard uncertainty);
    budget_rss: metric -> model half-width (e.g. the recipe's error budget total rss).
    A metric is consistent when |measured - predicted| <= sqrt(budget^2 + (2u)^2).
    Returns dict(metric -> {...}, consistent: all compared metrics consistent)."""
    res = {}; ok = []
    for k, mv in measured.items():
        if k not in predicted or predicted[k] is None:
            continue
        b = 0.0 if not budget_rss or budget_rss.get(k) is None else float(budget_rss[k])
        u = float(mv.get("u", 0.0)); tol = float(np.hypot(b, 2 * u))
        diff = float(mv["value"]) - float(predicted[k])
        res[k] = {"predicted": float(predicted[k]), "measured": float(mv["value"]), "u": u,
                  "budget": b, "tolerance": tol, "difference": diff, "consistent": abs(diff) <= tol}
        ok.append(res[k]["consistent"])
    return {"metrics": res, "consistent": bool(ok) and all(ok), "n_compared": len(ok)}


def calibration_record(platform, sem_fit=None, optics=None, prediction=None, notes="", path=None):
    """F4 record. platform: dict(material, lam0, H, L, substrate, recipe) identifying what was
    built. Writes JSON when path is given; returns the record."""
    rec = {"kind": "F4_fabrication_calibration", "date": datetime.date.today().isoformat(),
           "platform": platform, "sem_fit": sem_fit, "prediction": prediction, "optics": optics,
           "consistent": bool(optics and optics.get("consistent")), "notes": notes}
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1, default=float)
    return rec


def calibration_layout(sizes_um, L, shape="circle", n_rep=15, gap_um=10.0, ncol=None):
    """Calibration pads: one n_rep x n_rep periodic array (pitch L) per size, in a grid of pads
    gap_um apart. Each pad serves SEM size measurement (central pillars, away from the edge
    loading) and, if large enough, a transmission / phase measurement of the periodic cell.
    Returns (placements, pad_table) - pad_table maps pad index to its centre and size, for the
    SEM file. Write with gds.layout_to_gds."""
    sizes = [float(s) for s in sizes_um]
    ncol = ncol or int(np.ceil(np.sqrt(len(sizes))))
    pad = n_rep * L
    step = pad + gap_um
    pl, table = [], []
    off = (np.arange(n_rep) - (n_rep - 1) / 2) * L
    for i, s in enumerate(sizes):
        cx, cy = (i % ncol) * step, -(i // ncol) * step
        table.append({"pad": i, "size_um": s, "x_um": cx, "y_um": cy, "n_rep": n_rep, "pitch_um": L})
        for x in off:
            for y in off:
                pl.append({"x": float(cx + x), "y": float(cy + y), "shape": shape, "params": s, "angle": 0.0})
    return pl, table


def rebuild_design(recipe):
    """The lens design of a recipe (recipe.json dict or path), recomputed with the same call as
    the pipeline (rcwa/recipe_run.run_recipe steps 4-5), for predictions of the as-built lens."""
    from . import design as dz
    if isinstance(recipe, str):
        with open(recipe, encoding="utf-8") as fh:
            recipe = json.load(fh)
    spec, plat, cell, drc = recipe["spec"], recipe["platform"], recipe["unit_cell"], recipe["drc_profile"]
    fab, tol, num = spec["fabrication"], spec["tolerance"], spec["numerics"]
    H, L = cell["H"], cell["L"]
    sizes = np.linspace(drc["min_feature_um"], L - drc["min_gap_um"], num["n_sizes"])
    robust = tol["sigma_nm"] > 0
    return dz.design_lens(spec["wavelength_um"], L, H, spec["lens"]["diameter_um"], spec["lens"]["focal_um"],
                          shape=spec["unit_cell"]["shape"], material=plat["material"], M=num["M"],
                          n_sub=plat["n_sub"], n_bg=plat["n_bg"], sizes=sizes,
                          mode="robust" if robust else "complex", refine=True,
                          sigma_nm=tol["sigma_nm"] if robust else None, certify=True,
                          sidewall_deg=fab["sidewall_deg"],
                          residual=tuple(fab["residual"]) if fab["residual"] else None)
