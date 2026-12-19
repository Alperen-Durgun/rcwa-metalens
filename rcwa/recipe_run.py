"""One-command recipe (roadmap S1-S3): specification -> recipe folder with a trust level.

    rcwa-metalens recipe spec.yaml [--out DIR] [--jobs N]

The pipeline follows the 10 steps of the plan (docs/recipe_pipeline.md):

  1 specification      validated YAML / dict (unknown keys are refused, nothing is guessed)
  2 platform           sourced material data, substrate, data file hash          (R1)
  3 unit cell          fixed (H, L) or a search, fabrication + sampling limits    (R2)
  4 library            refined, resonance map, convergence certificate            (R3)
  5 lens design        robust selection from certified sizes only                 (R4)
  6 performance        focal analysis (error budget: roadmap T2)                  (R5)
  7 process window     size bias, random size error, film index shift            (R6)
  8 validation         full-wave records in validation/ that match the platform   (R8)
  9 fabrication        GDS (reproducible), DRC against the named profile          (R7)
 10 report             trust level T0-T3 with the checklist behind it             (R9)
    + manifest.json    code version, inputs, data and output hashes              (R10)

If step 3 finds no feasible unit cell the pipeline stops and the report says why.
All performance numbers come from the locally periodic approximation (LPA) unless a
validation record says otherwise; the report states which.
"""
import copy
import datetime
import hashlib
import json
import os
import platform as _platform

import numpy as np

from . import design as dz
from . import budget, materials, recipe
from .exporting import drc_check, load_drc_profile

SCHEMA = "rcwa-metalens-recipe/1"
GDS_DATE = datetime.datetime(2000, 1, 1)        # fixed GDS date: same input -> same bytes
NZ = 81                                          # focus scan points, the same for every metric

# key: (type, default, required). Nested dicts are sections; defaults of None mean "not set".
SPEC_FIELDS = {
    "name": (str, None, True),
    "wavelength_um": (float, None, True),
    "material": (str, None, True),
    "substrate": (str, "SiO2_Malitson", False),
    "lens": {"diameter_um": (float, None, True), "focal_um": (float, None, True)},
    "unit_cell": {"shape": (str, "circle", False), "height_um": (float, None, False),
                  "period_um": (float, None, False)},
    "search": {"height_um": (list, None, False), "period_um": (list, None, False)},
    "fabrication": {"drc_profile": (str, "recipe_search_default", False),
                    "sidewall_deg": (float, 90.0, False), "residual": (list, None, False)},
    "tolerance": {"sigma_nm": (float, 3.0, False), "bias_nm": (float, 4.0, False),
                  "index_dn": (float, 0.02, False), "n_trial": (int, 10, False), "seed": (int, 0, False)},
    "numerics": {"M": (int, 9, False), "n_sizes": (int, 20, False)},
    "field_of_view": {"angles_deg": (list, None, False), "pol": (str, "TE", False)},
    # neighbour-corrected prediction, part of every recipe (enabled: false only for quick tests);
    # jobs: parallel supercell solves (0 = automatic: cores and free memory), cache: see hf_cache_dir
    "high_fidelity": {"enabled": (bool, True, False), "k": (int, 2, False), "Mc": (float, 2.0, False),
                      "subsample": (int, 16, False), "max_pillars": (int, 1500, False), "jobs": (int, 0, False)},
}
# Single-parameter, C4-symmetric pillars (polarization-independent at normal incidence; the size is
# the diameter or the side). Two-parameter shapes (rect, ellipse, cross) need size errors and DRC
# applied to every dimension - not yet supported by the pipeline (roadmap U3, second stage).
SHAPES = ("circle", "square")


class SpecError(ValueError):
    pass


def _coerce(key, typ, val):
    if typ is bool:
        if not isinstance(val, bool):
            raise SpecError(f"{key}: expected true or false, got {val!r}")
        return val
    if typ is float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise SpecError(f"{key}: expected a number, got {val!r}")
        return float(val)
    if typ is int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise SpecError(f"{key}: expected an integer, got {val!r}")
        return int(val)
    if typ is str:
        if not isinstance(val, str) or not val.strip():
            raise SpecError(f"{key}: expected a non-empty string, got {val!r}")
        return val.strip()
    if typ is list:
        if not isinstance(val, (list, tuple)) or not val:
            raise SpecError(f"{key}: expected a non-empty list, got {val!r}")
        return list(val)
    raise SpecError(f"{key}: unsupported type")


def _fill(fields, given, prefix=""):
    if not isinstance(given, dict):
        raise SpecError(f"{prefix or 'spec'}: expected a mapping")
    unknown = sorted(set(given) - set(fields))
    if unknown:
        raise SpecError(f"unknown key(s) {', '.join(prefix + k for k in unknown)}")
    out = {}
    for k, f in fields.items():
        if isinstance(f, dict):
            out[k] = _fill(f, given.get(k) or {}, prefix + k + ".")
            continue
        typ, default, required = f
        if given.get(k) is None:
            if required:
                raise SpecError(f"missing required key {prefix + k}")
            out[k] = copy.deepcopy(default)
        else:
            out[k] = _coerce(prefix + k, typ, given[k])
    return out


def load_spec(spec):
    """A recipe specification from a YAML/JSON path or a dict -> normalized dict.
    Every key is checked; unknown keys and out-of-range values raise SpecError."""
    if isinstance(spec, (str, os.PathLike)):
        import yaml
        with open(spec, encoding="utf-8") as f:
            spec = yaml.safe_load(f) or {}
    s = _fill(SPEC_FIELDS, spec)
    pos = [("wavelength_um", s["wavelength_um"]), ("lens.diameter_um", s["lens"]["diameter_um"]),
           ("lens.focal_um", s["lens"]["focal_um"]), ("tolerance.index_dn", s["tolerance"]["index_dn"]),
           ("tolerance.bias_nm", s["tolerance"]["bias_nm"]), ("tolerance.n_trial", s["tolerance"]["n_trial"]),
           ("numerics.M", s["numerics"]["M"]), ("numerics.n_sizes", s["numerics"]["n_sizes"])]
    for key, v in pos:
        if not v > 0:
            raise SpecError(f"{key} must be > 0 (got {v})")
    if s["tolerance"]["sigma_nm"] < 0:
        raise SpecError("tolerance.sigma_nm must be >= 0")
    if not 45.0 < s["fabrication"]["sidewall_deg"] <= 90.0:
        raise SpecError("fabrication.sidewall_deg must be in (45, 90]")
    if s["unit_cell"]["shape"] not in SHAPES:
        raise SpecError(f"unit_cell.shape must be one of {SHAPES}")
    uc, se = s["unit_cell"], s["search"]
    fixed = uc["height_um"] is not None or uc["period_um"] is not None
    if fixed and (uc["height_um"] is None or uc["period_um"] is None):
        raise SpecError("unit_cell needs both height_um and period_um (or neither, with a search)")
    if fixed and (se["height_um"] or se["period_um"]):
        raise SpecError("give either unit_cell.height_um/period_um or search.*, not both")
    if not fixed and not (se["height_um"] and se["period_um"]):
        raise SpecError("no unit cell: give unit_cell.height_um and period_um, or search.height_um and search.period_um")
    for key in ("height_um", "period_um"):
        if se[key]:
            se[key] = [_coerce(f"search.{key}[]", float, v) for v in se[key]]
            if min(se[key]) <= 0:
                raise SpecError(f"search.{key} values must be > 0")
    fv = s["field_of_view"]
    if fv["angles_deg"] is not None:
        fv["angles_deg"] = sorted({_coerce("field_of_view.angles_deg[]", float, v) for v in fv["angles_deg"]} | {0.0})
        if not all(0.0 <= v < 90.0 for v in fv["angles_deg"]):
            raise SpecError("field_of_view.angles_deg must be in [0, 90)")
    if fv["pol"] not in ("TE", "TM"):
        raise SpecError('field_of_view.pol must be "TE" or "TM"')
    res = s["fabrication"]["residual"]
    if res is not None:
        if len(res) != 2 or not isinstance(res[0], str) or isinstance(res[1], bool) \
                or not isinstance(res[1], (int, float)) or res[1] < 0:
            raise SpecError("fabrication.residual must be [material name, thickness_um >= 0]")
        s["fabrication"]["residual"] = [res[0], float(res[1])]
    return s


# --------------------------------------------------------------------------- helpers
def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (complex, np.complexfloating)):
        return {"re": float(np.real(x)), "im": float(np.imag(x))}
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    return x


def _git_state(root):
    """(commit, dirty) of the checkout that holds the package, or (None, None)."""
    import subprocess
    try:
        c = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if c.returncode != 0:
            return None, None
        d = subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, timeout=10)
        return c.stdout.strip(), bool(d.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def platform_info(material, substrate, lam0):
    """Step 2 (R1): material provenance and indices. Raises SpecError for a wavelength outside
    the data range. 'sourced' is True for shipped datasets and user-registered measured data."""
    inf = materials.info(material)
    rng = inf.get("range_um")
    if rng and not (rng[0] <= lam0 <= rng[1]):
        raise SpecError(f"wavelength {lam0} um is outside the data range {rng} of {material}")
    n = dz.pillar_index(material, lam0)
    sourced = material in getattr(materials, "_SOURCES", {})
    data_file = None; data_sha = None
    if inf.get("source_file"):
        p = os.path.join(os.path.dirname(materials.__file__), "materials_data", "rii", inf["source_file"])
        if os.path.isfile(p):
            data_file = inf["source_file"]; data_sha = _sha256_file(p)
    if substrate in ("air", "none"):
        n_sub = 1.0; sub_inf = {"name": "air"}
    else:
        sub_inf = materials.info(substrate)
        n_sub_c = complex(np.sqrt(complex(materials.eps_of(substrate, lam0))))
        if abs(n_sub_c.imag) > 1e-6:
            raise SpecError(f"substrate {substrate} absorbs at {lam0} um (k = {n_sub_c.imag:.2e}); not supported")
        n_sub = float(n_sub_c.real)
    return {"material": material, "n": n, "sourced": bool(sourced), "approximate": bool(inf.get("approximate")),
            "references": inf.get("references") or inf.get("note"), "license": inf.get("license"),
            "range_um": rng, "data_file": data_file, "data_sha256": data_sha,
            "substrate": substrate, "n_sub": n_sub, "substrate_references": sub_inf.get("references"),
            "n_bg": 1.0, "medium": "air"}


def lens_na(D, f, n_bg=1.0):
    return float(n_bg * np.sin(np.arctan(D / 2.0 / f)))


def choose_unit_cell(spec, plat, drc, n_jobs=None, log=print):
    """Step 3 (R2): evaluate the fixed cell or every searched cell under the fabrication limits
    and the sampling limit of the lens NA (L <= lam0 / (2 NA)). Returns (rows, chosen or None)."""
    lam0 = spec["wavelength_um"]; NA = lens_na(spec["lens"]["diameter_um"], spec["lens"]["focal_um"])
    uc, se = spec["unit_cell"], spec["search"]
    if uc["height_um"] is not None:
        cells = [(uc["height_um"], uc["period_um"])]
    else:
        cells = [(H, L) for H in se["height_um"] for L in se["period_um"]]
    fab = spec["fabrication"]; tol = spec["tolerance"]; num = spec["numerics"]
    rows = []
    for H, L in cells:
        if L > lam0 / (2 * NA) * (1 + 1e-12):
            rows.append({"H": H, "L": L, "feasible": False,
                         "reason": f"period {L} um cannot sample NA {NA:.3f} (needs L <= {lam0 / (2 * NA):.4f} um)"})
            continue
        log(f"  unit cell H = {H} um, L = {L} um ...")
        r = recipe.evaluate_cell(lam0, H, L, material=plat["material"], shape=uc["shape"],
                                 min_feature=drc["min_feature_um"], min_gap=drc["min_gap_um"],
                                 max_aspect=drc["max_aspect"] if drc["max_aspect"] is not None else np.inf,
                                 M=num["M"], n_sizes=num["n_sizes"], sigma_nm=tol["sigma_nm"],
                                 n_sub=plat["n_sub"], n_bg=plat["n_bg"], refine=True, n_jobs=n_jobs,
                                 certify=True, sidewall_deg=fab["sidewall_deg"],
                                 residual=tuple(fab["residual"]) if fab["residual"] else None)
        rows.append(r)
    chosen = recipe.recommend(rows)
    return rows, chosen


def find_validation_records(vdir, plat, lam0, H, L, sidewall_deg=90.0, residual=None, shape="circle"):
    """Step 8 (R8): full-wave records in vdir that apply to this platform. A record applies when
    pillar shape, material, wavelength, pillar height, period and substrate index match (records
    without a "shape" key were all made with circular pillars); records do not store
    the pillar profile, and all current ones are for vertical pillars without a residual film,
    so a tapered or residual-film recipe has no applicable record. Returns {"V1": [...],
    "V2": [...], "skipped_geometry": bool}."""
    out = {"V1": [], "V2": [], "V1a": [], "skipped_geometry": False}
    if vdir is None or not os.path.isdir(vdir):
        return out
    if sidewall_deg < 90.0 or residual:
        out["skipped_geometry"] = True
        return out
    for fn in sorted(os.listdir(vdir)):
        if not fn.endswith(".json"):
            continue
        kind = ("V1a" if fn.startswith("V1a") else "V1" if fn.startswith("V1") else
                "V2" if fn.startswith("V2") else None)            # V1a: oblique unit cells (example 21)
        if kind is None:
            continue
        try:
            with open(os.path.join(vdir, fn), encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        need = ("material", "lam0", "H", "L", "n_sub")
        if any(k not in rec for k in need):
            continue
        if not (rec.get("shape", "circle") == shape and rec["material"] == plat["material"] and abs(rec["lam0"] - lam0) < 1e-9
                and abs(rec["H"] - H) < 1e-9 and abs(rec["L"] - L) < 1e-9
                and abs(rec["n_sub"] - plat["n_sub"]) < 1e-6):
            continue
        item = {"file": fn, "sha256": _sha256_file(os.path.join(vdir, fn)), "passed": bool(rec.get("passed"))}
        if kind == "V1a":
            ang = rec.get("angles", {})
            item.update({"angles_deg": [a_["theta_deg"] for a_ in ang.values()],
                         "max_d_amp": float(max(max(abs(v) for v in a_["d_amp"]) for a_ in ang.values())) if ang else None,
                         "max_d_phase_rad": float(max(max(abs(v) for v in a_["d_phase_rad"]) for a_ in ang.values())) if ang else None,
                         "pol": "TE", "fdtd_steps": rec.get("fdtd_steps")})
        elif kind == "V1":
            da = np.abs(np.asarray(rec.get("d_amp", []), float)); dp = np.abs(np.asarray(rec.get("d_phase_rad", []), float))
            jm = np.asarray(rec.get("judged", [True] * len(da)), bool)
            item.update({"max_d_amp": float(da[jm].max()) if jm.any() else None,     # acceptance is on judged sizes
                         "max_d_phase_rad": float(dp[jm].max()) if jm.any() else None,
                         "n_judged": int(jm.sum()), "n_sizes": int(len(jm)), "fdtd_steps": rec.get("fdtd_steps")})
        else:
            lp, fd = rec.get("lpa", {}), rec.get("fdtd", {})
            item.update({"D": rec.get("D"), "f": rec.get("f"), "steps": rec.get("steps"), "NA": lp.get("NA"),
                         "lpa_focus": lp.get("z_focus"), "fdtd_focus": fd.get("z_focus"),
                         "lpa_fwhm": lp.get("fwhm_in_fdtd_plane"), "fdtd_fwhm": fd.get("fwhm"),
                         # relative efficiency: only the window-consistent power-flow definition counts
                         "lpa_eff_relative": lp.get("eff_relative_Sz_in_fdtd_plane"),
                         "fdtd_eff_relative": fd.get("eff_relative_Sz"),
                         "lpa_eff_relative_E2": lp.get("eff_relative_in_fdtd_plane", lp.get("eff_relative")),
                         "fdtd_eff_relative_E2": fd.get("eff_relative"),
                         "lpa_fwhm_par": lp.get("fwhm_par_in_fdtd_plane"), "fdtd_fwhm_par": fd.get("fwhm_par")})
        out[kind].append(item)
    return out


def trust_level(checks):
    """Step 10 (R9, plan section 7). checks: dict of booleans. Returns (level, missing) where
    missing lists the first unmet requirements of the next level. T3 needs fabrication data
    (roadmap F4) and is never assigned by this pipeline."""
    t1 = ["material_sourced", "library_certified", "library_refined", "robust_selection",
          "process_window", "drc_clean"]
    t2 = ["unit_cell_fullwave", "lens_fullwave", "error_budget"]
    miss1 = [k for k in t1 if not checks.get(k)]
    if miss1:
        return "T0", miss1
    miss2 = [k for k in t2 if not checks.get(k)]
    if miss2:
        return "T1", miss2
    return "T2", ["fabrication_calibration (roadmap F4: measured SEM sizes and optics)"]


def lens_fullwave_ok(v2, NA):
    """V2 check of the trust level: at least one passed small-lens FDTD record of this platform
    whose lens NA is at least the recipe's, and no failed one there (a record without an NA counts
    as applying). A passed lens does not outweigh a failed one at the same or higher NA."""
    app = [r for r in v2 if r.get("NA") is None or r["NA"] + 1e-3 >= NA]
    return any(r["passed"] for r in app) and not any(not r["passed"] for r in app)


CHECK_TEXT = {
    "material_sourced": "material data from a cited source (shipped dataset or your measured data)",
    "library_certified": "every pillar size used by the lens passes the M vs M+2 convergence certificate",
    "library_refined": "library refined adaptively, resonances located",
    "robust_selection": "atoms chosen by the robust rule for the stated size error",
    "process_window": "size bias, random size error and film-index shift evaluated",
    "drc_clean": "design-rule check clean against the named profile (incl. aspect ratio)",
    "unit_cell_fullwave": "unit-cell FDTD record for this platform passed (V1)",
    "lens_fullwave": "small-lens FDTD record for this platform passed (V2) at an NA at least the lens NA, and none failed there",
    "error_budget": "error budget on the performance numbers (roadmap T2)",
}


# --------------------------------------------------------------------------- the pipeline
def run_recipe(spec, out_dir, validation_dir="auto", n_jobs=None, log=print):
    """Run the pipeline and write the recipe folder. Returns the result dict (also written as
    recipe.json). validation_dir="auto" uses the repository's validation/ folder if present."""
    spec = load_spec(spec)
    os.makedirs(out_dir, exist_ok=True)
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if validation_dir == "auto":
        cand = os.path.join(pkg_root, "validation")
        validation_dir = cand if os.path.isdir(cand) else None
    lam0 = spec["wavelength_um"]; D = spec["lens"]["diameter_um"]; f = spec["lens"]["focal_um"]
    fab, tol, num = spec["fabrication"], spec["tolerance"], spec["numerics"]
    residual = tuple(fab["residual"]) if fab["residual"] else None
    res = {"schema": SCHEMA, "name": spec["name"], "spec": spec, "status": "running"}

    log("[1/10] specification ok"); log("[2/10] platform")
    plat = platform_info(spec["material"], spec["substrate"], lam0)
    res["platform"] = plat
    drc = load_drc_profile(fab["drc_profile"])
    res["drc_profile"] = {"name": fab["drc_profile"], **drc}

    log("[3/10] unit cell")
    rows, cell = choose_unit_cell(spec, plat, drc, n_jobs=n_jobs, log=log)
    res["unit_cell_candidates"] = rows
    if cell is None:
        res["status"] = "infeasible"
        res["reason"] = "; ".join(sorted({r.get("reason") or "phase circle not closed (gap > pi/4)" for r in rows}))
        return _finish(res, spec, out_dir, validation_dir, pkg_root, log)
    H, L = cell["H"], cell["L"]
    res["unit_cell"] = cell

    log(f"[4-5/10] library and lens design (H = {H} um, L = {L} um)")
    sizes = np.linspace(drc["min_feature_um"], L - drc["min_gap_um"], num["n_sizes"])
    robust = tol["sigma_nm"] > 0                 # sigma 0: nominal (complex-match) selection
    d = dz.design_lens(lam0, L, H, D, f, shape=spec["unit_cell"]["shape"], material=plat["material"],
                       M=num["M"], n_sub=plat["n_sub"], n_bg=plat["n_bg"], sizes=sizes,
                       mode="robust" if robust else "complex", refine=True,
                       sigma_nm=tol["sigma_nm"] if robust else None, certify=True,
                       sidewall_deg=fab["sidewall_deg"], residual=residual)
    lib = d["lib"]; conv = lib["convergence"]; ins = d["inside"]
    used = np.unique(np.round(d["size_map"][ins], 12))
    ok_sizes = np.round(np.asarray(conv["sizes"])[np.asarray(conv["ok"], bool)], 12)
    used_cert = bool(np.all(np.isin(used, ok_sizes)))
    cs = np.round(np.asarray(conv["sizes"]), 12); um = np.isin(cs, used)
    used_dphi = float(np.asarray(conv["d_phase"])[um].max()) if um.any() else None
    used_damp = float(np.asarray(conv["d_amp"])[um].max()) if um.any() else None
    res["library"] = {"M": lib["M"], "M_check": conv["M_check"], "n_sizes": len(lib["sizes"]),
                      "size_range_um": [float(lib["sizes"][0]), float(lib["sizes"][-1])],
                      "coverage_2pi": float(lib["coverage"]), "phase_gap_rad": float(d["phase_gap"]),
                      "resonances": [{k: float(r[k]) for k in ("center", "lo", "hi", "t_min")} for r in lib.get("resonances", [])],
                      "certificate": {"passed_all_sizes": bool(conv["passed"]),
                                      "used_max_d_phase_rad": used_dphi, "used_max_d_amp": used_damp,
                                      "max_d_phase_rad": conv["max_d_phase"], "max_d_amp": conv["max_d_amp"],
                                      "max_d_phase_resonance_rad": conv["max_d_phase_resonance"],
                                      "tol_phase": conv["tol_phase"], "tol_amp": conv["tol_amp"],
                                      "uncertified_um": [float(s) for s, o in zip(conv["sizes"], conv["ok"]) if not o],
                                      "used_sizes_certified": used_cert},
                      "refined": bool(lib.get("refined")),
                      "table": [{"size_um": float(s), "t": complex(t), "certified": bool(o)}
                                for s, t, o in zip(lib["sizes"], lib["t"], conv["ok"])]}
    res["design"] = {"D_um": float(d["D_lens"]), "f_um": f, "NA": float(d["NA"]), "n_pillars": int(ins.sum()),
                     "selection": "robust" if robust else "nominal (complex match, no size error)",
                     "sigma_nm": tol["sigma_nm"], "phase_offset_rad": float(d["offset"]),
                     "sizes_used_um": [float(s) for s in used]}

    vrec = find_validation_records(validation_dir, plat, lam0, H, L, fab["sidewall_deg"], residual,
                                   shape=spec["unit_cell"]["shape"])
    vrec["dir"] = _display_path(validation_dir, pkg_root) if validation_dir else None

    log("[6/10] performance (LPA) and error budget")
    a = dz.analyze_focus(d, nz=NZ)
    bud = budget.error_budget(d, vrec["V2"], dn=tol["index_dn"], bias_nm=tol["bias_nm"], sigma_nm=tol["sigma_nm"],
                              n_trial=tol["n_trial"], seed=tol["seed"], n_jobs=n_jobs)
    nm = bud["nominal"]
    assert abs(nm["z_focus"] - float(a["z_focus"])) < 1e-12 and abs(nm["strehl"] - float(a["strehl"])) < 1e-12
    v = dz.analyze_focus_vector(d, z=a["z_focus"])
    res["performance"] = {"model": ("LPA; on-axis values by the exact Rayleigh-Sommerfeld sum, focal plane by vector "
                                    "angular spectrum (Ex, Ey, Ez; y polarization); efficiencies are power-flow (S_z) ratios"),
                          "z_focus_um": nm["z_focus"], "fwhm_um": nm["fwhm"], "fwhm_par_um": nm["fwhm_par"],
                          "diffraction_fwhm_um": float(a["diffraction_fwhm"]), "strehl": nm["strehl"],
                          "eff_absolute": nm["eff_absolute"], "eff_relative": nm["eff_relative"],
                          "Ez_fraction": float(v["Ez_fraction"]),
                          "scalar": {"fwhm_um": float(a["fwhm"]), "eff_absolute": float(a["eff_absolute"]),
                                     "eff_relative": float(a["eff_relative"])},
                          "fresnel_number": float(a["fresnel_number"]),
                          "error_budget": {k: bud[k] for k in ("terms", "total", "model", "complete", "gaps",
                                                               "model_not_measured", "settings", "nominal")}}

    fv = spec["field_of_view"]
    if fv["angles_deg"]:
        log(f"  off-axis: RCWA at {len(fv['angles_deg']) - 1} oblique angles for {len(used)} sizes ({fv['pol']})")
        from . import angular
        cmp = angular.fov_compare(d, fv["angles_deg"], pol=fv["pol"], n_jobs=n_jobs)
        al = cmp["alib"]
        res["field_of_view"] = {"angles_deg": [float(x) for x in cmp["angles_deg"]], "pol": fv["pol"], "M": int(al["M"]),
                                "sensor_z_um": cmp["z0"], "grid_step_um": float(L) / 4,
                                "atoms": cmp["atoms"], "fixed": cmp["fixed"],
                                "mean_T": cmp["mean_T"],
                                "first_order_substrate_deg": al["first_order_substrate_deg"],
                                "first_order_exit_deg": al["first_order_exit_deg"]}
    else:
        res["field_of_view"] = None

    if res["field_of_view"] is not None:
        res["field_of_view"]["oblique_records"] = vrec["V1a"]

    res["performance_high_fidelity"] = high_fidelity(d, spec["high_fidelity"], log=log, validation_dir=validation_dir)

    log("[7/10] process window")
    sc = bud["scenarios"]; b = tol["bias_nm"]

    def row(m):
        return {"z_focus": m["z_focus"], "fwhm": m["fwhm"], "fwhm_par": m["fwhm_par"], "strehl": m["strehl"],
                "eff_absolute": m["eff_absolute"]}
    res["process_window"] = {
        "size_bias": [{"bias_nm": float(x), **row(bud["nominal"] if x == 0 else sc[f"bias_{x:+.1f}nm"])}
                      for x in (-b, -b / 2, 0.0, b / 2, b)],
        "size_bias_out_of_range": bud["out_of_range"],
        "random_size": None if "random" not in sc else {
            "sigma_nm": sc["random"]["sigma_nm"], "n_trial": sc["random"]["n_trial"], "seed": sc["random"]["seed"],
            "strehl_mean": sc["random"]["mean"]["strehl"], "strehl_p10": sc["random"]["p10"]["strehl"],
            "eff_mean": sc["random"]["mean"]["eff_absolute"], "eff_p10": sc["random"]["p10"]["eff_absolute"],
            "focus_mean": sc["random"]["mean"]["z_focus"], "focus_std": sc["random"]["std"]["z_focus"]},
        "index_shift": [{"dn": float(s_), **{k: sc[f"index_{s_:+.3f}"][k] for k in ("z_focus", "fwhm", "fwhm_par", "strehl",
                                                                                   "eff_absolute", "eff_relative")}}
                        for s_ in (-tol["index_dn"], tol["index_dn"])],
        "model": ("interpolated refined library for size errors; RCWA re-solve of the used sizes for the "
                  "index (pillar index only; a residual film keeps its index)")}

    log("[8/10] validation records")
    res["validation"] = vrec

    log("[9/10] fabrication files")
    gds_path = os.path.join(out_dir, "lens.gds")
    from .gds import layout_to_gds
    n_written = layout_to_gds(d["placements"], gds_path, cell_name=_cell_name(spec["name"]), timestamp=GDS_DATE)
    rule = drc_check(d["placements"], profile=drc, height=H)
    res["fabrication"] = {"gds": "lens.gds", "n_pillars_written": int(n_written), "layer": 1, "datatype": 0,
                          "layer_table": [{"layer": 1, "datatype": 0, "content": f"pillars, {plat['material']}, height {H} um"}],
                          "sidewall_deg": fab["sidewall_deg"], "residual": fab["residual"],
                          "drc": {k: rule[k] for k in ("ok", "n", "n_feature_viol", "n_gap_viol", "n_aspect_viol",
                                                        "worst_gap", "min_size", "worst_aspect")},
                          "drc_violations": rule["violations"][:20]}
    try:
        from .gds import read_gds_summary
        rb = read_gds_summary(gds_path)
        res["fabrication"]["gds_readback"] = {**rb, "matches": rb["polygons"] == n_written}
    except ImportError:
        res["fabrication"]["gds_readback"] = None

    checks = {"material_sourced": plat["sourced"] and not plat["approximate"],
              "library_certified": used_cert, "library_refined": bool(lib.get("refined")),
              "robust_selection": robust,
              "process_window": True, "drc_clean": bool(rule["ok"]),
              "unit_cell_fullwave": any(r["passed"] for r in res["validation"]["V1"]),
              "lens_fullwave": lens_fullwave_ok(res["validation"]["V2"], float(d["NA"])),
              "error_budget": bool(bud["complete"])}
    level, missing = trust_level(checks)
    res["trust"] = {"level": level, "checks": checks, "next_level_needs": missing}
    res["status"] = "ok"
    return _finish(res, spec, out_dir, validation_dir, pkg_root, log)


HF_Z = 0.05          # near-field plane above the pillar tops (um), as the FDTD V2 records


HF_GB_PER_SOLVE = 2.5     # measured: a k = 2 rim (PML) supercell with the film holds about 2.4 GB


def available_memory_gb():
    """Free physical memory in GB (Windows, Linux, macOS), None when unknown."""
    try:
        if os.name == "nt":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _MS(); m.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullAvailPhys / 2 ** 30
            return None
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 2 ** 20
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    except (OSError, ValueError, AttributeError):
        return None


def hf_workers(requested=0):
    """Parallel supercell solves for the high-fidelity step: the request, else
    min(3, cores - 1, free memory / 2.5 GB) - a rim (PML) supercell holds about 2.4 GB, and three
    of them on an 8 GB machine already page."""
    if requested and requested > 0:
        return int(requested)
    n = max(1, min(3, (os.cpu_count() or 2) - 1))
    gb = available_memory_gb()
    if gb is not None:
        n = max(1, min(n, int(gb // HF_GB_PER_SOLVE)))
    return n


def hf_cache_dir():
    """Solved neighbourhoods are kept between runs (identical ones recur across recipes of a
    platform and after an interruption): $RCWA_ODA_CACHE, else ~/.rcwa_metalens/odacache."""
    return os.environ.get("RCWA_ODA_CACHE") or os.path.join(os.path.expanduser("~"), ".rcwa_metalens", "odacache")


def high_fidelity(d, hf, log=print, n_jobs=None, validation_dir=None):
    """High-fidelity prediction, computed for every recipe (docs/oda.md): neighbour correction with
    the aperture film, sub-cell near field, rim cells in a non-periodic (PML) frame. Assumes an
    opaque aperture of radius D/2 + L/2 around the lens, as in the V2 FDTD records. Not used for
    the trust level or the error budget: it agrees with FDTD on eight lenses but is not converged
    in k (docs/oda.md). Returns None when disabled, a dict with "skipped" when
    the lens is too large, else the metrics with the LPA values for comparison and, when
    validation_dir holds neighbour_correction.json, the measured spread of this model against
    FDTD on the lenses with an NA at least this lens's NA (budget.hf_model_term)."""
    if not hf or not hf.get("enabled"):
        return None
    n_cells = int(np.asarray(d["inside"]).sum())
    if n_cells > hf["max_pillars"]:
        return {"skipped": f"{n_cells} pillars > max_pillars {hf['max_pillars']}: the number of distinct "
                           "neighbourhoods, and the time, grow with the pillar count (hours for 600-700 pillars on a "
                           "4-thread PC); raise high_fidelity.max_pillars to compute it"}
    import time
    from . import oda
    nj = hf_workers(hf.get("jobs", 0) if n_jobs is None else n_jobs)
    cdir = hf_cache_dir(); old = os.environ.get("RCWA_ODA_CACHE"); os.environ["RCWA_ODA_CACHE"] = cdir
    log(f"  high-fidelity prediction: neighbour correction k = {hf['k']}, Mc = {hf['Mc']}, {n_cells} pillars, "
        f"{nj} parallel solves, cache {cdir} (progress: rcwa-metalens monitor)")
    t0 = time.time()
    L = float(d["L"]); u = int(hf["subsample"])
    try:
        o = oda.oda_field(d, k=int(hf["k"]), Mc=float(hf["Mc"]), z=HF_Z, n_jobs=nj, aperture_radius=d["D_lens"] / 2 + L / 2,
                          include_rim=True, subsample=u, pml_cells=1, pml_scope="rim",
                          run_label=f"recipe high-fidelity prediction ({n_cells} pillars)")
    finally:
        if old is None:
            os.environ.pop("RCWA_ODA_CACHE", None)
        else:
            os.environ["RCWA_ODA_CACHE"] = old
    F = o["fine"]; dd = {**d, "E0": F, "L": L / u}
    a = dz.analyze_focus(dd, u=1, nz=NZ)
    v = dz.analyze_focus_vector(dd, u=1, z=a["z_focus"])
    lens = np.kron(np.pad(np.asarray(d["inside"], bool), o["pad"]), np.ones((u, u), bool))
    return {"model": ("neighbour correction (overlapping domains, k = %d, Mc = %g) with the aperture film, sub-cell "
                      "near field at z = %.2f um, rim cells in a PML frame; not converged in k, so not used for the "
                      "trust level or the error budget (docs/oda.md)" % (hf["k"], hf["Mc"], HF_Z)),
            "settings": dict(hf), "aperture_radius_um": float(d["D_lens"] / 2 + L / 2),
            "z_focus_um": float(a["z_focus"]) + HF_Z, "fwhm_um": float(v["fwhm_perp"]), "fwhm_par_um": float(v["fwhm_par"]),
            "eff_relative": float(v["eff_relative_Sz"]),
            "rim_power_share": float(np.sum(np.abs(F[~lens]) ** 2) / np.sum(np.abs(F) ** 2)),
            "n_solves": int(o["n_solves"]), "seconds": round(time.time() - t0, 1), "parallel_solves": nj,
            "validation": _hf_validation_text(validation_dir, float(d["NA"]))}


def _hf_validation_text(vdir, NA):
    from . import budget
    t = budget.hf_model_term(vdir, NA=NA)
    if t is None:
        return "no FDTD comparison of this model at an NA of at least %.3f" % NA
    m, lm = t["metrics"], t["lpa_metrics"]

    def pc(x):
        return "-" if x is None else "%.1f %%" % (100 * x["max_abs"])
    eff = "-" if m["eff_relative"] is None else "%.3f" % m["eff_relative"]["max_abs"]
    leff = "-" if lm["eff_relative"] is None else "%.3f" % lm["eff_relative"]["max_abs"]
    return ("against FDTD on %d small lenses with NA >= %.3f (%d run after the method was fixed; docs/oda.md), "
            "largest deviation: focus %s, FWHM %s / %s, relative efficiency %s (LPA on the same lenses: %s, %s / %s, %s)"
            % (len(t["files"]), NA, t["n_independent"], pc(m["z_focus"]), pc(m["fwhm"]), pc(m["fwhm_par"]), eff,
               pc(lm["z_focus"]), pc(lm["fwhm"]), pc(lm["fwhm_par"]), leff))


def _hf_section(h, pf):
    if h is None:
        return ""
    if "skipped" in h:
        return f"### High-fidelity prediction (neighbour correction)\n\nNot computed: {h['skipped']}.\n"
    rows = [("Focus (um)", pf["z_focus_um"], h["z_focus_um"], "%.3f"),
            ("FWHM perp. to E (nm)", pf["fwhm_um"] * 1000, h["fwhm_um"] * 1000, "%.0f"),
            ("FWHM par. to E (nm)", pf["fwhm_par_um"] * 1000, h["fwhm_par_um"] * 1000, "%.0f"),
            ("rel. efficiency", pf["eff_relative"], h["eff_relative"], "%.3f")]
    t = ["### High-fidelity prediction (neighbour correction)\n",
         f"{h['model']}. Opaque aperture of radius {h['aperture_radius_um']:.3f} um assumed. {h['validation']}. "
         f"{h['n_solves']} supercell solves, {h['seconds']:.0f} s.\n",
         "| | LPA | high fidelity |", "|---|---|---|"]
    t += [f"| {n} | {fmt % a} | {fmt % b} |" for n, a, b, fmt in rows]
    t.append(f"\nLight through the open rim between the cell grid and the aperture: {h['rim_power_share']*100:.1f} % of the near-field power.\n")
    return "\n".join(t)


def _display_path(path, root):
    """path relative to root for the report; the absolute path when that is impossible (on
    Windows a path on another drive has no relative form) or leaves root."""
    try:
        rel = os.path.relpath(path, root)
    except ValueError:
        return os.path.abspath(path)
    return os.path.abspath(path) if rel.startswith("..") else rel.replace(os.sep, "/")


def _cell_name(name):
    import re
    s = re.sub(r"[^A-Za-z0-9_]", "_", name).upper()[:24]
    return s or "METALENS"


def _finish(res, spec, out_dir, validation_dir, pkg_root, log):
    from . import __version__
    log("[10/10] report and manifest")
    with open(os.path.join(out_dir, "recipe.json"), "w", encoding="utf-8", newline="\n") as fjs:
        json.dump(_jsonable(res), fjs, indent=1, sort_keys=True)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8", newline="\n") as fmd:
        fmd.write(render_report(res))
    outputs = {}
    for fn in sorted(os.listdir(out_dir)):
        if fn != "manifest.json" and os.path.isfile(os.path.join(out_dir, fn)):
            outputs[fn] = _sha256_file(os.path.join(out_dir, fn))
    commit, dirty = _git_state(pkg_root)
    import scipy
    plat = res.get("platform", {})
    manifest = {"schema": SCHEMA, "name": spec["name"], "status": res["status"],
                "trust_level": res.get("trust", {}).get("level"),
                "code": {"package_version": __version__, "git_commit": commit, "git_dirty": dirty},
                "environment": {"python": _platform.python_version(), "numpy": np.__version__,
                                "scipy": scipy.__version__, "platform": _platform.platform()},
                "spec": spec, "spec_sha256": _sha256_json(spec),
                "material_data": {"material": plat.get("material"), "file": plat.get("data_file"),
                                  "sha256": plat.get("data_sha256"), "license": plat.get("license")},
                "validation_records": [{"file": r["file"], "sha256": r["sha256"]}
                                       for k in ("V1", "V2") for r in res.get("validation", {}).get(k, [])],
                "outputs": outputs,
                "reproducibility": ("outputs are byte-identical for the same spec, code commit and "
                                    "environment (checked with a warm and an empty library cache and "
                                    "with 1 and 2 worker processes); created_utc is the only field "
                                    "that changes between runs"),
                "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8", newline="\n") as fm:
        json.dump(_jsonable(manifest), fm, indent=1, sort_keys=True)
    log(f"recipe written to {out_dir} (status {res['status']}, trust {manifest['trust_level']})")
    return res


# --------------------------------------------------------------------------- report
def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


_BUDGET_COLS = [("numerical_rcwa", "RCWA M+2"), ("numerical_prop", "FFT window"), ("material", "film index"),
                ("fabrication_bias", "size bias"), ("fabrication_random", "random size"), ("model", "model (V2)")]
_METRIC_ROWS = [("z_focus", "focus", "um", 1.0), ("fwhm", "FWHM perp.", "nm", 1000.0),
                ("fwhm_par", "FWHM par.", "nm", 1000.0), ("strehl", "Strehl", "", 1.0),
                ("eff_absolute", "abs. efficiency", "", 1.0), ("eff_relative", "rel. efficiency", "", 1.0)]


def _budget_section(eb):
    """Error-budget table (roadmap T2) for the report."""
    out = ["### Error budget (T2)\n",
           "Each term is the largest deviation from the nominal value over its scenarios (half-width of a range, "
           "not a standard deviation); total = root sum of squares (independent terms), worst case = linear sum.\n",
           "| metric | nominal | " + " | ".join(c for _, c in _BUDGET_COLS) + " | total (RSS) | worst case |",
           "|---|---|" + "---|" * len(_BUDGET_COLS) + "---|---|"]
    for key, name, unit, sc in _METRIC_ROWS:
        cells = []
        for col, _ in _BUDGET_COLS:
            t = eb["terms"].get(col)
            v = None if t is None else t.get(key)
            cells.append("not measured" if (col == "model" and v is None and eb["model"] is not None)
                         else "unknown" if v is None else f"{v * sc:.3f}" if unit != "nm" else f"{v * sc:.1f}")
        tot = eb["total"][key]
        fmt = (lambda v: f"{v * sc:.1f}") if unit == "nm" else (lambda v: f"{v * sc:.3f}")
        out.append(f"| {name}{' (' + unit + ')' if unit else ''} | {fmt(eb['nominal'][key])} | " + " | ".join(cells)
                   + f" | {fmt(tot['rss'])} | {fmt(tot['linear'])} |")
    st = eb["settings"]
    out.append(f"\nScenarios: RCWA M = {st['M_check'] - 2} vs {st['M_check']}; FFT window pad {st['fft_pad_check']:.0f}; "
               f"film index +-{st['dn']}; size bias +-{st['bias_nm']} and +-{st['bias_nm'] / 2} nm; random size error "
               f"sigma {st['sigma_nm']} nm ({st['n_trial']} trials, seed {st['seed']}).")
    m = eb["model"]
    if m is not None:
        parts = []
        for key, name, _, _ in _METRIC_ROWS:
            mm = m["metrics"].get(key)
            if mm:
                parts.append(f"{name} {mm['mean_signed'] * 100:+.1f} %" if mm["relative"] else f"{name} {mm['mean_signed']:+.3f}")
        out.append(f"Model term from {', '.join(f'`{x}`' for x in m['files'])} (lens NA {m['record_NA']:.3f} >= this lens): "
                   f"mean FDTD - LPA: {'; '.join(parts)} (negative: the full-wave value is smaller). The budget uses "
                   "the largest magnitude; a sign that is the same in every record is a systematic offset.")
        if eb["model_not_measured"]:
            out.append("No FDTD comparison exists for " + ", ".join(eb["model_not_measured"]) + ": their model term is not measured.")
    for g in eb["gaps"]:
        out.append(f"Gap: {g}.")
    lower = [name for key, name, _, _ in _METRIC_ROWS if eb["terms"]["model"].get(key) is None]
    if lower:
        out.append("**The totals of " + ", ".join(lower) + " leave out the model term (unknown or not measured): "
                   "they are lower bounds of the uncertainty, not estimates of it.**")
    out.append(f"\nBudget complete for trust level T2: {'yes' if eb['complete'] else '**no**'}.\n")
    return "\n".join(out)


def _fov_section(fv):
    out = [f"### Off-axis (field angles, {fv['pol']}, flat sensor at the normal-incidence focus z = {fv['sensor_z_um']:.3f} um)\n",
           "| angle (deg) | mean pillar T | rel. peak, angle-dependent atoms | rel. peak, fixed response | "
           "FWHM (nm), atoms | spot x (um), atoms | distortion (%) |", "|---|---|---|---|---|---|---|"]
    for k, a in enumerate(fv["angles_deg"]):
        A, F = fv["atoms"], fv["fixed"]
        out.append(f"| {a:.1f} | {fv['mean_T'][k]:.3f} | {A['rel_peak'][k]:.3f} | {F['rel_peak'][k]:.3f} | "
                   f"{A['fwhm'][k] * 1000:.0f} | {A['x_peak'][k]:.3f} | {A['distortion_pct'][k]:+.1f} |")
    a_sub = fv["first_order_substrate_deg"]
    out.append(f"\nAngle-dependent atoms: every used size solved with RCWA (M = {fv['M']}) at each angle (rcwa/angular.py); "
               "fixed response: the normal-incidence library with the tilt phase only (the former assumption). "
               "Relative peak = peak intensity / normal-incidence peak; spot position and distortion resolved to "
               f"the FFT grid step {fv['grid_step_um'] * 1000:.0f} nm.")
    if a_sub is not None:
        out.append(f"A first diffraction order of the period propagates in the substrate above {a_sub:.1f} deg "
                   "(reflected); its power is missing from the transmitted zeroth order.")
    for r in fv.get("oblique_records", []):
        out.append(f"Oblique unit-cell FDTD record `{r['file']}` ({r['pol']}, {', '.join(f'{a:g}' for a in r['angles_deg'])} deg): "
                   f"{'passed' if r['passed'] else 'FAILED'}; max |dt| {_f(r['max_d_amp'], 4)}, max dphase {_f(r['max_d_phase_rad'], 3)} rad.")
    if not fv.get("oblique_records"):
        out.append("No oblique unit-cell FDTD record exists for this platform.")
    out.append("These off-axis lens numbers carry no error budget: the full-wave lens check (V2) was done at normal "
               "incidence only.\n")
    return "\n".join(out)


def _candidate_table(rows, chosen):
    out = ["| H (um) | L (um) | meets limits | coverage (x 2pi) | phase gap (rad) | deep resonances | robust FOM | note |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r.get("feasible"):
            note = r.get("reason", "")
        elif r["max_phase_gap"] > np.pi / 4:
            note = "phase circle not closed (gap > pi/4)"
        else:
            note = "**chosen**" if chosen is not None and (r["H"], r["L"]) == (chosen["H"], chosen["L"]) else ""
        out.append(f"| {r['H']} | {r['L']} | {'yes' if r.get('feasible') else 'no'} | {_f(r.get('coverage_2pi'), 2)} | "
                   f"{_f(r.get('max_phase_gap'))} | {r.get('n_deep_resonances', 'n/a')} | {_f(r.get('fom_robust'))} | {note} |")
    return "\n".join(out)


def render_report(res):
    """Markdown report. Section numbers follow the plan's R1-R10; the trust level comes first."""
    s = res["spec"]; L_ = []
    w = L_.append
    w(f"# Recipe: {s['name']}\n")
    if res["status"] == "infeasible":
        w("**Status: INFEASIBLE** - no unit cell meets the specification.\n")
        w(f"Reason: {res['reason']}\n")
        w("\n## R2 Unit-cell candidates\n")
        w(_candidate_table(res["unit_cell_candidates"], None))
        w("")
        return "\n".join(L_) + "\n"
    t = res["trust"]; p = res["platform"]; u = res["unit_cell"]; lb = res["library"]; dg = res["design"]
    pf = res["performance"]; pw = res["process_window"]; fb = res["fabrication"]; va = res["validation"]
    w(f"## R9 Trust level: **{t['level']}**\n")
    w("| Requirement | Met |\n|---|---|")
    for k, v in t["checks"].items():
        w(f"| {CHECK_TEXT[k]} | {'yes' if v else '**no**'} |")
    w(f"\nNext level needs: {', '.join(t['next_level_needs'])}.\n")
    w("Levels (plan section 7): T0 concept; T1 numerically verified; T2 full-wave verified with an "
      "error budget; T3 calibrated with fabrication data (never assigned by this pipeline).\n")
    w("## Specification\n")
    w(f"Wavelength {s['wavelength_um']} um; lens D = {s['lens']['diameter_um']} um, f = {s['lens']['focal_um']} um; "
      f"material {s['material']} on {s['substrate']}; DRC profile `{s['fabrication']['drc_profile']}`.\n")
    w("## R1 Platform\n")
    w(f"* Pillar: {p['material']}, n = {p['n'].real:.4f} + {p['n'].imag:.2e}i at {s['wavelength_um']} um "
      f"({'sourced' if p['sourced'] else 'NOT sourced'}{', approximate table' if p['approximate'] else ''}).")
    if p["references"]:
        w(f"* Reference: {str(p['references'])[:300]}")
    if p["license"]:
        w(f"* Data license: {p['license']}; file {p['data_file']} (sha256 {str(p['data_sha256'])[:16]}...)")
    w(f"* Substrate: {p['substrate']}, n = {p['n_sub']:.4f}; exit medium {p['medium']} (n = 1).\n")
    w("## R2 Unit cell\n")
    w(f"* Shape {s['unit_cell']['shape']}, height H = {u['H']} um, period L = {u['L']} um, "
      f"sidewall {s['fabrication']['sidewall_deg']} deg, residual film {s['fabrication']['residual'] or 'none'}.")
    if s["unit_cell"]["shape"] == "square":
        w("* Square pillars are modelled with sharp corners; lithography and etching round them (radius typically "
          "tens of nm), which is not modelled - a corner-rounding study or a full-wave check of the fabricated profile "
          "is advised.")
    w(f"* Size range {lb['size_range_um'][0]*1000:.0f}-{lb['size_range_um'][1]*1000:.0f} nm "
      f"(min feature {res['drc_profile']['min_feature_um']*1000:.0f} nm, min gap {res['drc_profile']['min_gap_um']*1000:.0f} nm); "
      f"aspect ratio {u['aspect']:.1f} (limit {res['drc_profile']['max_aspect']}).")
    w(f"* Robust FOM {u['fom_robust']:.3f} (nominal {u['fom_nominal']:.3f}); highest NA the period samples "
      f"{u['na_max_sampling']:.3f}; lens NA {dg['NA']:.3f}.")
    if len(res["unit_cell_candidates"]) > 1:
        w(f"* Chosen among {len(res['unit_cell_candidates'])} candidates by `recipe.recommend`: phase gap <= pi/4, "
          "robust FOM within 0.01 of the best, then fewest deep resonances (|t| < 0.5), then highest samplable NA.\n")
        w(_candidate_table(res["unit_cell_candidates"], u))
    w("")
    c = lb["certificate"]
    w("## R3 Library\n")
    w(f"* {lb['n_sizes']} sizes (refined: {lb['refined']}), RCWA M = {lb['M']}, phase coverage "
      f"{lb['coverage_2pi']:.2f} x 2pi, largest phase gap {lb['phase_gap_rad']:.3f} rad among usable sizes.")
    w(f"* Convergence certificate (M = {lb['M']} vs {lb['M_check']}, tolerances {c['tol_phase']} rad and "
      f"{c['tol_amp']} in |t|): on the sizes the lens uses the largest change is {_f(c['used_max_d_phase_rad'], 4)} rad "
      f"and {_f(c['used_max_d_amp'], 4)} in |t|; over the whole library outside resonances {c['max_d_phase_rad']:.4f} rad and "
      f"{c['max_d_amp']:.4f} (sizes that fail are excluded below). The M vs M+2 change estimates the "
      "truncation error; it is not a bound.")
    if c["uncertified_um"]:
        w(f"* Not certified, excluded from the design: {', '.join(f'{x*1000:.1f}' for x in c['uncertified_um'])} nm.")
    if lb["resonances"]:
        w("* Resonances: " + "; ".join(f"{r['center']*1000:.1f} nm (|t| min {r['t_min']:.2f})" for r in lb["resonances"]))
    w(f"* All sizes used by the lens are certified: {'yes' if c['used_sizes_certified'] else '**no**'}.\n")
    w("## R4 Design\n")
    w(f"* D = {dg['D_um']:.3f} um (snapped to the lattice), f = {dg['f_um']} um, NA = {dg['NA']:.3f}, "
      f"{dg['n_pillars']} pillars, {len(dg['sizes_used_um'])} distinct sizes.")
    w(f"* Selection: {'robust rule for a ' + str(dg['sigma_nm']) + ' nm size error' if dg['selection'] == 'robust' else dg['selection']}; "
      "hyperbolic phase.\n")
    w("## R5 Performance (locally periodic approximation)\n")
    w("| Focus (um) | FWHM perp. / par. to E (nm) | diffraction FWHM (nm) | Strehl | abs. efficiency | rel. efficiency |\n|---|---|---|---|---|---|")
    w(f"| {pf['z_focus_um']:.3f} | {pf['fwhm_um']*1000:.0f} / {pf['fwhm_par_um']*1000:.0f} | {pf['diffraction_fwhm_um']*1000:.0f} | "
      f"{pf['strehl']:.3f} | {pf['eff_absolute']:.3f} | {pf['eff_relative']:.3f} |")
    sc_ = pf["scalar"]
    w(f"\nFocal plane by vector propagation (y polarization; |Ez|^2 is {pf['Ez_fraction']*100:.1f} % of the plane's |E|^2). "
      "Efficiencies are power-flow ratios: S_z through the disk of radius 3 x FWHM / incident power (absolute) or / power "
      f"transmitted by the lens (relative). Scalar model for comparison: FWHM {sc_['fwhm_um']*1000:.0f} nm, absolute "
      f"{sc_['eff_absolute']:.3f}, relative {sc_['eff_relative']:.3f} (|E_y|^2 over the computation window).")
    w(f"\nFresnel number {pf['fresnel_number']:.2f}" + (" (small: the intensity maximum lies before f)" if pf["fresnel_number"] < 5 else "") + ".")
    w("")
    if pf["error_budget"] is None:
        w("Error budget: **not computed**; the numbers above carry no error bars.\n")
    else:
        w(_budget_section(pf["error_budget"]))
    if res.get("performance_high_fidelity") is not None:
        w(_hf_section(res["performance_high_fidelity"], pf))
    if res.get("field_of_view"):
        w(_fov_section(res["field_of_view"]))
    w("## R6 Process window\n")
    w("| size bias (nm) | focus (um) | FWHM perp. / par. (nm) | Strehl | abs. efficiency |\n|---|---|---|---|---|")
    for r in pw["size_bias"]:
        w(f"| {r['bias_nm']:+.1f} | {r['z_focus']:.3f} | {r['fwhm']*1000:.0f} / {r['fwhm_par']*1000:.0f} | {r['strehl']:.3f} | {r['eff_absolute']:.3f} |")
    if pw["random_size"]:
        rr = pw["random_size"]
        w(f"\nRandom size error sigma = {rr['sigma_nm']} nm ({rr['n_trial']} trials, seed {rr['seed']}): focus "
          f"{rr['focus_mean']:.3f} +- {rr['focus_std']:.3f} um, Strehl mean {rr['strehl_mean']:.3f} (p10 {rr['strehl_p10']:.3f}), "
          f"efficiency mean {rr['eff_mean']:.3f} (p10 {rr['eff_p10']:.3f}).")
    w("\n| film index shift dn | focus (um) | Strehl | abs. efficiency |\n|---|---|---|---|")
    for r in pw["index_shift"]:
        w(f"| {r['dn']:+.3f} | {r['z_focus']:.3f} | {r['strehl']:.3f} | {r['eff_absolute']:.3f} |")
    if pw["size_bias_out_of_range"] > 0:
        w(f"\n{pw['size_bias_out_of_range']*100:.1f} % of the pillars leave the library range at the largest bias "
          "(their response is clamped to the end of the library).")
    w(f"\nModel: {pw['model']}.\n")
    w("## R7 Fabrication files\n")
    dr = fb["drc"]
    w(f"* `lens.gds`: {fb['n_pillars_written']} pillars, layer {fb['layer']}/{fb['datatype']} "
      f"({fb['layer_table'][0]['content']}); hierarchical, fixed date for reproducibility.")
    if fb.get("gds_readback"):
        w(f"* Read back: {fb['gds_readback']['polygons']} polygons (matches: {fb['gds_readback']['matches']}).")
    w(f"* DRC (`{s['fabrication']['drc_profile']}`): {'clean' if dr['ok'] else '**violations**'} - smallest pillar "
      f"{dr['min_size']*1000:.1f} nm, smallest gap {dr['worst_gap']*1000:.1f} nm, largest aspect ratio {dr['worst_aspect']:.1f}; "
      f"{dr['n_feature_viol']} feature, {dr['n_gap_viol']} gap, {dr['n_aspect_viol']} aspect violations.\n")
    w("## R8 Validation records\n")
    if va["skipped_geometry"]:
        w("No record applies: the existing records are for vertical pillars without a residual film.\n")
    elif not va["V1"] and not va["V2"]:
        w(f"No full-wave record matches this platform (searched `{va['dir']}`).\n")
    for r in va["V1"]:
        w(f"* V1 unit cell `{r['file']}`: {'passed' if r['passed'] else 'FAILED'}; on the {r['n_judged']} judged of "
          f"{r['n_sizes']} sizes max |dt| {_f(r['max_d_amp'], 4)}, max dphase {_f(r['max_d_phase_rad'], 3)} rad "
          f"({r['fdtd_steps']} FDTD steps/wavelength).")
    for r in va["V2"]:
        eff = (f"relative efficiency (power flow) {_f(r['lpa_eff_relative'])} vs {_f(r['fdtd_eff_relative'])}"
               if r["fdtd_eff_relative"] is not None else
               "relative efficiency: no power-flow comparison in this record (its |E|^2 values used different "
               "integration windows and are not used)")
        w(f"* V2 lens `{r['file']}` (D {r['D']:.2f} um, f {r['f']} um, {r['steps']} steps/wavelength): "
          f"{'passed' if r['passed'] else 'not passed'}; focus LPA {_f(r['lpa_focus'])} vs FDTD {_f(r['fdtd_focus'])} um; {eff}.")
    w("\nThe records validate the platform (material, wavelength, H, L, substrate), not this particular lens.\n")
    w("## R10 Traceability\n")
    w("`manifest.json` holds the code version and commit, the normalized specification and its hash, the "
      "material data hash, the validation record hashes and the hashes of every output file.\n")
    return "\n".join(L_) + "\n"
