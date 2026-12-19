"""Recipe pipeline (roadmap S1-S3): specification checks, trust-level rules, validation-record
matching, reproducible GDS, and one end-to-end run checked for byte-identical output."""
import copy
import datetime
import hashlib
import json
import os

import numpy as np
import pytest

from rcwa import recipe_run as rr

BASE = {"name": "t", "wavelength_um": 0.633, "material": "TiO2_Siefke",
        "lens": {"diameter_um": 4.0, "focal_um": 6.0},
        "unit_cell": {"height_um": 0.60, "period_um": 0.375},
        "high_fidelity": {"enabled": False}}     # minutes per run; covered by test_recipe_with_high_fidelity_default


def _spec(**changes):
    s = copy.deepcopy(BASE)
    for k, v in changes.items():
        sec, _, key = k.partition("__")
        if key:
            s.setdefault(sec, {})[key] = v
        elif v is None:
            s.pop(sec, None)
        else:
            s[sec] = v
    return s


def test_spec_defaults_and_normalization():
    s = rr.load_spec(BASE)
    assert s["substrate"] == "SiO2_Malitson" and s["unit_cell"]["shape"] == "circle"
    assert s["fabrication"]["drc_profile"] == "recipe_search_default" and s["fabrication"]["sidewall_deg"] == 90.0
    assert s["tolerance"] == {"sigma_nm": 3.0, "bias_nm": 4.0, "index_dn": 0.02, "n_trial": 10, "seed": 0}
    assert s["numerics"] == {"M": 9, "n_sizes": 20}
    assert s["high_fidelity"] == {"enabled": False, "k": 2, "Mc": 2.0, "subsample": 16, "max_pillars": 1500, "jobs": 0}
    d = {k: v for k, v in BASE.items() if k != "high_fidelity"}
    assert rr.load_spec(d)["high_fidelity"]["enabled"] is True           # part of every recipe by default
    assert isinstance(s["lens"]["diameter_um"], float)
    assert BASE["lens"] == {"diameter_um": 4.0, "focal_um": 6.0}           # input not modified


@pytest.mark.parametrize("changes, words", [
    ({"wavelength_um": None}, "missing required key wavelength_um"),
    ({"lens__focal": 6.0}, "unknown key(s) lens.focal"),
    ({"colour": "red"}, "unknown key(s) colour"),
    ({"wavelength_um": "0.633"}, "expected a number"),
    ({"wavelength_um": True}, "expected a number"),
    ({"high_fidelity": {"enabled": "yes"}}, "expected true or false"),
    ({"tolerance": {"n_trial": 2.5}}, "expected an integer"),
    ({"wavelength_um": -1.0}, "must be > 0"),
    ({"tolerance": {"sigma_nm": -1.0}}, "sigma_nm must be >= 0"),
    ({"fabrication": {"sidewall_deg": 30.0}}, "sidewall_deg"),
    ({"unit_cell": {"height_um": 0.6}}, "needs both height_um and period_um"),
    ({"unit_cell": None}, "no unit cell"),
    ({"search": {"height_um": [0.6], "period_um": [0.35]}}, "either unit_cell"),
    ({"unit_cell": {"shape": "star"}}, "unit_cell.shape"),
    ({"unit_cell": {"shape": "cross", "height_um": 0.6, "period_um": 0.375}}, "unit_cell.shape"),
    ({"fabrication": {"residual": ["TiO2_Siefke"]}}, "residual must be"),
    ({"field_of_view": {"angles_deg": [10, 95]}}, "angles_deg must be in [0, 90)"),
    ({"field_of_view": {"angles_deg": [10], "pol": "XY"}}, "field_of_view.pol"),
    ({"field_of_view": {"angles_deg": ["ten"]}}, "expected a number"),
])
def test_spec_refuses_bad_input(changes, words):
    with pytest.raises(rr.SpecError) as e:
        rr.load_spec(_spec(**changes))
    assert words in str(e.value)


def test_spec_field_of_view_normalized():
    s = rr.load_spec(_spec(field_of_view={"angles_deg": [20, 10, 10]}))
    assert s["field_of_view"] == {"angles_deg": [0.0, 10.0, 20.0], "pol": "TE"}      # 0 added, sorted, unique
    assert rr.load_spec(BASE)["field_of_view"] == {"angles_deg": None, "pol": "TE"}


def test_spec_from_yaml(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("name: y\nwavelength_um: 0.633\nmaterial: TiO2_Siefke\nlens: {diameter_um: 4, focal_um: 6}\n"
                 "search: {height_um: [0.5, 0.6], period_um: [0.35]}\n", encoding="utf-8")
    s = rr.load_spec(str(p))
    assert s["search"]["height_um"] == [0.5, 0.6] and s["unit_cell"]["height_um"] is None


def test_platform_wavelength_range_and_substrate():
    p = rr.platform_info("TiO2_Siefke", "SiO2_Malitson", 0.633)
    assert p["sourced"] and not p["approximate"] and len(p["data_sha256"]) == 64
    assert abs(p["n_sub"] - 1.4570) < 1e-3 and p["n_bg"] == 1.0
    assert rr.platform_info("TiO2_Siefke", "air", 0.633)["n_sub"] == 1.0
    assert not rr.platform_info("TiO2_t", "air", 0.633)["sourced"]       # built-in approximate table
    with pytest.raises(rr.SpecError):
        rr.platform_info("TiO2_t", "air", 1.5)                            # table covers 0.45-0.70 um


def test_trust_level_rules():
    t1 = ["material_sourced", "library_certified", "library_refined", "robust_selection",
          "process_window", "drc_clean"]
    t2 = ["unit_cell_fullwave", "lens_fullwave", "error_budget"]
    all_ok = {k: True for k in t1 + t2}
    assert rr.trust_level(all_ok)[0] == "T2"                 # T3 needs fabrication data: never assigned
    assert "fabrication_calibration" in rr.trust_level(all_ok)[1][0]
    for k in t1:
        lvl, miss = rr.trust_level({**all_ok, k: False})
        assert lvl == "T0" and miss == [k]
    for k in t2:
        lvl, miss = rr.trust_level({**all_ok, k: False})
        assert lvl == "T1" and miss == [k]
    assert set(rr.CHECK_TEXT) == set(t1 + t2)


def test_validation_record_matching(tmp_path):
    plat = {"material": "TiO2_Siefke", "n_sub": 1.457}
    v1 = {"passed": True, "material": "TiO2_Siefke", "lam0": 0.633, "H": 0.6, "L": 0.375, "n_sub": 1.457,
          "d_amp": [0.001, -0.05], "d_phase_rad": [0.01, 0.3], "judged": [True, False], "fdtd_steps": 20}
    recs = {"V1r_a.json": v1,
            "V1r_wrong_lam.json": {**v1, "lam0": 0.532},
            "V1r_wrong_sub.json": {**v1, "n_sub": 1.0},
            "V1r_no_lam.json": {k: v for k, v in v1.items() if k != "lam0"},
            "V2_a.json": {"passed": False, "material": "TiO2_Siefke", "lam0": 0.633, "H": 0.6, "L": 0.375,
                          "n_sub": 1.457, "D": 6.0, "f": 6.0, "steps": 15,
                          "lpa": {"z_focus": 5.17, "eff_relative": 0.93}, "fdtd": {"z_focus": 5.0, "eff_relative": 0.9}},
            "notes.json": {"passed": True}}
    for name, rec in recs.items():
        (tmp_path / name).write_text(json.dumps(rec), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    out = rr.find_validation_records(str(tmp_path), plat, 0.633, 0.6, 0.375)
    assert [r["file"] for r in out["V1"]] == ["V1r_a.json"] and [r["file"] for r in out["V2"]] == ["V2_a.json"]
    v = out["V1"][0]
    assert v["max_d_amp"] == pytest.approx(0.001) and v["max_d_phase_rad"] == pytest.approx(0.01)   # judged only
    assert v["n_judged"] == 1 and v["n_sizes"] == 2 and len(v["sha256"]) == 64
    assert out["V2"][0]["passed"] is False and out["V2"][0]["fdtd_focus"] == 5.0
    assert rr.find_validation_records(str(tmp_path), plat, 0.633, 0.6, 0.35)["V1"] == []
    tap = rr.find_validation_records(str(tmp_path), plat, 0.633, 0.6, 0.375, sidewall_deg=88.0)
    assert tap["skipped_geometry"] and tap["V1"] == [] and tap["V2"] == []
    assert rr.find_validation_records(None, plat, 0.633, 0.6, 0.375)["V1"] == []
    # an oblique unit-cell record (example 21, "V1a") is listed separately, never as a normal-incidence V1
    v1a = {"passed": True, "material": "TiO2_Siefke", "lam0": 0.633, "H": 0.6, "L": 0.375, "n_sub": 1.457,
           "fdtd_steps": 20, "angles": {"20": {"theta_deg": 20.0, "d_amp": [0.001, -0.019], "d_phase_rad": [0.05, -0.01]}}}
    (tmp_path / "V1a_x.json").write_text(json.dumps(v1a), encoding="utf-8")
    oa = rr.find_validation_records(str(tmp_path), plat, 0.633, 0.6, 0.375)
    assert [r["file"] for r in oa["V1a"]] == ["V1a_x.json"] and "V1a_x.json" not in [r["file"] for r in oa["V1"]]
    assert oa["V1a"][0]["max_d_amp"] == pytest.approx(0.019) and oa["V1a"][0]["angles_deg"] == [20.0]
    # the pillar shape must match; records without "shape" are circular
    (tmp_path / "V1r_sq.json").write_text(json.dumps({**v1, "shape": "square"}), encoding="utf-8")
    sq = rr.find_validation_records(str(tmp_path), plat, 0.633, 0.6, 0.375, shape="square")
    assert [r["file"] for r in sq["V1"]] == ["V1r_sq.json"] and sq["V2"] == []
    assert "V1r_sq.json" not in [r["file"] for r in rr.find_validation_records(str(tmp_path), plat, 0.633, 0.6, 0.375)["V1"]]


def test_repository_validation_records_have_the_match_keys():
    vdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation")
    for fn in sorted(os.listdir(vdir)):
        if fn.endswith(".json") and fn.startswith(("V1r", "V2")):
            rec = json.load(open(os.path.join(vdir, fn), encoding="utf-8"))
            assert all(k in rec for k in ("material", "lam0", "H", "L", "n_sub", "passed")), fn


def test_gds_fixed_timestamp_is_byte_identical(tmp_path):
    from rcwa.gds import layout_to_gds
    pl = [{"x": 0.0, "y": 0.0, "shape": "circle", "params": 0.1, "angle": 0.0},
          {"x": 0.35, "y": 0.0, "shape": "circle", "params": 0.2, "angle": 0.0}]
    t = datetime.datetime(2000, 1, 1)
    a, b = tmp_path / "a.gds", tmp_path / "b.gds"
    layout_to_gds(pl, str(a), timestamp=t); layout_to_gds(pl, str(b), timestamp=t)
    assert a.read_bytes() == b.read_bytes()
    c = tmp_path / "c.gds"; layout_to_gds(pl, str(c), timestamp=datetime.datetime(2001, 2, 3))
    assert c.read_bytes() != a.read_bytes() and len(c.read_bytes()) == len(a.read_bytes())


def test_infeasible_spec_writes_a_report(tmp_path):
    s = _spec(lens={"diameter_um": 20.0, "focal_um": 2.0})            # NA 0.98: L = 0.375 cannot sample it
    res = rr.run_recipe(s, str(tmp_path / "r"), validation_dir=None, log=lambda *a: None)
    assert res["status"] == "infeasible" and "cannot sample NA" in res["reason"]
    rep = (tmp_path / "r" / "report.md").read_text(encoding="utf-8")
    assert "INFEASIBLE" in rep and "cannot sample NA" in rep
    man = json.loads((tmp_path / "r" / "manifest.json").read_text(encoding="utf-8"))
    assert man["status"] == "infeasible" and man["trust_level"] is None and "report.md" in man["outputs"]


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_recipe_end_to_end_is_reproducible(tmp_path):
    """Small lens of the 633 nm reference recipe; no validation records (so T1 at most)."""
    logs = []
    a = rr.run_recipe(BASE, str(tmp_path / "a"), validation_dir=None, log=logs.append)
    assert any(m.startswith("[10/10]") for m in logs)
    assert a["status"] == "ok" and a["trust"]["level"] == "T1"
    ch = a["trust"]["checks"]
    assert all(ch[k] for k in ("material_sourced", "library_certified", "library_refined",
                               "robust_selection", "process_window", "drc_clean"))
    assert not ch["unit_cell_fullwave"] and not ch["lens_fullwave"] and not ch["error_budget"]
    assert a["library"]["certificate"]["used_sizes_certified"]
    assert a["library"]["certificate"]["used_max_d_phase_rad"] < 0.02
    lo, hi = a["library"]["size_range_um"]
    assert abs(lo - 0.06) < 1e-12 and abs(hi - 0.315) < 1e-12
    assert min(a["design"]["sizes_used_um"]) >= 0.06 - 1e-12
    fb = a["fabrication"]
    assert fb["drc"]["ok"] and fb["n_pillars_written"] == a["design"]["n_pillars"]
    if fb["gds_readback"] is not None:
        assert fb["gds_readback"]["matches"]
    pw = a["process_window"]
    assert [r["bias_nm"] for r in pw["size_bias"]] == [-4.0, -2.0, 0.0, 2.0, 4.0]
    zero = pw["size_bias"][2]                                     # unbiased = nominal, same focus scan
    assert zero["strehl"] == pytest.approx(a["performance"]["strehl"], abs=1e-12)
    assert zero["eff_absolute"] == pytest.approx(a["performance"]["eff_absolute"], abs=1e-12)
    assert [r["dn"] for r in pw["index_shift"]] == [-0.02, 0.02]
    p = a["performance"]
    assert 0.6 * 6.0 < p["z_focus_um"] < 6.2 and 0.5 < p["strehl"] <= 1.0 and 0.5 < p["eff_absolute"] < 1.0
    rep = (tmp_path / "a" / "report.md").read_text(encoding="utf-8")
    assert "Trust level: **T1**" in rep and "No full-wave record" in rep
    assert "Budget complete for trust level T2: **no**" in rep and "model term unknown" in rep
    eb = a["performance"]["error_budget"]
    assert not eb["complete"] and eb["model"] is None and all(v is None for v in eb["terms"]["model"].values())
    man = json.loads((tmp_path / "a" / "manifest.json").read_text(encoding="utf-8"))
    assert man["schema"] == rr.SCHEMA and man["spec_sha256"] == rr._sha256_json(rr.load_spec(BASE))
    assert set(man["outputs"]) == {"lens.gds", "recipe.json", "report.md"}
    for fn, h in man["outputs"].items():
        assert _sha(tmp_path / "a" / fn) == h
    rr.run_recipe(BASE, str(tmp_path / "b"), validation_dir=None, log=lambda *x: None)
    man_b = json.loads((tmp_path / "b" / "manifest.json").read_text(encoding="utf-8"))
    assert man_b["outputs"] == man["outputs"]                     # byte-identical outputs
    assert np.isfinite(json.loads((tmp_path / "a" / "recipe.json").read_text())["performance"]["fwhm_um"])


def test_recipe_without_size_error_is_nominal_and_t0(tmp_path):
    """sigma_nm = 0 is allowed: nominal selection, no random-error run, trust level T0 because the
    robust selection requirement of T1 is not met."""
    s = _spec(tolerance={"sigma_nm": 0.0})
    r = rr.run_recipe(s, str(tmp_path / "n"), validation_dir=None, log=lambda *a: None)
    assert r["status"] == "ok" and r["design"]["selection"].startswith("nominal")
    assert r["process_window"]["random_size"] is None
    assert r["trust"]["level"] == "T0" and r["trust"]["next_level_needs"] == ["robust_selection"]
    assert "nominal (complex match" in (tmp_path / "n" / "report.md").read_text(encoding="utf-8")


def test_model_term_from_v2_records():
    from rcwa import budget
    recs = [{"file": "a", "NA": 0.447, "lpa_focus": 5.0, "fdtd_focus": 4.9, "lpa_fwhm": 0.65, "fdtd_fwhm": 0.63,
             "lpa_eff_relative": 0.93, "fdtd_eff_relative": 0.90},
            {"file": "b", "NA": 0.452, "lpa_focus": 9.0, "fdtd_focus": 8.73, "lpa_fwhm": None, "fdtd_fwhm": 0.7,
             "lpa_eff_relative": 0.93, "fdtd_eff_relative": 0.91}]
    m = budget.model_term(recs, 0.30)
    assert m["files"] == ["a", "b"] and m["record_NA"] == 0.452
    assert m["metrics"]["z_focus"]["max_abs"] == pytest.approx(0.03) and m["metrics"]["z_focus"]["relative"]
    assert m["metrics"]["z_focus"]["mean_signed"] == pytest.approx(-0.025)
    assert m["metrics"]["fwhm"]["n"] == 1 and m["metrics"]["fwhm"]["max_abs"] == pytest.approx(0.02 / 0.65)
    assert m["metrics"]["eff_relative"]["max_abs"] == pytest.approx(0.03) and not m["metrics"]["eff_relative"]["relative"]
    assert budget.model_term(recs, 0.45)["files"] == ["b"]                 # NA 0.447 does not cover 0.45
    assert budget.model_term(recs, 0.60) is None                           # no record covers a higher NA
    assert budget.model_term([], 0.3) is None


def test_recipe_with_repository_records(tmp_path):
    """With the repository's validation records (633 nm TiO2 platform: V1 passed, V2 D 6 passed).
    T2 needs the model term of every measurable metric; the relative efficiency must come from the
    window-independent power-flow comparison, which records written before that analysis do not
    hold - then the recipe is T1 and the report says why. Budget arithmetic is checked either way."""
    vdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation")
    r = rr.run_recipe(BASE, str(tmp_path / "t2"), validation_dir=vdir, log=lambda *a: None)
    eb = r["performance"]["error_budget"]
    v2 = r["validation"]["V2"]
    sz = all(x["fdtd_eff_relative"] is not None and x["fdtd_fwhm_par"] is not None for x in v2)
    if sz:
        assert r["trust"]["level"] == "T2" and eb["complete"]
        assert set(eb["model_not_measured"]) == {"strehl", "eff_absolute"}
    else:
        assert r["trust"]["level"] == "T1" and r["trust"]["next_level_needs"] == ["error_budget"]
        assert not eb["complete"] and {"eff_relative", "fwhm_par"} <= set(eb["model_not_measured"])
        rep = (tmp_path / "t2" / "report.md").read_text(encoding="utf-8")
        assert "no power-flow comparison in this record" in rep and "Budget complete for trust level T2: **no**" in rep
    from rcwa import budget
    for k in budget.METRICS:
        vals = [t[k] for t in eb["terms"].values() if t is not None and t.get(k) is not None]
        assert eb["total"][k]["rss"] == pytest.approx(np.sqrt(np.sum(np.square(vals))), rel=1e-12)
        assert eb["total"][k]["linear"] == pytest.approx(np.sum(vals), rel=1e-12)
    pf = r["performance"]
    for k, key in (("z_focus", "z_focus_um"), ("fwhm", "fwhm_um"), ("fwhm_par", "fwhm_par_um"), ("strehl", "strehl"),
                   ("eff_absolute", "eff_absolute"), ("eff_relative", "eff_relative")):
        assert eb["nominal"][k] == pytest.approx(pf[key], rel=1e-12)
    assert eb["terms"]["numerical_prop"]["z_focus"] == 0.0 and eb["terms"]["numerical_prop"]["strehl"] == 0.0
    nom = eb["nominal"]; pw = r["process_window"]
    worst = max(abs(row["eff_absolute"] - nom["eff_absolute"]) for row in pw["size_bias"])
    assert eb["terms"]["fabrication_bias"]["eff_absolute"] == pytest.approx(worst, abs=1e-12)
    # only records whose lens NA is at least the recipe NA enter the model term (budget.model_term)
    used = [x for x in v2 if x["file"] in eb["model"]["files"]]
    assert used and all(x["NA"] + 1e-3 >= r["design"]["NA"] for x in used)
    rel = max(abs(x["fdtd_focus"] - x["lpa_focus"]) / x["lpa_focus"] for x in used)
    assert eb["terms"]["model"]["z_focus"] == pytest.approx(rel * nom["z_focus"], rel=1e-12)
    # vector focal plane: perpendicular FWHM equals the scalar one, the parallel one is wider
    assert pf["fwhm_um"] == pytest.approx(pf["scalar"]["fwhm_um"], rel=2e-3) and pf["fwhm_par_um"] > pf["fwhm_um"]


def test_display_path_handles_other_drives(monkeypatch, tmp_path):
    """CI found it: on Windows os.path.relpath raises ValueError for a path on another drive."""
    root = tmp_path / "pkg"; (root / "validation").mkdir(parents=True)
    assert rr._display_path(str(root / "validation"), str(root)) == "validation"
    assert rr._display_path(str(tmp_path / "elsewhere"), str(root)) == os.path.abspath(str(tmp_path / "elsewhere"))

    def boom(*a, **k):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")
    monkeypatch.setattr(rr.os.path, "relpath", boom)
    assert rr._display_path(str(root / "validation"), str(root)) == os.path.abspath(str(root / "validation"))


def test_square_pillars_are_polarization_independent():
    """C4-symmetric square pillar at normal incidence: x and y polarization see the same t."""
    from rcwa import design, solve_rcwa_2d
    n = design.pillar_index("TiO2_Siefke", 0.633)
    lay = design.pillar_layers("square", 0.22, 0.375, 0.6, 128, n, 1.0)
    ty = solve_rcwa_2d(0.633, 0, 0, 1.457 ** 2, 1.0, 0.375, 0.375, lay, 5, 5, pol=(0., 1.))
    tx = solve_rcwa_2d(0.633, 0, 0, 1.457 ** 2, 1.0, 0.375, 0.375, lay, 5, 5, pol=(1., 0.))
    assert abs(ty["ty"][ty["i0"]] - tx["tx"][tx["i0"]]) < 1e-10


def test_square_recipe_end_to_end(tmp_path):
    """A square-pillar recipe runs through the pipeline: certified library, DRC clean, GDS read back,
    only square-pillar records are taken for it, and the report flags the unmodelled corner rounding."""
    s = _spec(unit_cell={"shape": "square", "height_um": 0.60, "period_um": 0.375})
    vdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation")
    r = rr.run_recipe(s, str(tmp_path / "sq"), validation_dir=vdir, log=lambda *a: None)
    # only square records apply (no circular-pillar record is taken): the unit-cell record (40 steps)
    # and the small-lens grid-convergence pair (25 and 35 steps), so the recipe reaches T2
    assert r["validation"]["V1"] and all("square" in x["file"] for x in r["validation"]["V1"])
    assert len(r["validation"]["V2"]) == 2 and all("square" in x["file"] for x in r["validation"]["V2"])
    assert r["trust"]["checks"]["unit_cell_fullwave"] and r["trust"]["checks"]["lens_fullwave"]
    assert r["status"] == "ok" and r["trust"]["level"] == "T2"
    assert r["library"]["certificate"]["used_sizes_certified"] and r["fabrication"]["drc"]["ok"]
    if r["fabrication"]["gds_readback"] is not None:
        assert r["fabrication"]["gds_readback"]["matches"]
    assert r["library"]["coverage_2pi"] > 1.0
    rep = (tmp_path / "sq" / "report.md").read_text(encoding="utf-8")
    assert "sharp corners" in rep and "Shape square" in rep


@pytest.mark.slow
def test_high_fidelity_prediction_and_report_section():
    from rcwa import design as dz
    d = dz.design_lens(0.633, 0.35, 0.6, 1.4, 3.0, material="TiO2_t", n_sub=1.457, sizes=dz.default_sizes(0.35, 8))
    assert rr.high_fidelity(d, {"enabled": False}) is None
    sk = rr.high_fidelity(d, {"enabled": True, "k": 1, "Mc": 1.0, "subsample": 4, "max_pillars": 3})
    assert "skipped" in sk and "max_pillars" in sk["skipped"]
    h = rr.high_fidelity(d, {"enabled": True, "k": 1, "Mc": 1.0, "subsample": 4, "max_pillars": 800}, log=lambda *_: None)
    assert 0 < h["z_focus_um"] < 1.5 * 3.0 and 0 < h["eff_relative"] <= 1 and 0 < h["rim_power_share"] < 0.5
    pf = {"z_focus_um": 3.0, "fwhm_um": 0.5, "fwhm_par_um": 0.5, "eff_relative": 0.9}
    sec = rr._hf_section(h, pf)
    assert "High-fidelity prediction (neighbour correction)" in sec and "| Focus (um) |" in sec
    assert "Not computed" in rr._hf_section(sk, pf)


def test_hf_model_term_from_repository_records():
    """The high-fidelity model term reads validation/neighbour_correction.json against the V2
    records: all eight lenses pass V2 with it, and it is closer to FDTD than the LPA on focus."""
    from rcwa import budget
    vdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation")
    t = budget.hf_model_term(vdir)
    assert len(t["files"]) == 8 and t["n_independent"] == 3
    m, lm = t["metrics"], t["lpa_metrics"]
    assert all(m[k]["n"] == 8 for k in m)
    assert m["z_focus"]["max_abs"] < 0.03 and m["fwhm"]["max_abs"] < 0.05 and m["fwhm_par"]["max_abs"] < 0.05
    assert m["z_focus"]["max_abs"] < lm["z_focus"]["max_abs"] and m["eff_relative"]["max_abs"] < lm["eff_relative"]["max_abs"]
    t3 = budget.hf_model_term(vdir, NA=0.3)                  # only the NA 0.45 lenses apply
    assert len(t3["files"]) == 5
    assert budget.hf_model_term(vdir, NA=0.6) is None and budget.hf_model_term(None) is None
    assert "8 small lenses" in rr._hf_validation_text(vdir, 0.1)


def test_recipe_with_high_fidelity_default(tmp_path, monkeypatch):
    """A recipe without a high_fidelity section computes it (tiny lens, cheap settings), with the
    solve cache in the default place unless $RCWA_ODA_CACHE is set, and reports it in R5."""
    monkeypatch.setenv("RCWA_ODA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("RCWA_RUNS_DIR", str(tmp_path / "runs"))
    s = {k: v for k, v in BASE.items() if k != "high_fidelity"}
    s.update(name="hf", lens={"diameter_um": 1.5, "focal_um": 3.0},
             high_fidelity={"k": 1, "Mc": 1.0, "subsample": 4, "jobs": 1})
    r = rr.run_recipe(s, str(tmp_path / "hf"), validation_dir=None, log=lambda *a: None)
    h = r["performance_high_fidelity"]
    assert h is not None and "skipped" not in h and h["parallel_solves"] == 1
    assert 0 < h["z_focus_um"] < 6.0 and 0 < h["eff_relative"] <= 1
    assert os.listdir(tmp_path / "cache")                     # solved neighbourhoods kept
    rep = (tmp_path / "hf" / "report.md").read_text(encoding="utf-8")
    assert "### High-fidelity prediction (neighbour correction)" in rep
    assert os.environ["RCWA_ODA_CACHE"] == str(tmp_path / "cache")       # restored


def test_hf_workers_and_cache_dir(monkeypatch):
    assert rr.hf_workers(5) == 5 and 1 <= rr.hf_workers(0) <= 3
    gb = rr.available_memory_gb()
    assert gb is None or gb > 0
    monkeypatch.setattr(rr, "available_memory_gb", lambda: 3.0)
    assert rr.hf_workers(0) == 1                                    # 3 GB free: one solve at a time
    monkeypatch.delenv("RCWA_ODA_CACHE", raising=False)
    assert rr.hf_cache_dir().endswith(os.path.join(".rcwa_metalens", "odacache"))


def test_lens_fullwave_needs_no_failed_record_at_the_recipe_na():
    """Stricter V2 rule: a passed record at NA >= the recipe's, and no failed one there."""
    ok, bad = {"passed": True, "NA": 0.45}, {"passed": False, "NA": 0.44}
    assert rr.lens_fullwave_ok([ok], 0.40)
    assert not rr.lens_fullwave_ok([ok, bad], 0.40)          # the a-Si case: D 6 failed, D 10 passed
    assert rr.lens_fullwave_ok([ok, bad], 0.445)             # the failed lens has a lower NA than the recipe
    assert not rr.lens_fullwave_ok([ok], 0.5)                # no record reaches the recipe NA
    assert not rr.lens_fullwave_ok([], 0.2)
    assert not rr.lens_fullwave_ok([{"passed": False, "NA": None}, ok], 0.2)


def test_a_si_platform_is_not_t2_with_its_failed_records(tmp_path):
    """With the repository records an a-Si recipe at NA 0.3 stays below T2 (failed D 6 records)."""
    vdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation")
    s = {k: v for k, v in BASE.items()}
    s.update(name="asi", wavelength_um=0.94, material="aSi_Pierce", unit_cell={"height_um": 0.42, "period_um": 0.35},
             lens={"diameter_um": 4.0, "focal_um": 6.0})
    r = rr.run_recipe(s, str(tmp_path / "asi"), validation_dir=vdir, log=lambda *a: None)
    assert any(x["passed"] for x in r["validation"]["V2"]) and any(not x["passed"] for x in r["validation"]["V2"])
    assert r["trust"]["checks"]["lens_fullwave"] is False and r["trust"]["level"] != "T2"
