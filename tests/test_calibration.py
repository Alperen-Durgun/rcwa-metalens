"""Fabrication calibration ingest (rcwa/calibration.py, roadmap F4)."""
import numpy as np
import pytest

from rcwa import calibration as cal
from rcwa import design as dz


def _rows(slope, bias, sigma, n_per=8, seed=1):
    rng = np.random.default_rng(seed); rows = []
    for s in (80, 120, 160, 200, 240):
        for _ in range(n_per):
            rows.append({"design_nm": float(s), "measured_nm": slope * s + bias + rng.normal(0, sigma)})
    return rows


def test_fit_recovers_linear_process():
    f = cal.fit_sem(_rows(0.97, -3.0, 2.0, n_per=40))
    assert abs(f["slope"] - 0.97) < 3 * f["se_slope"] + 1e-3
    assert abs(f["bias_nm"] + 3.0) < 3 * f["se_bias_nm"] + 0.1
    assert abs(f["sigma_nm"] - 2.0) < 0.2
    assert f["design_range_nm"] == [80.0, 240.0]


def test_offset_fit_and_csv(tmp_path):
    p = tmp_path / "sem.csv"
    p.write_text("design_nm,measured_nm\n100,104\n100,106\n200,205\n200,205\n", encoding="utf-8")
    f = cal.fit_sem(cal.read_sem_csv(str(p)), linear=False)
    assert f["model"] == "offset" and abs(f["bias_nm"] - 5.0) < 1e-12


def test_precompensation_inverts_fit():
    f = cal.fit_sem(_rows(0.95, 6.0, 0.0))
    pl = [{"x": 0, "y": 0, "shape": "circle", "params": 0.150, "angle": 0}]
    w = cal.precompensate(pl, f)[0]["params"] * 1e3
    assert abs(0.95 * w + 6.0 - 150.0) < 1e-6
    with pytest.raises(ValueError):
        cal.precompensate([{**pl[0], "params": 0.300}], f)


def test_compare_optics():
    r = cal.compare_optics({"z_focus": 5.0, "fwhm": 0.65}, {"z_focus": {"value": 4.9, "u": 0.03}, "fwhm": {"value": 0.80, "u": 0.01}},
                           {"z_focus": 0.08, "fwhm": 0.03})
    assert r["metrics"]["z_focus"]["consistent"] and not r["metrics"]["fwhm"]["consistent"] and not r["consistent"]


def test_layout_and_zero_error_prediction():
    pl, tab = cal.calibration_layout([0.1, 0.2, 0.25], 0.35, n_rep=5)
    assert len(pl) == 75 and len(tab) == 3
    d = dz.design_lens(0.633, 0.35, 0.60, 4.0, 6.0, material="TiO2_t", n_sub=1.46, sizes=dz.default_sizes(0.35, 12))
    f = {"slope": 1.0, "bias_nm": 0.0, "sigma_nm": 0.0}
    p = cal.predict_as_fabricated(d, f)
    for k in cal.METRIC_KEYS:
        assert abs(p["systematic"][k] - p["nominal"][k]) < 1e-3 * max(1.0, abs(p["nominal"][k]))
