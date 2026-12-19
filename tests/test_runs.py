"""Run registry and live progress view (rcwa/runs.py, `rcwa-metalens monitor`)."""
import json
import os
import time

from rcwa import runs


def test_progress_eta_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("RCWA_RUNS_DIR", str(tmp_path))
    assert "No active run" in runs.render()
    r = runs.Run("high-fidelity", "test lens", total=4, kinds={"periodic": 3, "PML": 1})
    for i in range(2):
        runs.mark(r.marker_dir, i, "periodic"); time.sleep(0.05)
    os.utime(os.path.join(r.marker_dir, "000000_periodic"), (time.time() - 10, time.time() - 10))
    st = runs.status()
    assert len(st) == 1 and st[0]["done"] == 2 and st[0]["done_by_kind"] == {"periodic": 2}
    assert 9 < st[0]["seconds_per_step"]["periodic"] < 11
    assert 15 < st[0]["seconds_left"] < 25                  # 1 periodic + 1 PML (fallback rate)
    text = runs.render(st)
    assert "test lens" in text and " 50.0 %" in text and "2 / 4" in text and "done around" in text
    r.phase("step 3"); assert "now: step 3" in runs.render()
    runs.mark(r.marker_dir, 2, "periodic")                   # instant (cache hit): not used for the rate
    assert 9 < runs.status()[0]["seconds_per_step"]["periodic"] < 11
    r.close()
    assert runs.status() == [] and os.listdir(tmp_path) == []


def test_dead_process_is_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("RCWA_RUNS_DIR", str(tmp_path))
    r = runs.Run("job", "orphan")
    rec = json.load(open(r.path, encoding="utf-8")); rec["pid"] = 2 ** 22 + 12345
    json.dump(rec, open(r.path, "w", encoding="utf-8"))
    assert runs.status() == [] and not os.path.exists(r.path) and not os.path.exists(r.marker_dir)


def test_registration_never_raises(monkeypatch, tmp_path):
    f = tmp_path / "file"; f.write_text("x")
    monkeypatch.setenv("RCWA_RUNS_DIR", str(f / "sub"))          # cannot be created
    r = runs.Run("job", "x", total=2)
    r.phase("p"); runs.mark(r.marker_dir, 0); r.close()          # all silently do nothing


def test_neighbour_correction_registers_and_closes(tmp_path, monkeypatch):
    monkeypatch.setenv("RCWA_RUNS_DIR", str(tmp_path))
    from rcwa import oda
    seen = {}
    orig = oda._tracked_job

    def spy(arg):
        out = orig(arg)
        st = runs.status()
        seen["max_done"] = max(seen.get("max_done", 0), st[0]["done"]); seen["total"] = st[0]["total"]
        return out
    monkeypatch.setattr(oda, "_tracked_job", spy)
    from rcwa import design as dz
    d = dz.design_lens(0.633, 0.35, 0.6, 1.4, 3.0, material="TiO2_t", n_sub=1.457, sizes=dz.default_sizes(0.35, 8))
    oda.oda_field(d, k=1, Mc=1, N=32, n_jobs=1)
    assert seen["max_done"] == seen["total"] > 0
    assert runs.status() == []


def test_parallel_runs_use_the_throughput(tmp_path, monkeypatch):
    """With parallel workers steps finish in bursts: the time left comes from the throughput
    since the start, not from the gaps between markers."""
    monkeypatch.setenv("RCWA_RUNS_DIR", str(tmp_path))
    r = runs.Run("high-fidelity", "parallel", total=12, kinds={"PML": 12}, workers=3)
    start = time.time() - 600                                    # pretend: started 10 min ago
    r.rec["started"] = __import__("datetime").datetime.fromtimestamp(start).isoformat(timespec="seconds"); r._write()
    for i in range(3):                                           # one burst of three after 10 min
        runs.mark(r.marker_dir, i, "PML")
    st = runs.status()[0]
    assert 180 < st["seconds_per_step"]["overall"] < 220           # 600 s / 3 steps
    assert 1600 < st["seconds_left"] < 2000                        # 9 steps left
    assert "3 parallel solves" in runs.render([st])
    r.close()


def test_step_durations_give_a_per_kind_estimate(tmp_path, monkeypatch):
    monkeypatch.setenv("RCWA_RUNS_DIR", str(tmp_path))
    r = runs.Run("high-fidelity", "timed", total=10, kinds={"PML": 4, "periodic": 6}, workers=2)
    runs.mark(r.marker_dir, 0, "PML", 300.0); runs.mark(r.marker_dir, 1, "periodic", 30.0)
    runs.mark(r.marker_dir, 2, "periodic", 0.01)                 # a cache hit: not counted in the mean
    st = runs.status()[0]
    assert st["seconds_per_step"] == {"PML": 300.0, "periodic": 30.0}
    assert abs(st["seconds_left"] - (3 * 300 + 4 * 30) / 2) < 1e-6
    assert "about 5 min each" in runs.render([st])
    r.close()
