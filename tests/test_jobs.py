"""Job layer and local service (roadmap phase 3): lifecycle, progress, cancel, resume, files."""
import os
import re
import time

import pytest

from rcwa import jobs


def test_job_runs_reports_progress_and_files(tmp_path):
    s = jobs.JobStore(tmp_path)
    jid = s.submit("_test_steps", {"n": 4, "dt": 0.02})
    j = s.wait(jid, timeout=60)
    assert j["state"] == "done" and j["progress"] == 1.0 and j["result"] == {"steps": 4}
    assert j["step"].startswith("[4/4]") and j["runs"] == 1
    text, off = s.log(jid)
    assert "[1/4] step 1" in text and off == len(text.encode("utf-8"))
    assert s.log(jid, off) == ("", off)
    assert s.files(jid) == [{"path": "result.txt", "bytes": 3}]
    assert open(s.file_path(jid, "result.txt"), encoding="utf-8").read() == "ok\n"
    with pytest.raises(KeyError):
        s.file_path(jid, "../job.json")                     # nothing outside out/
    assert [x["id"] for x in s.list()] == [jid]


def test_failure_is_recorded_and_resumable(tmp_path):
    s = jobs.JobStore(tmp_path)
    jid = s.submit("_test_fail", {"message": "boom"})
    j = s.wait(jid, timeout=60)
    assert j["state"] == "failed" and j["error"] == "RuntimeError: boom" and j["progress"] == 0.0
    assert "Traceback" in s.log(jid)[0]
    j2 = s.resume(jid)
    assert j2["runs"] == 2
    assert s.wait(jid, timeout=60)["state"] == "failed"
    done = s.submit("_test_steps", {"n": 1, "dt": 0.0}); s.wait(done)
    with pytest.raises(ValueError):
        s.resume(done)                                       # a finished job is not resumed


def test_cancel_terminates_the_process(tmp_path):
    s = jobs.JobStore(tmp_path)
    jid = s.submit("_test_steps", {"n": 200, "dt": 0.05})
    t0 = time.time()
    while s.get(jid)["state"] != "running" and time.time() - t0 < 30:
        time.sleep(0.05)
    pid = s.get(jid)["pid"]
    j = s.cancel(jid)
    assert j["state"] == "cancelled"
    t0 = time.time()
    while jobs.pid_alive(pid) and time.time() - t0 < 10:
        time.sleep(0.05)
    assert not jobs.pid_alive(pid)
    assert s.get(jid)["state"] == "cancelled"               # stays cancelled, not "crashed"


def test_a_second_store_sees_a_dead_worker_as_failed(tmp_path):
    s = jobs.JobStore(tmp_path)
    jid = s.submit("_test_steps", {"n": 1, "dt": 0.0}, start=False)
    jp = os.path.join(s.root, jid, "job.json")
    j = jobs._read_json(jp); j.update({"state": "running", "pid": 2 ** 22 + 12345}); jobs._write_json(jp, j)
    j = jobs.JobStore(tmp_path).get(jid)
    assert j["state"] == "failed" and "ended without reporting" in j["error"]


def test_validation_before_queueing(tmp_path):
    s = jobs.JobStore(tmp_path)
    with pytest.raises(ValueError, match="unknown job kind"):
        s.submit("nope", {})
    with pytest.raises(ValueError, match="needs params.spec"):
        s.submit("recipe", {})
    with pytest.raises(ValueError):
        s.submit("recipe", {"spec": {"name": "x"}})          # SpecError: missing required keys
    assert s.list() == []                                    # nothing was queued


def test_spec_schema_matches_the_specification_fields():
    from rcwa.recipe_run import SPEC_FIELDS
    from rcwa.service import spec_json_schema
    sc = spec_json_schema()
    assert set(sc["properties"]) == set(SPEC_FIELDS)
    assert {"name", "wavelength_um", "material", "lens"} <= set(sc["required"])
    assert sc["properties"]["high_fidelity"]["properties"]["enabled"] == {"type": "boolean", "default": True}
    assert sc["properties"]["lens"]["required"] == ["diameter_um", "focal_um"]


def test_service_endpoints(tmp_path):
    pytest.importorskip("fastapi"); pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from rcwa.service import create_app
    vdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation")
    c = TestClient(create_app(str(tmp_path), validation_dir=vdir))     # CI installs the package outside the clone
    assert c.get("/health").json()["ok"]
    page = c.get("/")
    assert page.status_code == 200 and "<title>rcwa-metalens</title>" in page.text
    for asset in re.findall(r'(?:src|href)="\./(assets/[^"]+)"', page.text):     # the React build, served with the package
        assert c.get("/" + asset).status_code == 200
    assert "assets/" in page.text
    assert "/schema/recipe-spec" in c.get("/classic").text
    ok = c.get("/health", headers={"Origin": "http://tauri.localhost"})
    assert ok.headers.get("access-control-allow-origin") == "http://tauri.localhost"
    assert "access-control-allow-origin" not in c.get("/health", headers={"Origin": "https://example.com"}).headers
    assert "properties" in c.get("/schema/recipe-spec").json()
    assert "TiO2_Siefke" in c.get("/materials").json()["materials"]
    assert c.get("/validation/v2").json()["lenses"] == 8
    assert isinstance(c.get("/runs").json(), list)
    assert c.post("/jobs", json={"kind": "recipe", "params": {}}).status_code == 422
    r = c.post("/jobs", json={"kind": "_test_steps", "params": {"n": 2, "dt": 0.01}})
    assert r.status_code == 201
    jid = r.json()["id"]
    t0 = time.time()
    while c.get(f"/jobs/{jid}").json()["state"] != "done" and time.time() - t0 < 60:
        time.sleep(0.05)
    assert c.get(f"/jobs/{jid}").json()["state"] == "done"
    lg = c.get(f"/jobs/{jid}/log").json()
    assert "[2/2]" in lg["text"] and c.get(f"/jobs/{jid}/log", params={"offset": lg["offset"]}).json()["text"] == ""
    assert c.get(f"/jobs/{jid}/files").json() == [{"path": "result.txt", "bytes": 3}]
    assert c.get(f"/jobs/{jid}/files/result.txt").content == b"ok\n"
    assert c.get(f"/jobs/{jid}/files/..%2Fjob.json").status_code == 404
    assert c.get("/jobs/does-not-exist").status_code == 404
    assert c.post(f"/jobs/{jid}/resume").status_code == 409
    assert [j["id"] for j in c.get("/jobs").json()] == [jid]


@pytest.mark.slow
def test_recipe_job_end_to_end(tmp_path):
    """A real (small) recipe through the job layer: the same files as the command line."""
    from test_recipe_run import BASE
    s = jobs.JobStore(tmp_path)
    jid = s.submit("recipe", {"spec": BASE, "jobs": 1})
    j = s.wait(jid, timeout=1800, poll=0.5)
    assert j["state"] == "done", j.get("error")
    assert j["result"]["status"] == "ok" and j["result"]["trust"] in ("T1", "T2")
    names = {f["path"] for f in s.files(jid)}
    assert {"recipe.json", "report.md"} <= names and any(n.endswith(".gds") for n in names)
    assert "[10/10]" in s.log(jid)[0]


def test_queue_runs_one_at_a_time_in_order(tmp_path):
    s = jobs.JobStore(tmp_path, max_parallel=1)
    a = s.submit("_test_steps", {"n": 6, "dt": 0.05})
    b = s.submit("_test_steps", {"n": 1, "dt": 0.0})
    jb = jobs._read_json(os.path.join(s.root, b, "job.json"))
    assert jb["state"] == "queued" and jb["pid"] is None            # waits for a
    assert s.wait(a, timeout=60)["state"] == "done"
    assert s.wait(b, timeout=60)["state"] == "done"
    assert s.get(b)["started"] >= s.get(a)["finished"]
    c = s.submit("_test_steps", {"n": 1, "dt": 0.0}, start=False)    # held until resumed
    assert s.get(c)["state"] == "queued" and s.get(c)["pid"] is None
    s.resume(c)
    assert s.wait(c, timeout=60)["state"] == "done"


def test_inner_progress_reaches_the_job(tmp_path, monkeypatch):
    """Progress of a long inner step registered in rcwa/runs.py (e.g. the high-fidelity solves)
    is copied into job["detail"] while the step runs, and removed when the job ends."""
    monkeypatch.setenv("RCWA_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("RCWA_JOB_DETAIL_SECONDS", "0.2")
    s = jobs.JobStore(tmp_path / "jobs")
    jid = s.submit("_test_inner", {"n": 6, "dt": 0.4, "hold": 1.0})
    seen = set(); t0 = time.time()
    while time.time() - t0 < 60:
        j = s.get(jid)
        if j.get("detail"):
            seen.add(j["detail"])
        if j["state"] in jobs.FINAL:
            break
        time.sleep(0.1)
    assert j["state"] == "done" and "detail" not in j
    assert any(d.startswith("inner: ") and " / 6" in d for d in seen), seen


def test_experiment_job_and_types(tmp_path, monkeypatch):
    """The other experiment types run as jobs, with figures and report in the job folder."""
    monkeypatch.setenv("RCWA_RUNS_DIR", str(tmp_path / "runs"))
    s = jobs.JobStore(tmp_path / "jobs")
    with pytest.raises(ValueError, match="unknown experiment type"):
        s.submit("experiment", {"type": "nope"})
    with pytest.raises(ValueError, match="unknown parameter"):
        s.submit("experiment", {"type": "grating", "params": {"colour": 1}})
    jid = s.submit("experiment", {"type": "grating", "params": {"period": 1.3, "P": 21}})
    j = s.wait(jid, timeout=300)
    assert j["state"] == "done", j.get("error")
    assert j["name"] == "grating" and j["result"]["summary"] and j["result"]["figure"].endswith(".png")
    names = {f["path"] for f in s.files(jid)}
    assert "report.md" in names and j["result"]["figure"] in names
    pytest.importorskip("fastapi"); pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from rcwa.service import create_app
    types = TestClient(create_app(str(tmp_path / "svc"), pump_seconds=0)).get("/experiment-types").json()
    g = next(t for t in types if t["name"] == "grating")
    assert {"key": "period", "default": "1.2"} in g["params"] and all(t["name"] != "recipe" for t in types)
