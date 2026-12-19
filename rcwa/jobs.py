"""Background jobs for long computations (roadmap phase 3: the layer an application talks to).

A job is a folder under a store root:

    <root>/<job id>/job.json     state, progress, parameters, result summary (rewritten atomically)
    <root>/<job id>/log.txt      everything the computation printed
    <root>/<job id>/out/         the computation's files (for a recipe: report.md, recipe.json, GDS ...)

Each job runs in its own process, so it survives a closed user interface, can be cancelled
(the process is terminated) and cannot block the caller. States: queued -> running -> done |
failed | cancelled; a failed or cancelled job can be resumed (run again into the same folder;
neighbour-correction solves are kept in ~/.rcwa_metalens/odacache, so the expensive part is not repeated).

    store = JobStore("jobs")
    jid = store.submit("recipe", {"spec": spec_dict})
    store.get(jid)["progress"]          # 0 ... 1, from the "[n/10]" step lines of the pipeline
    store.cancel(jid); store.resume(jid)

Kinds: "recipe" (rcwa.recipe_run.run_recipe; params: spec, jobs) and two used by the tests.
"""
import datetime
import json
import multiprocessing as mp
import os
import re
import secrets
import signal
import sys
import time
import traceback

STATES = ("queued", "running", "done", "failed", "cancelled")
FINAL = ("done", "failed", "cancelled")
_STEP = re.compile(r"^\s*\[(\d+)(?:-(\d+))?/(\d+)\]")


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _write_json(path, obj):
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    for _ in range(50):                      # Windows: a reader may hold the file for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02)
    os.replace(tmp, path)


def _read_json(path):
    for _ in range(50):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (PermissionError, ValueError):
            time.sleep(0.02)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pid_alive(pid):
    """True while process pid exists and has not exited (no signal is sent on Windows)."""
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259                  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                                                       # a finished child not yet reaped
        wp, _ = os.waitpid(int(pid), os.WNOHANG)
        return wp == 0
    except ChildProcessError:
        return True


# --- computations a job can run: f(params, out_dir, log) -> small JSON-able summary -----------

def _run_recipe(params, out_dir, log):
    from .recipe_run import run_recipe
    res = run_recipe(params["spec"], out_dir, n_jobs=params.get("jobs"), log=log)
    tr = res.get("trust") or {}
    return {"status": res.get("status"), "trust": tr.get("level"), "name": res.get("name")}


def _run_experiment(params, out_dir, log):
    """One of the experiment types of the command line (rcwa-metalens list), with its files under
    out_dir: figures and GDS in outputs/, the report text in report.md."""
    os.environ["RCWA_PROJECT_DIR"] = out_dir            # before rcwa.experiments is imported
    from . import experiments as R
    name = params["type"]; fm = {k: str(v) for k, v in (params.get("params") or {}).items()}
    log(f"[1/2] {name} {fm or '(defaults)'}")
    fig, body, summary = R.RUNNERS[name](fm, params.get("slug") or name)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# {name}\n\nParameters: {fm or 'defaults'}\n\n{body}\n\n**Summary:** {summary}\n")
    log(f"[2/2] {summary}")
    return {"summary": summary, "figure": os.path.relpath(fig, out_dir).replace(os.sep, "/") if fig else None}


def _test_steps(params, out_dir, log):
    n = int(params.get("n", 3))
    for i in range(1, n + 1):
        log(f"[{i}/{n}] step {i}")
        time.sleep(float(params.get("dt", 0.05)))
    with open(os.path.join(out_dir, "result.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("ok\n")
    return {"steps": n}


def _test_inner(params, out_dir, log):
    from . import runs
    n = int(params.get("n", 4))
    log("[1/1] inner")
    with runs.Run("inner", "test inner steps", total=n) as r:
        for i in range(n):
            time.sleep(float(params.get("dt", 0.3))); runs.mark(r.marker_dir, i)
        time.sleep(float(params.get("hold", 1.0)))
    return {"inner": n}


def _test_fail(params, out_dir, log):
    log("[1/2] about to fail")
    raise RuntimeError(params.get("message", "planned failure"))


KINDS = {"recipe": _run_recipe, "experiment": _run_experiment, "_test_steps": _test_steps, "_test_fail": _test_fail, "_test_inner": _test_inner}


def validate(kind, params):
    """Check a job before it is queued; raises ValueError with a readable message."""
    if kind not in KINDS:
        raise ValueError(f"unknown job kind {kind!r}; known: {', '.join(k for k in KINDS if not k.startswith('_'))}")
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    if kind == "recipe":
        from .recipe_run import load_spec
        if "spec" not in params:
            raise ValueError("a recipe job needs params.spec")
        params["spec"] = load_spec(params["spec"])               # SpecError is a ValueError
        if params.get("jobs") is not None and (isinstance(params["jobs"], bool) or not isinstance(params["jobs"], int)
                                               or params["jobs"] < 1):
            raise ValueError("params.jobs must be a positive integer")
    if kind == "experiment":
        from .cli import experiment_params
        from . import experiments as R
        name = params.get("type")
        if name not in R.RUNNERS or name == "recipe":
            raise ValueError(f"unknown experiment type {name!r} (rcwa-metalens list; recipes use kind 'recipe')")
        known = {k for k, _ in experiment_params(name)}
        bad = sorted(set(params.get("params") or {}) - known)
        if bad:
            raise ValueError(f"unknown parameter(s) for {name}: {', '.join(bad)}; known: {', '.join(sorted(known))}")
    return params


def _worker(root, jid):
    """Entry point of the job process."""
    d = os.path.join(root, jid); jp = os.path.join(d, "job.json")
    job = _read_json(jp)
    out = os.path.join(d, "out"); os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(d, "log.txt"), "a", encoding="utf-8", buffering=1)
    state = {"last": 0.0}

    def log(*a, **_k):
        line = " ".join(str(x) for x in a)
        logf.write(line + "\n")
        m = _STEP.match(line)
        if m:
            done = int(m.group(2) or m.group(1)); total = int(m.group(3))
            job["progress"] = round(max(job.get("progress", 0.0), (done - 1) / total), 4)
            job["step"] = line.strip()[:200]
            state["run"].phase(f"{job['step']}  ({100 * job['progress']:.0f} % of the steps done)")
            now = time.time()
            if now - state["last"] > 0.2 or done == total:
                state["last"] = now; _write_json(jp, job)

    job.update({"state": "running", "pid": os.getpid(), "started": _now(), "error": None, "progress": 0.0})
    _write_json(jp, job)
    from . import runs
    run = runs.Run("job", f"{job['kind']} job {job.get('name') or ''} ({jid})".replace("  ", " "))
    state["run"] = run
    stop = _start_detail_thread(job, jp)
    try:
        import warnings
        warnings.simplefilter("ignore")
        result = KINDS[job["kind"]](job["params"], out, log)
        job.update({"state": "done", "progress": 1.0, "result": result, "finished": _now()})
    except BaseException as e:                 # noqa: BLE001 - every failure must reach job.json
        logf.write(traceback.format_exc())
        job.update({"state": "failed", "error": f"{type(e).__name__}: {e}", "finished": _now()})
    finally:
        stop()
        logf.close()
        run.close()
        job.pop("detail", None)
        _write_json(jp, job)


def _start_detail_thread(job, jp, every=None):
    """Copy the progress of long inner steps (e.g. the high-fidelity solves registered in
    rcwa/runs.py by this process) into job["detail"], so the service and the browser interface
    show "123 / 248 neighbourhoods, about 40 min left" during a step. Returns a stop function."""
    import threading
    from . import runs
    ev = threading.Event(); me = os.getpid()
    every = every or float(os.environ.get("RCWA_JOB_DETAIL_SECONDS", "5"))

    def loop():
        while not ev.wait(every):
            try:
                inner = [r for r in runs.status() if r.get("pid") == me and r.get("kind") != "job" and r.get("total")]
                if inner:
                    r = inner[-1]
                    txt = f"{r['kind']}: {r['done']} / {r['total']}"
                    if "seconds_left" in r:
                        txt += f", about {runs._fmt(r['seconds_left'])} left"
                    if job.get("detail") != txt:
                        job["detail"] = txt; _write_json(jp, job)
            except Exception:                    # noqa: BLE001 - progress display only
                pass
    th = threading.Thread(target=loop, daemon=True); th.start()
    return ev.set


class JobStore:
    def __init__(self, root, max_parallel=1):
        """max_parallel: jobs running at the same time; the others wait in the queue (state
        "queued", no pid) and start in submission order when a slot frees (pump(), called by
        every query and by the service every few seconds)."""
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._procs = {}
        self.max_parallel = max(1, int(max_parallel))

    def _path(self, jid):
        if not re.fullmatch(r"[0-9a-z-]{8,40}", str(jid)):
            raise KeyError(jid)
        p = os.path.join(self.root, jid, "job.json")
        if not os.path.isfile(p):
            raise KeyError(jid)
        return p

    def submit(self, kind, params, start=True):
        params = validate(kind, dict(params))
        # start=False: recorded, but held until resume() (used by tests and for drafts)
        jid = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        os.makedirs(os.path.join(self.root, jid, "out"))
        name = ((params.get("spec") or {}).get("name") if kind == "recipe" else
                params.get("type") if kind == "experiment" else kind)
        _write_json(os.path.join(self.root, jid, "job.json"),
                    {"id": jid, "kind": kind, "name": name, "params": params, "state": "queued", "created": _now(),
                     "progress": 0.0, "step": None, "result": None, "error": None, "runs": 0, "pid": None,
                     "start": bool(start)})
        if start:
            self.pump()
        return jid

    def pump(self):
        """Start waiting jobs while fewer than max_parallel run. Returns the ids started."""
        ids = sorted(j for j in os.listdir(self.root) if os.path.isfile(os.path.join(self.root, j, "job.json")))
        states = {j: self.get(j, pump=False) for j in ids}
        busy = sum(1 for x in states.values() if x["state"] == "running" or (x["state"] == "queued" and x.get("pid")))
        started = []
        for j in ids:
            x = states[j]
            if busy >= self.max_parallel:
                break
            if x["state"] == "queued" and not x.get("pid") and x.get("start", True):
                self._start(j); started.append(j); busy += 1
        return started

    def _start(self, jid):
        jp = self._path(jid); job = _read_json(jp)
        job.update({"state": "queued", "runs": job.get("runs", 0) + 1, "error": None, "start": True}); _write_json(jp, job)
        ctx = mp.get_context("spawn")                 # same behaviour on Windows and Linux
        p = ctx.Process(target=_worker, args=(self.root, jid), daemon=False)
        p.start()
        self._procs[jid] = p
        # the worker writes its own pid when it starts; record the launcher's view meanwhile
        job["pid"] = p.pid; _write_json(jp, job)

    def get(self, jid, pump=True):
        if pump:
            self.pump()
        jp = self._path(jid); job = _read_json(jp)
        p = self._procs.get(jid)
        if p is not None and not p.is_alive():
            p.join(0); self._procs.pop(jid, None)
            job = _read_json(jp)
        if (job["state"] == "running" or (job["state"] == "queued" and job.get("pid"))) \
                and not (p is not None and p.is_alive()) and not pid_alive(job.get("pid")):
            job.update({"state": "failed", "error": "the job process ended without reporting (killed or crashed)",
                        "finished": _now()})
            _write_json(jp, job)
        return job

    def list(self):
        out = []
        self.pump()
        for jid in sorted(os.listdir(self.root), reverse=True):
            if os.path.isfile(os.path.join(self.root, jid, "job.json")):
                j = self.get(jid, pump=False)
                out.append({k: j.get(k) for k in ("id", "kind", "name", "state", "progress", "step", "detail", "created", "finished", "error")})
        return out

    def log(self, jid, offset=0):
        """(text from byte offset, new offset) - poll with the returned offset."""
        self._path(jid)
        p = os.path.join(self.root, jid, "log.txt")
        if not os.path.isfile(p):
            return "", 0
        with open(p, "rb") as f:
            f.seek(max(0, int(offset))); b = f.read()
        return b.decode("utf-8", errors="replace"), int(offset) + len(b)

    def cancel(self, jid):
        jp = self._path(jid); job = self.get(jid, pump=False)
        if job["state"] in FINAL:
            return job
        p = self._procs.pop(jid, None)
        if p is not None and p.is_alive():
            p.terminate(); p.join(10)
        elif pid_alive(job.get("pid")):
            os.kill(int(job["pid"]), signal.SIGTERM)
            for _ in range(100):
                if not pid_alive(job.get("pid")):
                    break
                time.sleep(0.05)
        job = _read_json(jp)
        job.update({"state": "cancelled", "finished": _now()}); _write_json(jp, job)
        self.pump()
        return job

    def resume(self, jid):
        job = self.get(jid, pump=False)
        if job["state"] not in ("failed", "cancelled") and not (job["state"] == "queued" and not job.get("start", True)):
            raise ValueError(f"job {jid} is {job['state']}; only failed or cancelled jobs can be resumed")
        jp = self._path(jid); job = _read_json(jp)
        job.update({"state": "queued", "pid": None, "start": True, "error": None}); _write_json(jp, job)
        return self.get(jid)                     # pump() starts it when a slot is free

    def files(self, jid):
        self._path(jid)
        base = os.path.join(self.root, jid, "out"); out = []
        for dp, _dn, fn in os.walk(base):
            for f in sorted(fn):
                p = os.path.join(dp, f)
                out.append({"path": os.path.relpath(p, base).replace(os.sep, "/"), "bytes": os.path.getsize(p)})
        return out

    def file_path(self, jid, rel):
        """Absolute path of an output file; refuses anything outside the job's out/ folder."""
        self._path(jid)
        base = os.path.realpath(os.path.join(self.root, jid, "out"))
        p = os.path.realpath(os.path.join(base, rel))
        if os.path.commonpath([base, p]) != base or not os.path.isfile(p):
            raise KeyError(rel)
        return p

    def wait(self, jid, timeout=60.0, poll=0.05):
        t0 = time.time()
        while time.time() - t0 < timeout:
            j = self.get(jid)
            if j["state"] in FINAL:
                return j
            time.sleep(poll)
        raise TimeoutError(jid)


if __name__ == "__main__":                       # pragma: no cover - manual use
    print(json.dumps(JobStore(sys.argv[1] if len(sys.argv) > 1 else "jobs").list(), indent=1))
