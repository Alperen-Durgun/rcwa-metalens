"""Registry of running computations, for a live progress view (`rcwa-metalens monitor`).

Every long computation registers itself in a folder shared by all processes of this user
(default ~/.rcwa_metalens/runs, or $RCWA_RUNS_DIR):

    <runs>/<pid>-<n>.json        kind, label, pid, start time, total steps, phase
    <runs>/<pid>-<n>/            one empty marker file per finished step ("<index>_<kind>")

The monitor counts the markers, takes the time per step from their timestamps (separately for
each kind of step, e.g. fast periodic and slow PML supercells) and estimates the time left. A
run whose process has gone is removed by the monitor. Registration never raises: a progress
view must not be able to break a computation.

Current users: oda.oda_field (the high-fidelity mode), jobs (recipe jobs), example 20 (FDTD).
"""
import datetime
import itertools
import json
import os
import shutil
import time

_counter = itertools.count()


def runs_dir():
    return os.environ.get("RCWA_RUNS_DIR") or os.path.join(os.path.expanduser("~"), ".rcwa_metalens", "runs")


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


class Run:
    """Handle of a registered run. All methods are no-ops when registration failed."""

    def __init__(self, kind, label, total=None, kinds=None, info=None, workers=1):
        self.path = self.marker_dir = None
        try:
            d = runs_dir(); os.makedirs(d, exist_ok=True)
            name = f"{os.getpid()}-{next(_counter)}"
            self.path = os.path.join(d, name + ".json"); self.marker_dir = os.path.join(d, name)
            os.makedirs(self.marker_dir, exist_ok=True)
            self.rec = {"kind": kind, "label": label, "pid": os.getpid(), "started": _now(), "total": total,
                        "kinds": kinds or {}, "phase": None, "info": info or {}, "workers": int(workers or 1)}
            self._write()
        except OSError:
            self.path = None

    def _write(self):
        if not self.path:
            return
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.rec, f)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def phase(self, text):
        if self.path:
            self.rec["phase"] = str(text)[:200]; self._write()

    def info(self, **kw):
        if self.path:
            self.rec["info"].update(kw); self._write()

    def close(self):
        if not self.path:
            return
        for p in (self.path,):
            try:
                os.remove(p)
            except OSError:
                pass
        shutil.rmtree(self.marker_dir, ignore_errors=True)
        self.path = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def mark(marker_dir, index, kind="step", seconds=None):
    """Record one finished step (callable from worker processes); seconds = its compute time,
    which lets the monitor estimate parallel runs per kind of step."""
    if not marker_dir:
        return
    try:
        with open(os.path.join(marker_dir, f"{int(index):06d}_{kind}"), "w") as f:
            if seconds is not None:
                f.write(f"{float(seconds):.3f}")
    except OSError:
        pass


def pid_alive(pid):
    from .jobs import pid_alive as _alive
    return _alive(pid)


def _fmt(sec):
    sec = int(max(sec, 0))
    if sec < 120:
        return f"{sec} s"
    h, m = divmod(sec // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def status():
    """Active runs with their progress; removes runs whose process has ended."""
    d = runs_dir(); out = []
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        p = os.path.join(d, fn)
        try:
            with open(p, encoding="utf-8-sig") as f:         # tolerate a BOM from hand-edited files
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        mdir = p[:-5]
        if not pid_alive(rec.get("pid")):
            try:
                os.remove(p)
            except OSError:
                pass
            shutil.rmtree(mdir, ignore_errors=True)
            continue
        marks = []; durations = {}
        if os.path.isdir(mdir):
            for m in os.listdir(mdir):
                try:
                    mp = os.path.join(mdir, m); k = m.split("_", 1)[-1]
                    marks.append((os.path.getmtime(mp), k))
                    txt = open(mp).read().strip()
                    if txt and float(txt) >= 1.0:                # < 1 s: read from the cache
                        durations.setdefault(k, []).append(float(txt))
                except (OSError, ValueError):
                    pass
        for cf, kind in rec.get("cache_files", []):            # legacy runs: progress from a solve cache
            if os.path.exists(cf):
                marks.append((os.path.getmtime(cf), kind))
        marks.sort()
        st = dict(rec); st["done"] = len(marks)
        st["done_by_kind"] = {}
        for _, k in marks:
            st["done_by_kind"][k] = st["done_by_kind"].get(k, 0) + 1
        gaps = {}
        for (t0, _), (t1, k1) in zip(marks, marks[1:]):
            if 2.0 < t1 - t0 < 6 * 3600:                     # shorter gaps: results read from a cache after a restart
                gaps.setdefault(k1, []).append(t1 - t0)
        allg = sorted(g for v in gaps.values() for g in v)
        med = {k: sorted(v)[len(v) // 2] for k, v in gaps.items()}
        fallback = allg[len(allg) // 2] if allg else None
        st["seconds_per_step"] = med
        total = rec.get("total")
        workers = int(rec.get("workers") or 1)
        if total and durations:
            # compute time of every finished step is known: per kind, divided by the workers
            mean = {k: sum(v) / len(v) for k, v in durations.items()}
            allm = sum(sum(v) for v in durations.values()) / sum(len(v) for v in durations.values())
            left_kinds = {k: n - st["done_by_kind"].get(k, 0) for k, n in (rec.get("kinds") or {}).items()} or {"step": total - len(marks)}
            st["seconds_per_step"] = mean
            st["seconds_left"] = sum(max(n, 0) * mean.get(k, allm) for k, n in left_kinds.items()) / workers
        elif total and workers > 1:
            # parallel: steps finish in bursts, so gaps mean nothing; use the throughput since the
            # start (after any burst of results read back from a cache)
            t0 = datetime.datetime.fromisoformat(rec["started"]).timestamp()
            real = list(marks)
            while len(real) >= 2 and real[1][0] - real[0][0] < 2.0 and real[0][0] - t0 < 60:
                t0 = real[0][0]; real.pop(0)
            n_real = len(real)
            if n_real >= workers:
                per = (time.time() - t0) / n_real
                st["seconds_per_step"] = {"overall": per}
                st["seconds_left"] = per * max(total - len(marks), 0)
        elif total:
            left_kinds = {k: n - st["done_by_kind"].get(k, 0) for k, n in (rec.get("kinds") or {}).items()} or {"step": total - len(marks)}
            if fallback is not None:
                st["seconds_left"] = sum(max(n, 0) * (med.get(k) or fallback) for k, n in left_kinds.items())
        st["last_step_seconds_ago"] = (time.time() - marks[-1][0]) if marks else None
        out.append(st)
    return out


def render(runs=None):
    runs = status() if runs is None else runs
    now = datetime.datetime.now()
    lines = [f"{now:%d.%m.%Y %H:%M:%S}"]
    if not runs:
        lines.append("No active run. (Nothing registered by a running rcwa-metalens computation.)")
        return "\n".join(lines)
    for r in runs:
        started = datetime.datetime.fromisoformat(r["started"])
        lines.append("")
        lines.append(f"{r['label']}  [{r['kind']}, pid {r['pid']}, running {_fmt((now - started).total_seconds())}]")
        total = r.get("total")
        if total:
            pct = 100.0 * r["done"] / total; n = int(pct // 2.5)
            lines.append(f"  [{'#' * n}{'.' * (40 - n)}] {pct:5.1f} %   {r['done']} / {total}")
            if int(r.get("workers") or 1) > 1:
                s = r["seconds_per_step"].get("overall")
                lines.append(f"    {r['workers']} parallel solves" + (f", about {_fmt(s)} per step overall" if s else ""))
            for k, n_all in (r.get("kinds") or {}).items():
                s = r["seconds_per_step"].get(k)
                lines.append(f"    {k:13s} {r['done_by_kind'].get(k, 0):5d} / {n_all:<5d}" + (f"  about {_fmt(s)} each" if s else ""))
            if "seconds_left" in r:
                eta = now + datetime.timedelta(seconds=r["seconds_left"])
                lines.append(f"  left: about {_fmt(r['seconds_left'])}  ->  done around {eta:%d.%m %H:%M}")
            else:
                lines.append("  left: estimated after the first two steps")
        if r.get("phase"):
            lines.append(f"  now: {r['phase']}")
        for k, v in (r.get("info") or {}).items():
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def monitor(watch=0):
    while True:
        text = render()
        if watch:
            os.system("cls" if os.name == "nt" else "clear")
        print(text, flush=True)
        if not watch:
            return
        time.sleep(watch)
