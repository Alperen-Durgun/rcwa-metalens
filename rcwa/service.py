"""Local HTTP service for an application front end (roadmap phase 3).

    rcwa-metalens serve [--host 127.0.0.1] [--port 8765] [--root jobs] [--parallel 1]

Binds to this computer only by default and has no authentication: do not expose it on a network.
Needs the optional dependencies: pip install -e ".[service]"  (fastapi, uvicorn).

Endpoints (JSON unless noted):

    GET  /                             interface (React build in rcwa/webui/app, source in app/): recipe form,
                                       jobs, running computations, validation
    GET  /classic                      the earlier single-file interface (rcwa/webui/index.html)
    GET  /health                       version, schema names
    GET  /schema/recipe-spec           JSON Schema of a recipe specification
    GET  /materials                    material names
    GET  /runs                         running computations (also started outside the service), with time left
    GET  /experiment-types             the other experiment types with their parameters and defaults
    GET  /validation/v2                V2 FDTD lenses: LPA and high-fidelity spread against FDTD
    POST /jobs                         {"kind": "recipe", "params": {"spec": {...}, "jobs": 2}} -> job
                                       {"kind": "experiment", "params": {"type": "grating", "params": {"period": 1.3}}}
    GET  /jobs                         all jobs, newest first
    GET  /jobs/{id}                    one job (state, progress, step, result, error)
    GET  /jobs/{id}/log?offset=N       {"text", "offset"}: poll with the returned offset
    POST /jobs/{id}/cancel             terminate the job process
    POST /jobs/{id}/resume             run a failed or cancelled job again into the same folder
    GET  /jobs/{id}/files              output files
    GET  /jobs/{id}/files/{path}       one output file (raw bytes)
"""
import os


def spec_json_schema():
    """JSON Schema (draft 2020-12) of the recipe specification, generated from
    recipe_run.SPEC_FIELDS so it cannot drift from what load_spec accepts. Range checks that
    load_spec does in code (positive values, known material) are not all expressed here."""
    from .recipe_run import SPEC_FIELDS, SCHEMA
    tmap = {str: {"type": "string", "minLength": 1}, float: {"type": "number"}, int: {"type": "integer"},
            bool: {"type": "boolean"}, list: {"type": "array"}}

    def section(fields):
        props, req = {}, []
        for k, v in fields.items():
            if isinstance(v, dict):
                props[k] = section(v)
                if any(isinstance(x, tuple) and x[2] for x in v.values()):
                    req.append(k)
                continue
            typ, default, required = v
            p = dict(tmap[typ])
            if default is not None:
                p["default"] = default
            props[k] = p
            if required:
                req.append(k)
        out = {"type": "object", "properties": props, "additionalProperties": False}
        if req:
            out["required"] = req
        return out
    s = section(SPEC_FIELDS)
    s.update({"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "rcwa-metalens recipe specification",
              "description": "Input of " + SCHEMA + " (docs/recipe_pipeline.md)"})
    return s


DESKTOP_ORIGINS = ("tauri://localhost", "http://tauri.localhost", "https://tauri.localhost")


def create_app(root="jobs", validation_dir="auto", max_parallel=1, pump_seconds=2.0):
    from fastapi import FastAPI, HTTPException, Body
    from fastapi.responses import FileResponse
    from . import __version__, budget, materials
    from .jobs import JobStore
    from .recipe_run import SCHEMA

    store = JobStore(root, max_parallel=max_parallel)
    if validation_dir == "auto":                # a clone (package next to validation/) or the working folder
        cands = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "validation"),
                 os.path.join(os.getcwd(), "validation")]
        validation_dir = next((c for c in cands if os.path.isdir(c)), None)
    app = FastAPI(title="rcwa-metalens", version=__version__)
    app.state.store = store
    # The desktop window (Tauri) loads the interface from its own origin and calls this service
    # on 127.0.0.1; only those origins are allowed, so other web pages cannot use the service.
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware, allow_origins=list(DESKTOP_ORIGINS), allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])
    webui = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui")
    app_dir = os.path.join(webui, "app")      # React build (app/, `npm run build`); committed, so no Node is needed
    if os.path.isdir(os.path.join(app_dir, "assets")):
        from fastapi.staticfiles import StaticFiles
        app.mount("/assets", StaticFiles(directory=os.path.join(app_dir, "assets")), name="assets")
    if pump_seconds:                            # waiting jobs start even when nobody polls
        import threading

        def loop():
            import time
            while True:
                time.sleep(pump_seconds)
                try:
                    store.pump()
                except Exception:               # noqa: BLE001 - keep the loop alive
                    pass
        threading.Thread(target=loop, daemon=True, name="rcwa-job-pump").start()

    def job_or_404(jid):
        try:
            return store.get(jid)
        except KeyError:
            raise HTTPException(404, f"no job {jid}")

    def page(path):
        from fastapi.responses import HTMLResponse
        with open(path, encoding="utf-8") as f:
            return HTMLResponse(f.read())

    @app.get("/", include_in_schema=False)
    def index():
        built = os.path.join(app_dir, "index.html")
        return page(built if os.path.isfile(built) else os.path.join(webui, "index.html"))

    @app.get("/classic", include_in_schema=False)
    def classic():
        return page(os.path.join(webui, "index.html"))

    @app.get("/health")
    def health():
        return {"ok": True, "version": __version__, "recipe_schema": SCHEMA, "jobs_root": store.root}

    @app.get("/schema/recipe-spec")
    def schema():
        return spec_json_schema()

    @app.get("/materials")
    def mats():
        return {"materials": sorted(materials.list_materials())}

    @app.get("/runs")
    def active_runs():
        """Everything registered in rcwa/runs.py (also computations started outside the
        service): progress, time per step and estimated time left."""
        from . import runs
        out = []
        for r in runs.status():
            r = {k: v for k, v in r.items() if k != "cache_files"}
            out.append(r)
        return out

    @app.get("/experiment-types")
    def experiment_types():
        from .cli import experiment_params
        from . import experiments as R
        return [{"name": n, "params": [{"key": k, "default": v} for k, v in experiment_params(n)],
                 "doc": (R.RUNNERS[n].__doc__ or "").strip().split("\n")[0]}
                for n in sorted(R.RUNNERS) if n != "recipe"]

    @app.get("/validation/v2")
    def v2():
        if validation_dir is None:
            return {"lenses": 0}
        t = budget.hf_model_term(validation_dir)
        return {"lenses": 0} if t is None else {"lenses": len(t["files"]), **t}

    @app.post("/jobs", status_code=201)
    def submit(body: dict = Body(...)):
        try:
            jid = store.submit(body.get("kind", "recipe"), body.get("params") or {})
        except ValueError as e:
            raise HTTPException(422, str(e))
        return store.get(jid)

    @app.get("/jobs")
    def jobs():
        return store.list()

    @app.get("/jobs/{jid}")
    def job(jid: str):
        return job_or_404(jid)

    @app.get("/jobs/{jid}/log")
    def log(jid: str, offset: int = 0):
        job_or_404(jid)
        text, off = store.log(jid, offset)
        return {"text": text, "offset": off}

    @app.post("/jobs/{jid}/cancel")
    def cancel(jid: str):
        job_or_404(jid)
        return store.cancel(jid)

    @app.post("/jobs/{jid}/resume")
    def resume(jid: str):
        job_or_404(jid)
        try:
            return store.resume(jid)
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.get("/jobs/{jid}/files")
    def files(jid: str):
        job_or_404(jid)
        return store.files(jid)

    @app.get("/jobs/{jid}/files/{path:path}")
    def file(jid: str, path: str):
        job_or_404(jid)
        try:
            return FileResponse(store.file_path(jid, path))
        except KeyError:
            raise HTTPException(404, f"no file {path}")

    return app


def serve(host="127.0.0.1", port=8765, root="jobs", max_parallel=1):
    import uvicorn
    uvicorn.run(create_app(root, max_parallel=max_parallel), host=host, port=port, log_level="info")
