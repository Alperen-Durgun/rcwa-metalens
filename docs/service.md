# Job layer and local service (roadmap phase 3)

The design core runs for seconds (a recipe with cached libraries) to hours (the high-fidelity
mode). An application must not freeze while it waits, must show progress, must be able to stop a
run and must not lose a run when its window closes. `rcwa/jobs.py` gives every computation that
shape; `rcwa/service.py` puts it behind a local HTTP interface that any front end can use.

## Jobs (`rcwa.jobs.JobStore`)

```python
from rcwa.jobs import JobStore
store = JobStore("jobs")
jid = store.submit("recipe", {"spec": "docs/recipe_spec_example.yaml", "jobs": 2})
store.get(jid)          # state, progress 0..1, last step line, result or error
store.log(jid, 0)       # (text, offset): poll with the returned offset
store.cancel(jid)       # terminates the job process
store.resume(jid)       # runs a failed or cancelled job again into the same folder
```

* One folder per job: `job.json` (state, rewritten atomically), `log.txt`, `out/` (for a recipe
  the same files as `rcwa-metalens recipe`).
* Each job runs in its own process (spawn, the same on Windows and Linux). A job whose process
  disappears without reporting is shown as failed, also by a store opened later.
* The specification is checked before anything is queued (`recipe_run.load_spec`); a bad
  specification is refused with the same message as on the command line.
* Progress comes from the pipeline's step lines (`[6/10] ...`).
* Neighbour-correction solves are kept in `~/.rcwa_metalens/odacache` (or `$RCWA_ODA_CACHE`), shared with the command line,
  so resuming a high-fidelity run does not repeat finished neighbourhoods.

## Live progress of any running computation

```bash
rcwa-metalens monitor              # once
rcwa-metalens monitor --watch 15   # refresh every 15 s (Windows: tools/monitor.bat)
```

Long computations register themselves in `~/.rcwa_metalens/runs` (`$RCWA_RUNS_DIR`;
`rcwa/runs.py`): the neighbour correction (high-fidelity mode, every solved neighbourhood is
counted), recipe jobs (current pipeline step) and the FDTD runs of example 20 (elapsed time; the
cloud solver reports no step count). The monitor shows solved / total, percent, the time per
step of each kind (fast periodic and slow PML supercells are timed separately) and the
estimated time left; with nothing running it says so. Runs whose process has ended are removed.

## Service

```bash
pip install -e ".[service]"
rcwa-metalens serve                 # http://127.0.0.1:8765, interactive API page at /docs
```

| Method | Path | |
|---|---|---|
| GET | `/health` | version and schema names |
| GET | `/schema/recipe-spec` | JSON Schema of a recipe specification, generated from `SPEC_FIELDS` |
| GET | `/materials` | material names |
| GET | `/runs` | everything running on this computer (also started from the command line), with progress and time left (`rcwa/runs.py`) |
| GET | `/experiment-types` | the other experiment types (as `rcwa-metalens list`) with their parameters and defaults |
| GET | `/validation/v2` | spread of the LPA and of the high-fidelity mode against the V2 FDTD lenses |
| POST | `/jobs` | `{"kind": "recipe", "params": {"spec": {...}, "jobs": 2}}` or `{"kind": "experiment", "params": {"type": "grating", "params": {"period": 1.3}}}`; 422 with the reason when the input is invalid |
| GET | `/jobs`, `/jobs/{id}` | job list, one job |
| GET | `/jobs/{id}/log?offset=N` | log text from byte N and the next offset |
| POST | `/jobs/{id}/cancel`, `/jobs/{id}/resume` | stop, run again (409 when the job cannot be resumed) |
| GET | `/jobs/{id}/files`, `/jobs/{id}/files/{path}` | output files; paths outside the job's `out/` are refused |

## Browser interface (roadmap phase 4, first version)

`rcwa-metalens serve` also serves a page at http://127.0.0.1:8765/ (`rcwa/webui/index.html`, one
file, no internet access needed):

* **Other experiment** (same tab) - any experiment type of the command line, with its parameters
  and defaults; figures and the report land in the job's folder.
* **New recipe** - a form built from the specification schema (required fields first, optional
  sections folded), material lists from the service. The specification is checked by the
  service; the reason for a refusal is shown under the button.
* **Jobs** - what is running on this computer (any registered computation, with time left), every
  job with state, progress bar and current step (with the progress of the high-fidelity solves),
  cancel and resume; for the selected job the live log, the output files (links) and `report.md`
  rendered with its tables.
* **Validation** - the largest deviation of the LPA and of the high-fidelity mode from the V2
  FDTD lenses.

Checked in a browser (Chromium, Playwright): an incomplete form is refused with the reason; a
D 4 / f 6 um TiO2 recipe started from the form ran to T2 and showed its log, files and report.
It is a first, plain front end on the stable service; the lasting application (roadmap phase 5)
can replace it without changing the service.

## Desktop application (roadmap phase 5, React + Tauri)

The interface is now a React application (`app/`, TypeScript, Vite). Its build is committed in
`rcwa/webui/app`, so `pip install` and `rcwa-metalens serve` need no Node.js; `/` serves it and
`/classic` keeps the earlier single-file page. The workflow `.github/workflows/desktop.yml`
checks that the committed build is the build of the source.

`app/src-tauri` puts the same interface in a desktop window (Tauri 2, the system's WebView2 on
Windows; the installer is per user and needs no administrator rights). The window

* reuses a service already listening on 127.0.0.1:8765, otherwise starts one with the
  project's Python (`RCWA_PYTHON`, else `.venv` of the project folder, else `python`) and stops
  that service, and only that one, when the window closes; running job processes are not
  stopped;
* finds the project folder from `RCWA_PROJECT`, else the one-line file
  `~/.rcwa_metalens/project`, else a folder above the executable with `rcwa/` and `.venv`;
* keeps its jobs in `RCWA_JOBS`, else `~/.rcwa_metalens/jobs`;
* opens output files with the system's default program.

The service allows cross-origin calls only from the Tauri origins (`DESKTOP_ORIGINS` in
`rcwa/service.py`), so other web pages open in a browser cannot call it.

Development: `cd app; npm install; npm run dev` (the page proxies to a running service), or
`npx tauri dev` for the window. `npx tauri build` makes the installer; it needs Rust and, on
Windows, the MSVC build tools, so the installer is built by the workflow (artifact
`rcwa-metalens-windows-setup`).

Checked: the interface in Chromium (all four tabs, a test job with log and files, no console
errors); the window on Linux (Xvfb): it started its own service, loaded the schema and data
through CORS, and closing it stopped that service; with a service already running it used that
one and left it running after closing. The Windows installer has not been run yet.

The service has no authentication and binds to 127.0.0.1 by default: it is meant for a front end
on the same computer. Do not bind it to a network address.

Not yet done (phase 3 continues): the note workflow on top of the service and splitting
`rcwa/experiments.py` (done since: the queue with `--parallel`, the other experiment types as the
job kind `experiment`).
