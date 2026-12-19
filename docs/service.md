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

The service has no authentication and binds to 127.0.0.1 by default: it is meant for a front end
on the same computer. Do not bind it to a network address.

Not yet done (phase 3 continues): the note workflow on top of the service and splitting
`rcwa/experiments.py` (done since: the queue with `--parallel`, the other experiment types as the
job kind `experiment`).
