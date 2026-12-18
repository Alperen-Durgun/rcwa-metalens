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
* Neighbour-correction solves are kept in `<root>/_odacache` (unless `$RCWA_ODA_CACHE` is set),
  so resuming a high-fidelity run does not repeat finished neighbourhoods.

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
| GET | `/validation/v2` | spread of the LPA and of the high-fidelity mode against the V2 FDTD lenses |
| POST | `/jobs` | `{"kind": "recipe", "params": {"spec": {...}, "jobs": 2}}`; 422 with the reason when the specification is invalid |
| GET | `/jobs`, `/jobs/{id}` | job list, one job |
| GET | `/jobs/{id}/log?offset=N` | log text from byte N and the next offset |
| POST | `/jobs/{id}/cancel`, `/jobs/{id}/resume` | stop, run again (409 when the job cannot be resumed) |
| GET | `/jobs/{id}/files`, `/jobs/{id}/files/{path}` | output files; paths outside the job's `out/` are refused |

The service has no authentication and binds to 127.0.0.1 by default: it is meant for a front end
on the same computer. Do not bind it to a network address.

Not yet done (phase 3 continues): one queue with a limit on parallel jobs (today every job starts
at once), the other experiment types as job kinds, the note workflow on top of the service, and
splitting `rcwa/experiments.py`.
