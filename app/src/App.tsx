import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, openExternal, post, BASE, fmtSeconds, type ExperimentType, type Job, type Run, type Schema, type SchemaProp, type Validation } from "./api";
import { Markdown } from "./markdown";

type Tab = "new" | "jobs" | "runs" | "validation";

export default function App() {
  const [tab, setTab] = useState<Tab>("new");
  const [meta, setMeta] = useState("connecting to the service ...");
  const [online, setOnline] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    let stop = false;
    const ping = async () => {
      try {
        const h = await api<{ version: string; jobs_root: string }>("/health");
        if (!stop) { setOnline(true); setMeta(`v${h.version} · jobs in ${h.jobs_root}`); }
      } catch {
        if (!stop) { setOnline(false); setMeta("service not reachable (start it with: rcwa-metalens serve)"); }
      }
    };
    ping(); const t = setInterval(ping, 5000);
    return () => { stop = true; clearInterval(t); };
  }, []);

  const openJob = (id: string) => { setSelected(id); setTab("jobs"); };

  return (
    <div className="shell">
      <header>
        <h1>rcwa-metalens</h1>
        <span className={online ? "dot on" : "dot"} />
        <span className="meta">{meta}</span>
      </header>
      <nav>
        {([["new", "New recipe"], ["jobs", "Jobs"], ["runs", "Running now"], ["validation", "Validation"]] as [Tab, string][]).map(([k, l]) => (
          <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{l}</button>
        ))}
      </nav>
      <main>
        {online ? (
          <>
            <div hidden={tab !== "new"}><NewJob onStarted={openJob} /></div>
            <div hidden={tab !== "jobs"}><Jobs selected={selected} setSelected={setSelected} /></div>
            <div hidden={tab !== "runs"}><Runs /></div>
            {tab === "validation" && <ValidationView />}
          </>
        ) : <p className="note">Waiting for the local service on {BASE || window.location.origin} ...</p>}
      </main>
    </div>
  );
}

// ---------------------------------------------------------------- new recipe / experiment
type Values = Record<string, string | boolean>;

function NewJob({ onStarted }: { onStarted: (id: string) => void }) {
  const [schema, setSchema] = useState<Schema | null>(null);
  const [materials, setMaterials] = useState<string[]>([]);
  const [xtypes, setXtypes] = useState<ExperimentType[]>([]);
  const [values, setValues] = useState<Values>({});
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [mode, setMode] = useState<"recipe" | "experiment">("recipe");
  const [xtype, setXtype] = useState("");
  const [xvals, setXvals] = useState<Record<string, string>>({});

  useEffect(() => {
    Promise.all([api<Schema>("/schema/recipe-spec"), api<{ materials: string[] }>("/materials"), api<ExperimentType[]>("/experiment-types")])
      .then(([s, m, x]) => { setSchema(s); setMaterials(m.materials); setXtypes(x); setXtype(x[0]?.name ?? ""); })
      .catch((e: Error) => setMsg({ ok: false, text: e.message }));
  }, []);

  const set = (key: string, v: string | boolean) => setValues((o) => ({ ...o, [key]: v }));

  const collect = (): Record<string, unknown> => {
    const out: Record<string, unknown> = {};
    if (!schema) return out;
    const put = (path: string[], p: SchemaProp) => {
      const key = path.join(".");
      const raw = values[key];
      let val: unknown;
      if (p.type === "boolean") {
        if (raw === undefined || raw === Boolean(p.default)) return;
        val = raw;
      } else {
        const s = typeof raw === "string" ? raw.trim() : "";
        if (!s) return;
        if (p.type === "number") val = Number(s);
        else if (p.type === "integer") val = parseInt(s, 10);
        else if (p.type === "array") val = s.split(",").map((x) => x.trim()).filter(Boolean).map((x) => (isNaN(Number(x)) ? x : Number(x)));
        else val = s;
      }
      let o = out;
      for (const k of path.slice(0, -1)) o = (o[k] = (o[k] as Record<string, unknown>) || {}) as Record<string, unknown>;
      o[path[path.length - 1]] = val;
    };
    for (const [k, v] of Object.entries(schema.properties)) {
      if (v.type === "object" && v.properties) for (const [k2, v2] of Object.entries(v.properties)) put([k, k2], v2);
      else put([k], v);
    }
    return out;
  };

  const submit = async () => {
    setMsg(null);
    try {
      const body = mode === "recipe"
        ? { kind: "recipe", params: { spec: collect() } }
        : { kind: "experiment", params: { type: xtype, params: Object.fromEntries(Object.entries(xvals).filter(([, v]) => v.trim())) } };
      const j = await post<Job>("/jobs", body);
      setMsg({ ok: true, text: `Started ${j.name || j.kind} (${j.id}).` });
      onStarted(j.id);
    } catch (e) { setMsg({ ok: false, text: (e as Error).message }); }
  };

  if (!schema) return <p className="note">{msg?.text ?? "Loading the recipe schema ..."}</p>;
  const req = new Set(schema.required || []);
  const top = Object.entries(schema.properties).filter(([, v]) => v.type !== "object");
  const sections = Object.entries(schema.properties).filter(([, v]) => v.type === "object");
  const current = xtypes.find((x) => x.name === xtype);

  return (
    <section>
      <div className="seg">
        <button className={mode === "recipe" ? "on" : ""} onClick={() => setMode("recipe")}>Lens recipe</button>
        <button className={mode === "experiment" ? "on" : ""} onClick={() => setMode("experiment")}>Other experiment</button>
      </div>
      {mode === "recipe" ? (
        <>
          <p className="note">Fields left empty use their defaults. The high-fidelity prediction (neighbour correction) is on by default.</p>
          <fieldset><legend>general</legend><div className="grid">
            {top.map(([k, p]) => <Field key={k} path={[k]} prop={p} required={req.has(k)} materials={materials} values={values} set={set} />)}
          </div></fieldset>
          {sections.map(([k, p]) => {
            const r2 = new Set(p.required || []);
            return (
              <fieldset key={k}><legend>{k}</legend>
                <details open={req.has(k)}><summary className="note">{req.has(k) ? "required" : "optional"}</summary>
                  <div className="grid">
                    {Object.entries(p.properties || {}).map(([k2, p2]) => (
                      <Field key={k2} path={[k, k2]} prop={p2} required={r2.has(k2)} materials={materials} values={values} set={set} />
                    ))}
                  </div>
                </details>
              </fieldset>
            );
          })}
        </>
      ) : (
        <fieldset><legend>experiment</legend>
          <label><span>type</span>
            <select value={xtype} onChange={(e) => { setXtype(e.target.value); setXvals({}); }}>
              {xtypes.map((x) => <option key={x.name}>{x.name}</option>)}
            </select>
          </label>
          {current && <p className="note">{current.doc}</p>}
          <div className="grid">
            {current?.params.map((p) => (
              <label key={p.key}><span>{p.key}</span>
                <input placeholder={p.default} value={xvals[p.key] ?? ""} onChange={(e) => setXvals((o) => ({ ...o, [p.key]: e.target.value }))} />
              </label>
            ))}
          </div>
        </fieldset>
      )}
      <div className="row">
        <button className="primary" onClick={submit}>Start</button>
        {msg && <span className={msg.ok ? "msg ok" : "msg err"}>{msg.text}</span>}
      </div>
    </section>
  );
}

function Field({ path, prop, required, materials, values, set }: {
  path: string[]; prop: SchemaProp; required: boolean; materials: string[]; values: Values; set: (k: string, v: string | boolean) => void;
}) {
  const key = path.join(".");
  const label = path[path.length - 1];
  const def = prop.default;
  let input;
  if (key === "material" || key === "substrate") {
    input = (
      <select value={String(values[key] ?? "")} onChange={(e) => set(key, e.target.value)}>
        <option value="">{key === "substrate" ? `(default ${String(def ?? "")})` : "choose ..."}</option>
        {materials.map((m) => <option key={m}>{m}</option>)}
      </select>
    );
  } else if (prop.type === "boolean") {
    const v = values[key];
    input = <input type="checkbox" checked={v === undefined ? Boolean(def) : Boolean(v)} onChange={(e) => set(key, e.target.checked)} />;
  } else {
    const num = prop.type === "number" || prop.type === "integer";
    input = (
      <input type={num ? "number" : "text"} step={prop.type === "integer" ? 1 : "any"}
        placeholder={prop.type === "array" ? "comma separated" : def === undefined ? "" : String(def)}
        value={String(values[key] ?? "")} onChange={(e) => set(key, e.target.value)} />
    );
  }
  return <label className={required ? "req" : ""}><span>{label}</span>{input}</label>;
}

// ---------------------------------------------------------------- jobs
function Jobs({ selected, setSelected }: { selected: string | null; setSelected: (id: string) => void }) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [err, setErr] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try { setJobs(await api<Job[]>("/jobs")); setErr(null); } catch (e) { setErr((e as Error).message); }
  }, []);
  useEffect(() => { refresh(); const t = setInterval(refresh, 2000); return () => clearInterval(t); }, [refresh]);

  const act = async (id: string, what: "cancel" | "resume") => {
    try { await post(`/jobs/${id}/${what}`); } catch (e) { setErr((e as Error).message); }
    refresh();
  };

  return (
    <section>
      {err && <p className="msg err">{err}</p>}
      {jobs.length === 0 ? <p className="note">No jobs yet.</p> : (
        <table className="jobs">
          <thead><tr><th>Name</th><th>State</th><th>Progress</th><th>Now</th><th>Created</th><th /></tr></thead>
          <tbody>
            {jobs.map((j) => (
              <tr key={j.id} className={j.id === selected ? "click sel" : "click"} onClick={() => setSelected(j.id)}>
                <td>{j.name || j.kind}</td>
                <td><span className={`st ${j.state}`}>{j.state}</span></td>
                <td><Bar frac={j.progress} /></td>
                <td className="note">{j.error || [j.step, j.detail].filter(Boolean).join(" · ")}</td>
                <td className="note">{j.created ? new Date(j.created).toLocaleString() : ""}</td>
                <td onClick={(e) => e.stopPropagation()}>
                  {(j.state === "running" || j.state === "queued") && <button className="small" onClick={() => act(j.id, "cancel")}>Cancel</button>}
                  {(j.state === "failed" || j.state === "cancelled") && <button className="small" onClick={() => act(j.id, "resume")}>Resume</button>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {selected && <JobDetail key={selected} id={selected} />}
    </section>
  );
}

interface FileEntry { path: string; bytes: number }

function JobDetail({ id }: { id: string }) {
  const [job, setJob] = useState<Job | null>(null);
  const [log, setLog] = useState("");
  const [files, setFiles] = useState<FileEntry[]>([]);
  const [report, setReport] = useState<string | null>(null);
  const offset = useRef(0);
  const lastState = useRef<string | null>(null);
  const logEl = useRef<HTMLPreElement>(null);

  useEffect(() => {
    let stop = false;
    const tick = async () => {
      try {
        const j = await api<Job>(`/jobs/${id}`);
        if (stop) return;
        setJob(j);
        const lg = await api<{ text: string; offset: number }>(`/jobs/${id}/log?offset=${offset.current}`);
        if (stop) return;
        if (lg.text) setLog((s) => s + lg.text);
        offset.current = lg.offset;
        if (lastState.current !== j.state || j.state === "running") {
          lastState.current = j.state;
          const fs = await api<FileEntry[]>(`/jobs/${id}/files`);
          if (stop) return;
          setFiles(fs);
          if (fs.some((f) => f.path === "report.md")) {
            const r = await fetch(`${BASE}/jobs/${id}/files/report.md`);
            if (!stop && r.ok) setReport(await r.text());
          }
        }
      } catch { /* the jobs table shows the error */ }
    };
    tick(); const t = setInterval(tick, 2000);
    return () => { stop = true; clearInterval(t); };
  }, [id]);

  useEffect(() => { if (logEl.current) logEl.current.scrollTop = logEl.current.scrollHeight; }, [log]);

  if (!job) return null;
  const r = job.result || {};
  const summary = job.state === "done"
    ? (r.summary || [r.status && `status ${r.status}`, r.trust && `trust level ${r.trust}`].filter(Boolean).join(", ") || "finished")
    : job.error || [job.step, job.detail].filter(Boolean).join(" · ");
  return (
    <div className="detail">
      <h2>{job.name || job.kind} <span className={`st ${job.state}`}>{job.state}</span></h2>
      <p>{summary}</p>
      <div className="cols">
        <div>
          <h3>Report</h3>
          <div className="report">{report ? <Markdown text={report} /> : <p className="note">No report yet.</p>}</div>
        </div>
        <div>
          <h3>Files</h3>
          <table><tbody>
            {files.length ? files.map((f) => (
              <tr key={f.path}><td><a href={`${BASE}/jobs/${id}/files/${encodeURI(f.path)}`}
                onClick={(e) => { e.preventDefault(); openExternal(e.currentTarget.href); }}>{f.path}</a></td>
                <td className="note">{(f.bytes / 1024).toFixed(1)} kB</td></tr>
            )) : <tr><td className="note">none yet</td></tr>}
          </tbody></table>
          <h3>Log</h3>
          <pre className="log" ref={logEl}>{log}</pre>
        </div>
      </div>
    </div>
  );
}

function Bar({ frac }: { frac: number | null | undefined }) {
  const pct = Math.round(100 * Math.min(1, Math.max(0, frac || 0)));
  return <div className="bar" title={`${pct} %`}><i style={{ width: `${pct}%` }} /></div>;
}

// ---------------------------------------------------------------- running computations
function Runs() {
  const [runs, setRuns] = useState<Run[] | null>(null);
  useEffect(() => {
    let stop = false;
    const tick = () => api<Run[]>("/runs").then((r) => { if (!stop) setRuns(r); }).catch(() => undefined);
    tick(); const t = setInterval(tick, 5000);
    return () => { stop = true; clearInterval(t); };
  }, []);
  if (runs === null) return <p className="note">Loading ...</p>;
  if (!runs.length) return <p className="note">No active run. Computations started from here or from the command line appear in this list.</p>;
  return (
    <section>
      {runs.map((r) => (
        <div className="run" key={`${r.pid}-${r.label}`}>
          <h3>{r.label} <span className="note">[{r.kind}, pid {r.pid}{r.workers ? `, ${r.workers} parallel` : ""}]</span></h3>
          {r.total ? (
            <>
              <Bar frac={r.done / r.total} />
              <p>{r.done} / {r.total} ({Math.round((100 * r.done) / r.total)} %) · {r.seconds_left != null ? `about ${fmtSeconds(r.seconds_left)} left` : "time left: estimated after the first steps"}</p>
              {Object.keys(r.kinds || {}).length > 0 && (
                <table className="kinds"><tbody>
                  {Object.entries(r.kinds).map(([k, n]) => <tr key={k}><td>{k}</td><td>{r.done_by_kind?.[k] ?? 0} / {n}</td></tr>)}
                </tbody></table>
              )}
            </>
          ) : <p className="note">no step count</p>}
          {r.phase && <p className="note">{r.phase}</p>}
        </div>
      ))}
    </section>
  );
}

// ---------------------------------------------------------------- validation
const METRIC_NAMES: Record<string, string> = { z_focus: "focus", fwhm: "FWHM perp. to E", fwhm_par: "FWHM par. to E", eff_relative: "relative efficiency" };

function ValidationView() {
  const [v, setV] = useState<Validation | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api<Validation>("/validation/v2").then(setV).catch((e: Error) => setErr(e.message)); }, []);
  const fmt = useMemo(() => (x: { max_abs: number; relative: boolean } | null | undefined) =>
    x == null ? "–" : x.relative ? `${(100 * x.max_abs).toFixed(1)} %` : x.max_abs.toFixed(3), []);
  if (err) return <p className="msg err">{err}</p>;
  if (!v) return <p className="note">Loading ...</p>;
  if (!v.lenses) return <p className="note">No validation records found.</p>;
  return (
    <section>
      <h2>Model against FDTD (V2 lenses)</h2>
      <p className="note">Largest deviation from FDTD on {v.lenses} small lenses ({v.n_independent} computed after the method was fixed).</p>
      <table><thead><tr><th>Metric</th><th>LPA</th><th>High fidelity</th></tr></thead>
        <tbody>{Object.keys(METRIC_NAMES).map((k) => (
          <tr key={k}><td>{METRIC_NAMES[k]}</td><td>{fmt(v.lpa_metrics?.[k])}</td><td>{fmt(v.metrics?.[k])}</td></tr>
        ))}</tbody>
      </table>
      <p className="note">Records: {(v.files || []).join(", ")}</p>
    </section>
  );
}
