// Client of the local service (rcwa/service.py). In the browser the page is served by the
// service itself (same origin); in the Tauri window the service runs beside it on port 8765.
const inTauri = typeof window !== "undefined" && ("__TAURI_INTERNALS__" in window || window.location.protocol === "tauri:");
export const BASE: string = inTauri ? "http://127.0.0.1:8765" : "";

/** Open a service file in the system's default program (desktop window) or a new tab (browser). */
export async function openExternal(url: string): Promise<void> {
  if (inTauri) {
    const { openUrl } = await import("@tauri-apps/plugin-opener");
    await openUrl(url);
  } else {
    window.open(url, "_blank", "noopener");
  }
}

export async function api<T = unknown>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(BASE + path, init);
  const text = await r.text();
  let body: unknown = text;
  try { body = JSON.parse(text); } catch { /* plain text */ }
  if (!r.ok) {
    const detail = typeof body === "object" && body && "detail" in body ? String((body as { detail: unknown }).detail) : `${r.status} ${text}`;
    throw new Error(detail);
  }
  return body as T;
}

export const post = <T = unknown>(path: string, body?: unknown) =>
  api<T>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });

export interface Job {
  id: string; kind: string; name: string | null; state: "queued" | "running" | "done" | "failed" | "cancelled";
  progress: number; step: string | null; detail?: string | null; created: string; finished?: string; error: string | null;
  result?: { status?: string; trust?: string; summary?: string; figure?: string } | null;
}
export interface Run {
  label: string; kind: string; pid: number; started: string; total: number | null; done: number;
  done_by_kind: Record<string, number>; kinds: Record<string, number>; seconds_left?: number; phase: string | null;
  workers?: number; info?: Record<string, string>;
}
export interface SchemaProp { type: string; default?: unknown; properties?: Record<string, SchemaProp>; required?: string[] }
export interface Schema { properties: Record<string, SchemaProp>; required?: string[] }
export interface ExperimentType { name: string; doc: string; params: { key: string; default: string }[] }
export interface Metric { max_abs: number; mean_signed: number; relative: boolean; n: number }
export interface Validation { lenses: number; n_independent?: number; files?: string[];
  metrics?: Record<string, Metric | null>; lpa_metrics?: Record<string, Metric | null> }

export function fmtSeconds(s: number): string {
  if (s < 120) return `${Math.round(s)} s`;
  const m = Math.round(s / 60);
  return m < 120 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
}
