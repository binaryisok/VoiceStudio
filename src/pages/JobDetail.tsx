import { useEffect, useRef, useState } from "react";
import { AudioArtifact } from "../components/AudioArtifact";
import { QualityReportCard } from "../components/QualityReport";
import { api } from "../lib/api";
import { useApp } from "../lib/app";
import { fmtBytes, fmtDur } from "../lib/format";
import { go } from "../lib/route";
import { isLive, type Job } from "../types";
import { STATE_TAG } from "./Jobs";

const ICON: Record<string, string> = { done: "✓", failed: "✕", running: "", pending: "", skipped: "" };
const MAX_LOG_LINES = 4000;

export function JobDetailPage({ id }: { id: string }) {
  const app = useApp();
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lines, setLines] = useState<string[]>([]);
  const [follow, setFollow] = useState(true);
  const consoleRef = useRef<HTMLDivElement>(null);
  const { refreshJobs } = app;

  useEffect(() => {
    let alive = true;
    let since = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;
    setJob(null);
    setLines([]);
    setError(null);
    const tick = async () => {
      try {
        const [current, chunk] = await Promise.all([api.job(id), api.jobLogs(id, since)]);
        if (!alive) return;
        since = chunk.next;
        setJob(current);
        if (chunk.lines.length) setLines((prev) => [...prev, ...chunk.lines].slice(-MAX_LOG_LINES));
        if (isLive(current)) timer = setTimeout(() => void tick(), 1500);
        else void refreshJobs();
      } catch (e) {
        if (alive) setError(e instanceof Error ? e.message : String(e));
      }
    };
    void tick();
    return () => {
      alive = false;
      if (timer) clearTimeout(timer);
    };
  }, [id, refreshJobs]);

  useEffect(() => {
    const el = consoleRef.current;
    if (follow && el) el.scrollTop = el.scrollHeight;
  }, [lines, follow]);

  if (error)
    return (
      <div className="empty" role="alert">
        <h3>Could not load this job</h3>
        <p>{error}</p>
        <a className="btn" href="#/jobs">
          Back to the job queue
        </a>
      </div>
    );
  if (!job)
    return (
      <div className="boot" role="status">
        Loading job…
      </div>
    );

  const fw = app.frameworks.find((f) => f.id === job.framework);
  const task = fw?.tasks.find((t) => t.id === job.task);
  const live = isLive(job);
  const pct = Math.round(job.progress * 100);

  const cancel = async () => {
    if (!window.confirm("Cancel this job? The Colab VM will be released and progress lost.")) return;
    try {
      setJob(await api.cancelJob(job.id));
    } catch (e) {
      app.fail(e);
    }
  };
  const remove = async () => {
    if (!window.confirm("Delete this job and its downloaded files from this computer?")) return;
    try {
      await api.deleteJob(job.id);
      void refreshJobs();
      go("#/jobs");
    } catch (e) {
      app.fail(e);
    }
  };
  const save = async (name: string) => {
    try {
      const dest = await api.exportArtifact(job.id, name);
      if (dest) app.toast(`Saved to ${dest}`);
    } catch (e) {
      app.fail(e);
    }
  };
  const reveal = (name: string) => api.revealArtifact(job.id, name).catch(app.fail);

  const kv: [string, string][] = [
    ["Session", job.session ?? "–"],
    ["GPU", job.gpuInfo?.name ? `${job.gpuInfo.name} · ${job.gpuInfo.vram_gb ?? "?"} GB` : job.gpu],
    ["Started", job.startedAt ? new Date(job.startedAt * 1000).toLocaleString() : "–"],
    ["Duration", job.startedAt ? fmtDur((job.finishedAt ?? Date.now() / 1000) - job.startedAt) : "–"],
    ["Job ID", job.id],
  ];

  return (
    <>
      <div className="row between" style={{ marginBottom: 18 }}>
        <div>
          <a href="#/jobs" className="linkbtn">
            ← All jobs
          </a>
          <h1 style={{ margin: "6px 0 4px", fontSize: 24, letterSpacing: "-0.02em" }}>{job.name}</h1>
          <div className="row">
            <span className="tag gold">
              {fw?.name ?? job.framework} · {task?.label ?? job.task}
            </span>
            <span className="tag">
              {job.gpu}
              {job.highMem ? " high-mem" : ""}
            </span>
            <span className={`tag ${STATE_TAG[job.state] ?? ""}`}>{job.state}</span>
          </div>
        </div>
        <div className="row">
          {live ? (
            <button className="btn danger" type="button" onClick={() => void cancel()}>
              Cancel job
            </button>
          ) : (
            <button className="btn danger" type="button" onClick={() => void remove()}>
              Delete
            </button>
          )}
          {job.colabUrl && (
            <button className="btn" type="button" onClick={() => void api.openUrl(job.colabUrl as string).catch(app.fail)}>
              Open in Colab
            </button>
          )}
        </div>
      </div>

      {job.state === "failed" && (
        <div className="alert bad">
          <b>Job failed.</b> {job.error ?? ""}
        </div>
      )}
      {job.state === "completed" && (
        <div className="alert ok">
          <b>Done.</b> Your files are downloaded and ready below.
        </div>
      )}
      {job.state === "cancelled" && (
        <div className="alert info">This job was cancelled and its Colab VM released.</div>
      )}

      <div className="grid2" style={{ gridTemplateColumns: "340px 1fr" }}>
        <div>
          <div className="card" style={{ padding: 20 }}>
            <div className="row between" style={{ marginBottom: 8 }}>
              <b style={{ fontSize: 13 }}>{job.phase}</b>
              <span className="mono" style={{ fontSize: 12 }}>
                {pct}%
              </span>
            </div>
            <div className="bar lg">
              <div style={{ width: `${pct}%` }} />
            </div>
            <div className="job-steps" style={{ marginTop: 14 }}>
              {job.steps.map((s) => (
                <div key={s.id} className={`jstep ${s.status}`}>
                  <span className={`st-ico ${s.status}`}>{ICON[s.status]}</span>
                  <span>
                    {s.label}
                    {s.status === "running" && s.progress > 0 && (
                      <span className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
                        {" "}
                        {Math.round(s.progress * 100)}%
                      </span>
                    )}
                  </span>
                  <span className="mono" style={{ fontSize: 11, color: "var(--faint)" }}>
                    {s.seconds != null ? fmtDur(s.seconds) : s.status === "skipped" ? "skipped" : ""}
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="card" style={{ padding: 20 }}>
            <b style={{ fontSize: 13 }}>Outputs</b>
            {job.artifacts.length === 0 && (
              <p style={{ fontSize: 12, color: "var(--muted)", margin: "8px 0 0" }}>
                Files appear here when the pipeline produces them.
              </p>
            )}
            {job.artifacts.map((a) => (
              <div key={a.name} style={{ marginTop: 12, paddingTop: 12, borderTop: "1px solid #f1f5f9" }}>
                <div className="row between">
                  <span style={{ fontWeight: 500, fontSize: 13 }}>
                    {a.primary ? "★ " : ""}
                    {a.name}
                  </span>
                  <span className="tag">{fmtBytes(a.size)}</span>
                </div>
                {a.downloaded && a.kind === "audio" && <AudioArtifact jobId={job.id} name={a.name} />}
                {a.downloaded ? (
                  <div className="row" style={{ marginTop: 8 }}>
                    <button className="btn sm dark" type="button" onClick={() => void save(a.name)}>
                      Download
                    </button>
                    <button className="btn sm" type="button" onClick={() => void reveal(a.name)}>
                      Show in folder
                    </button>
                  </div>
                ) : (
                  <div className="mono" style={{ fontSize: 11, color: "var(--faint)", marginTop: 6 }}>
                    {live ? "Will download when the job finishes" : "Not downloaded"}
                  </div>
                )}
              </div>
            ))}
          </div>

          {job.quality && <QualityReportCard report={job.quality} />}

          <div className="card" style={{ padding: 20 }}>
            <dl className="kv">
              {kv.map(([k, v]) => (
                <div key={k} style={{ display: "contents" }}>
                  <dt>{k}</dt>
                  <dd>{v}</dd>
                </div>
              ))}
            </dl>
          </div>
        </div>

        <div className="card" style={{ padding: 16 }}>
          <div className="row between" style={{ marginBottom: 10 }}>
            <b style={{ fontSize: 13 }}>Colab output</b>
            <label className="toggle" style={{ fontSize: 12 }}>
              <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> Follow
            </label>
          </div>
          <div className="console" ref={consoleRef}>
            {lines.map((line, i) => (
              <div
                key={i}
                className={line.startsWith("[voicestudio]") ? "vs" : /error|traceback|exception/i.test(line) ? "err" : undefined}
              >
                {line}
              </div>
            ))}
          </div>
        </div>
      </div>
    </>
  );
}
