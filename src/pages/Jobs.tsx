import { useState } from "react";
import { BatchList } from "../components/BatchList";
import { ConfirmDialog } from "../components/Dialog";
import { Progress } from "../components/Progress";
import { api } from "../lib/api";
import { useApp } from "../lib/app";
import { clearFinishedBatches, useBatches } from "../lib/batch";
import { fmtAgo } from "../lib/format";
import { isLive, type Job } from "../types";

export const STATE_TAG: Record<string, string> = {
  completed: "ok",
  failed: "bad",
  cancelled: "",
  queued: "run",
  provisioning: "run",
  uploading: "run",
  running: "run",
  downloading: "run",
  stopping: "run",
};

type Filter = "all" | "active" | "completed" | "failed";

const FILTERS: { id: Filter; label: string; test: (j: Job) => boolean }[] = [
  { id: "all", label: "All", test: () => true },
  { id: "active", label: "Active", test: isLive },
  { id: "completed", label: "Completed", test: (j) => j.state === "completed" },
  { id: "failed", label: "Failed", test: (j) => j.state === "failed" || j.state === "cancelled" },
];

const EMPTY: Record<Filter, { title: string; text: string }> = {
  all: { title: "No jobs yet", text: "Training and generation runs show up here with live status and logs." },
  active: { title: "Nothing running", text: "Jobs that are queued or running on Colab appear here." },
  completed: { title: "No completed jobs", text: "Finished runs and their downloads appear here." },
  failed: { title: "No failed jobs", text: "Failed or cancelled runs appear here." },
};

export function JobsPage() {
  const app = useApp();
  const { jobs } = app;
  const batches = useBatches();
  const [filter, setFilter] = useState<Filter>("all");
  const [cancelling, setCancelling] = useState<Job | null>(null);
  const [busy, setBusy] = useState(false);

  const active = jobs.filter(isLive);
  const current = FILTERS.find((f) => f.id === filter)!;
  // Live jobs are pinned to the top in their own list; the rest is history.
  const history = jobs.filter((j) => !isLive(j) && current.test(j));
  const showActive = filter === "all" || filter === "active";
  const nothing = (showActive ? active.length : 0) + history.length === 0;
  const finishedBatches = batches.some((b) => !b.running);

  const cancel = async () => {
    if (!cancelling) return;
    setBusy(true);
    try {
      await api.cancelJob(cancelling.id);
      app.toast("Cancelling. The Colab VM is released first.");
      setCancelling(null);
      void app.refreshJobs();
    } catch (e) {
      app.fail(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <div className="list-head" style={{ marginTop: 0 }}>
        <h2>
          Job queue <span className="tag">{jobs.length}</span>
        </h2>
        <div className="seg" role="group" aria-label="Filter jobs">
          {FILTERS.map((f) => {
            const count = f.id === "all" ? jobs.length : jobs.filter(f.test).length;
            return (
              <button
                key={f.id}
                type="button"
                className={filter === f.id ? "on" : ""}
                aria-pressed={filter === f.id}
                onClick={() => setFilter(f.id)}
              >
                {f.label} {count > 0 && <span className="count-sm">{count}</span>}
              </button>
            );
          })}
        </div>
      </div>
      <p className="sr-only" role="status" aria-live="polite">
        {active.length ? `${active.length} ${active.length === 1 ? "job" : "jobs"} running` : "No jobs running"}
      </p>

      {batches.length > 0 && showActive && (
        <section aria-labelledby="batches-head" className="section">
          <div className="list-head" style={{ marginTop: 0 }}>
            <h2 id="batches-head">
              Batches <span className="tag">{batches.length}</span>
            </h2>
            {finishedBatches && (
              <button className="btn sm" type="button" onClick={clearFinishedBatches}>
                Clear finished
              </button>
            )}
          </div>
          {batches.map((b) => (
            <BatchList key={b.id} batch={b} />
          ))}
        </section>
      )}

      {nothing ? (
        <div className="empty">
          <h3>{EMPTY[filter].title}</h3>
          <p>{EMPTY[filter].text}</p>
          {filter === "all" ? (
            <div className="row" style={{ justifyContent: "center" }}>
              <a className="btn dark" href="#/clone">
                Train a voice
              </a>
              <a className="btn" href="#/generate">
                Generate speech
              </a>
            </div>
          ) : (
            <button className="btn" type="button" onClick={() => setFilter("all")}>
              Show all jobs
            </button>
          )}
        </div>
      ) : (
        <>
          {showActive && active.length > 0 && (
            <section aria-labelledby="active-head">
              <h3 className="group-head" id="active-head">
                Active <span className="tag run">{active.length}</span>
              </h3>
              <ul className="plain">
                {active.map((j) => (
                  <li key={j.id}>
                    <JobRow job={j} onCancel={() => setCancelling(j)} />
                  </li>
                ))}
              </ul>
            </section>
          )}
          {history.length > 0 && (
            <section aria-labelledby="history-head">
              <h3 className="group-head" id="history-head">
                {filter === "all" || filter === "active" ? "History" : current.label}{" "}
                <span className="tag">{history.length}</span>
              </h3>
              <ul className="plain">
                {history.map((j) => (
                  <li key={j.id}>
                    <JobRow job={j} />
                  </li>
                ))}
              </ul>
            </section>
          )}
        </>
      )}

      {cancelling && (
        <ConfirmDialog
          title={`Cancel “${cancelling.name}”?`}
          message="The Colab VM will be released and the progress of this job is lost."
          confirmLabel="Cancel job"
          danger
          busy={busy}
          onConfirm={() => void cancel()}
          onCancel={() => setCancelling(null)}
        />
      )}
    </>
  );
}

function JobRow({ job: j, onCancel }: { job: Job; onCancel?: () => void }) {
  const { frameworks } = useApp();
  const fw = frameworks.find((f) => f.id === j.framework);
  const task = fw?.tasks.find((t) => t.id === j.task);
  const pct = Math.round(j.progress * 100);
  const live = isLive(j);
  return (
    <article className="item" aria-label={`${j.name}, ${j.state}`}>
      <div className="meta">
        <h3>
          <a className="item-link" href={`#/job/${j.id}`}>
            {j.name}
          </a>{" "}
          <span className={`tag ${STATE_TAG[j.state] ?? ""}`}>{j.state}</span>
        </h3>
        <div className="sub">
          <span className="hl">
            {fw?.name ?? j.framework} · {task?.label ?? j.task}
          </span>
          <span aria-hidden="true">•</span>
          <span>{j.gpu}</span>
          <span aria-hidden="true">•</span>
          <span>{fmtAgo(j.createdAt)}</span>
          <span aria-hidden="true">•</span>
          <span>{j.phase}</span>
        </div>
        {j.state === "failed" && j.error && <div className="note bad">{j.error}</div>}
      </div>
      <div style={{ width: 180 }}>
        <Progress value={pct} label={`${j.name} progress`} />
        <div className="mono" style={{ fontSize: 10, color: "var(--faint)", marginTop: 4, textAlign: "right" }}>
          {pct}%
        </div>
      </div>
      {live && onCancel && j.state !== "stopping" && (
        <button className="btn sm danger" type="button" aria-label={`Cancel ${j.name}`} onClick={onCancel}>
          Cancel
        </button>
      )}
    </article>
  );
}
