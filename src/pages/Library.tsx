import { useCallback, useEffect, useRef, useState } from "react";
import { SamplePlayer } from "../components/AudioArtifact";
import { ConfirmDialog } from "../components/Dialog";
import { api } from "../lib/api";
import { useApp } from "../lib/app";
import { fmtAgo, fmtBytes, fmtDur, waveformBars } from "../lib/format";
import { go } from "../lib/route";
import { forgetVoice, MAX_VOICE_NAME, renameVoice, useVoiceName } from "../lib/voiceNames";
import type { Job } from "../types";

export function LibraryPage() {
  const app = useApp();
  const [voices, setVoices] = useState<Job[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [framework, setFramework] = useState("all");
  const [removing, setRemoving] = useState<Job | null>(null);
  const [busy, setBusy] = useState(false);
  const displayName = useVoiceName();
  const { fail, toast, refreshJobs } = app;

  const load = useCallback(async () => {
    try {
      setVoices(await api.voices());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);
  useEffect(() => {
    void load();
  }, [load, app.jobs.length]);

  const remove = async () => {
    if (!removing) return;
    setBusy(true);
    try {
      await api.deleteJob(removing.id);
      forgetVoice(removing.id);
      setVoices((list) => list?.filter((v) => v.id !== removing.id) ?? null);
      toast(`Deleted ${displayName(removing)}`);
      setRemoving(null);
      void refreshJobs();
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };

  const header = (count: number | null) => (
    <div className="list-head" style={{ marginTop: 0 }}>
      <h2>
        Your Cloned Voices {count !== null && <span className="tag">{count} trained</span>}
      </h2>
      <a className="btn dark sm" href="#/clone">
        <span className="spark" aria-hidden="true">
          ✦
        </span>{" "}
        Train a new voice
      </a>
    </div>
  );

  if (voices === null && error)
    return (
      <>
        {header(null)}
        <div className="empty" role="alert">
          <h3>Could not load your voices</h3>
          <p>{error}</p>
          <button className="btn dark" type="button" onClick={() => void load()}>
            Try again
          </button>
        </div>
      </>
    );
  if (voices === null)
    return (
      <div className="boot" role="status">
        Loading voices…
      </div>
    );

  const frameworks = [...new Set(voices.map((v) => v.framework))];
  const needle = query.trim().toLowerCase();
  const shown = voices.filter(
    (v) =>
      (framework === "all" || v.framework === framework) &&
      (!needle || displayName(v).toLowerCase().includes(needle)),
  );
  const fwName = (id: string) => app.frameworks.find((f) => f.id === id)?.name ?? id;

  return (
    <>
      {header(voices.length)}
      {error && (
        <div className="alert bad row between" role="alert">
          <span>Could not refresh the library: {error}</span>
          <button className="btn sm" type="button" onClick={() => void load()}>
            Retry
          </button>
        </div>
      )}
      {voices.length === 0 ? (
        <div className="empty">
          <h3>No voices yet</h3>
          <p>Train your first voice and it will appear here, ready to preview, download or use for generation.</p>
          <a className="btn dark" href="#/clone">
            Start cloning
          </a>
        </div>
      ) : (
        <>
          <div className="row between toolbar">
            <input
              type="search"
              className="search"
              placeholder="Search voices…"
              aria-label="Search voices"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {frameworks.length > 1 && (
              <div className="seg" role="group" aria-label="Filter by framework">
                {["all", ...frameworks].map((id) => (
                  <button
                    key={id}
                    type="button"
                    className={framework === id ? "on" : ""}
                    aria-pressed={framework === id}
                    onClick={() => setFramework(id)}
                  >
                    {id === "all" ? "All voices" : fwName(id)}
                  </button>
                ))}
              </div>
            )}
          </div>
          {shown.length === 0 ? (
            <div className="empty" role="status">
              <h3>No matching voices</h3>
              <p>Nothing matches “{query.trim()}”. Try another name or clear the filters.</p>
              <button
                className="btn"
                type="button"
                onClick={() => {
                  setQuery("");
                  setFramework("all");
                }}
              >
                Clear filters
              </button>
            </div>
          ) : (
            <ul className="plain" aria-label="Trained voices">
              {shown.map((v) => (
                <li key={v.id}>
                  <VoiceRow voice={v} onDelete={() => setRemoving(v)} />
                </li>
              ))}
            </ul>
          )}
        </>
      )}
      {removing && (
        <ConfirmDialog
          title={`Delete “${displayName(removing)}”?`}
          message="The trained model, its sample and its logs are removed from this computer. This cannot be undone."
          confirmLabel="Delete voice"
          danger
          busy={busy}
          onConfirm={() => void remove()}
          onCancel={() => setRemoving(null)}
        />
      )}
    </>
  );
}

function VoiceRow({ voice: v, onDelete }: { voice: Job; onDelete: () => void }) {
  const app = useApp();
  const displayName = useVoiceName();
  const name = displayName(v);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(name);
  const renameBtn = useRef<HTMLButtonElement>(null);
  const fw = app.frameworks.find((f) => f.id === v.framework);
  const model = v.artifacts.find((a) => a.kind === "model" && a.downloaded);
  const sample = v.artifacts.find((a) => a.kind === "audio" && a.downloaded);
  const bars = waveformBars(v.id);

  const save = async () => {
    if (!model) return;
    try {
      const dest = await api.exportArtifact(v.id, model.name);
      if (dest) app.toast(`Saved to ${dest}`);
    } catch (e) {
      app.fail(e);
    }
  };
  const startEdit = () => {
    setDraft(name);
    setEditing(true);
  };
  const finishEdit = (commit: boolean) => {
    if (commit) {
      renameVoice(v.id, draft, v.name);
      app.toast("Voice renamed");
    }
    setEditing(false);
    // Return focus to the control that started the edit.
    setTimeout(() => renameBtn.current?.focus(), 0);
  };

  return (
    <article className="item" aria-label={name}>
      <SamplePlayer jobId={sample ? v.id : null} name={sample?.name ?? null} label={`${name} sample`} />
      <div className="meta">
        {editing ? (
          <form
            className="row rename"
            onSubmit={(e) => {
              e.preventDefault();
              finishEdit(true);
            }}
          >
            <input
              type="text"
              aria-label="Voice name"
              value={draft}
              maxLength={MAX_VOICE_NAME}
              autoFocus
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  e.preventDefault();
                  finishEdit(false);
                }
              }}
            />
            <button className="btn sm dark" type="submit" disabled={!draft.trim()}>
              Save
            </button>
            <button className="btn sm" type="button" onClick={() => finishEdit(false)}>
              Cancel
            </button>
          </form>
        ) : (
          <h3>
            {name} <span className="tag gold">{fw?.name ?? v.framework}</span>
            {v.gpuInfo?.name && <span className="tag">{v.gpuInfo.name}</span>}
          </h3>
        )}
        <div className="sub">
          <span className="hl">{fmtBytes(model?.size)}</span>
          <span aria-hidden="true">•</span>
          <span>Trained {fmtAgo(v.finishedAt)}</span>
          <span aria-hidden="true">•</span>
          <span>
            {fmtDur((v.finishedAt ?? 0) - (v.startedAt ?? 0))} on {v.gpu}
          </span>
          {!sample && (
            <>
              <span aria-hidden="true">•</span>
              <span>No test sample</span>
            </>
          )}
        </div>
      </div>
      <div className="waveform" aria-hidden="true">
        {bars.map((h, i) => (
          <i key={i} className={i < 7 ? "g" : ""} style={{ height: h }} />
        ))}
      </div>
      <div className="row">
        <button className="btn sm soft" type="button" onClick={() => go(`#/generate?voice=${v.id}`)}>
          <span style={{ color: "#d97706" }} aria-hidden="true">
            ⚡
          </span>{" "}
          Use voice
        </button>
        <button
          className="btn sm"
          type="button"
          disabled={!model}
          title={model ? undefined : "The model file is not on this computer"}
          onClick={() => void save()}
        >
          Download model
        </button>
        <button
          ref={renameBtn}
          className="btn sm"
          type="button"
          aria-label={`Rename ${name}`}
          disabled={editing}
          onClick={startEdit}
        >
          Rename
        </button>
        <a className="btn sm" href={`#/job/${v.id}`} aria-label={`Details of ${name}`}>
          Details
        </a>
        <button className="btn sm danger" type="button" aria-label={`Delete ${name}`} onClick={onDelete}>
          Delete
        </button>
      </div>
    </article>
  );
}
