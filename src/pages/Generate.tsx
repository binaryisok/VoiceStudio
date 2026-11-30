import { useEffect, useState } from "react";
import { BatchList } from "../components/BatchList";
import { ConnectBanner, FilePicker, FrameworkGrid, GpuPicker, ParamsBlock, StepsPicker } from "../components/forms";
import { api } from "../lib/api";
import { useApp } from "../lib/app";
import { MAX_BATCH_LINES, splitLines, startBatch, useBatches } from "../lib/batch";
import { useDraft } from "../lib/draft";
import { fmtAgo } from "../lib/format";
import type { Route } from "../lib/route";
import { useVoiceName } from "../lib/voiceNames";
import type { InputRef, Job, PickedFile } from "../types";

/** Batches shown under the form; the Jobs page lists all of them. */
const RECENT_BATCHES = 3;

export function GeneratePage({ route }: { route: Route }) {
  const app = useApp();
  const [d, set] = useDraft("generate", {
    framework: "f5_tts",
    voice: "",
    uploads: {} as Record<string, PickedFile>,
    gpu: null as string | null,
    steps: null as string[] | null,
    params: {} as Record<string, unknown>,
    mode: "single" as "single" | "batch",
    batchText: "",
  });
  const [voices, setVoices] = useState<Job[]>([]);
  const [voicesError, setVoicesError] = useState<string | null>(null);
  const batches = useBatches();
  const displayName = useVoiceName();

  // "Use voice" in the library links here with ?voice=<job id>.
  const wanted = route.query.get("voice");
  useEffect(() => {
    if (!wanted) return;
    const job = app.jobs.find((j) => j.id === wanted);
    if (job && (job.id !== d.voice || job.framework !== d.framework)) {
      set({ framework: job.framework, voice: job.id, params: {}, steps: null });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wanted, app.jobs]);

  const fw = app.frameworks.find((f) => f.id === d.framework) ?? app.frameworks[0];
  const task = fw?.tasks.find((t) => t.id === "infer");
  const fwId = fw?.id;
  useEffect(() => {
    if (!fwId) return;
    let alive = true;
    api
      .voices(fwId)
      .then((list) => {
        if (!alive) return;
        setVoices(list);
        setVoicesError(null);
      })
      .catch((e: unknown) => {
        if (!alive) return;
        setVoices([]);
        setVoicesError(e instanceof Error ? e.message : String(e));
      });
    return () => {
      alive = false;
    };
  }, [fwId, app.jobs.length]);

  if (!fw || !task)
    return (
      <div className="boot" role="status">
        Loading frameworks…
      </div>
    );
  const gpu = d.gpu ?? task.recommendedGpu;
  const voice = voices.some((v) => v.id === d.voice) ? d.voice : "";
  // Batch mode feeds one line per job into the task's free-text parameter.
  const textParam = task.params.find((p) => p.type === "textarea");
  const batchMode = d.mode === "batch" && !!textParam;
  const lines = batchMode ? splitLines(d.batchText) : [];
  const shownTask = batchMode ? { ...task, params: task.params.filter((p) => p !== textParam) } : task;

  const collectInputs = (): Record<string, InputRef> | null => {
    const inputs: Record<string, InputRef> = {};
    for (const inp of task.inputs) {
      const upload = d.uploads[inp.key];
      if (inp.kind === "voice" && upload) inputs[inp.key] = { uploadId: upload.id };
      else if (inp.kind === "voice" && voice) inputs[inp.key] = { voiceId: voice };
      else if (upload) inputs[inp.key] = { uploadId: upload.id };
      else if (inp.required) {
        app.toast(`${inp.label} is required.`, true);
        return null;
      }
    }
    return inputs;
  };

  const startQueue = () => {
    if (!textParam) return;
    if (!app.status?.connected) {
      void app.connect();
      return;
    }
    if (!lines.length) {
      app.toast("Add at least one line of text, one per audio file.", true);
      return;
    }
    if (lines.length > MAX_BATCH_LINES) {
      app.toast(`A batch can have at most ${MAX_BATCH_LINES} lines.`, true);
      return;
    }
    const inputs = collectInputs();
    if (!inputs) return;
    const chosen = voices.find((v) => v.id === voice);
    startBatch({
      name: `${chosen ? displayName(chosen) : fw.name} batch`,
      textKey: textParam.key,
      lines,
      request: {
        framework: fw.id,
        task: "infer",
        gpu,
        highMem: app.settings.highMem,
        steps: d.steps,
        params: d.params,
        inputs,
      },
    });
    app.toast(`Queued ${lines.length} ${lines.length === 1 ? "line" : "lines"} on Google Colab`);
  };

  const start = () => {
    if (batchMode) return startQueue();
    const inputs = collectInputs();
    if (!inputs) return;
    void app.startJob({
      framework: fw.id,
      task: "infer",
      name: `${fw.name} ${task.label}`,
      gpu,
      steps: d.steps,
      params: d.params,
      inputs,
    });
  };

  return (
    <>
      <section className="hero">
        <span className="eyebrow">Inference on Colab</span>
        <h1>
          Generate with <em>your voices</em>
        </h1>
        <p>Run a trained voice (or zero-shot cloning) on a Colab GPU and get the audio back here.</p>
      </section>
      <ConnectBanner />
      <section className="card">
        <div className="section">
          <FrameworkGrid
            frameworks={app.frameworks}
            selected={fw.id}
            caption={(f) => {
              const t = f.tasks.find((x) => x.id === "infer");
              return { cat: t?.label ?? "", text: t?.description ?? "" };
            }}
            onSelect={(id) => set({ framework: id, voice: "", uploads: {}, params: {}, steps: null })}
          />
        </div>
        <div className="grid2">
          <div>
            {task.inputs.map((inp) => (
              <div className="section" key={inp.key}>
                {inp.kind === "voice" ? (
                  <>
                    <label className="field">
                      <span className="lbl">
                        {inp.label} {!inp.required && <span className="tag">optional</span>}
                      </span>
                      <select aria-label={inp.label} value={voice} onChange={(e) => set({ voice: e.target.value })}>
                        <option value="">{inp.required ? "Select a trained voice…" : "None (zero-shot)"}</option>
                        {voices.map((v) => (
                          <option key={v.id} value={v.id}>
                            {displayName(v)} · {fmtAgo(v.finishedAt)}
                          </option>
                        ))}
                      </select>
                      <small>{inp.help}</small>
                    </label>
                    {voicesError ? (
                      <div className="alert bad" role="alert">
                        Could not load your voices: {voicesError}
                      </div>
                    ) : (
                      voices.length === 0 &&
                      inp.required &&
                      !d.uploads[inp.key] && (
                        <div className="alert info">
                          No trained {fw.name} voices yet. <a href="#/clone">Train one</a> or use a
                          model file below.
                        </div>
                      )
                    )}
                    <details className="adv" open={!!d.uploads[inp.key]}>
                      <summary>Use a model file instead</summary>
                      <FilePicker
                        kind="voice"
                        label="Choose a model .zip"
                        sub="VoiceStudio model archive"
                        value={d.uploads[inp.key] ?? null}
                        onChange={(f) => set({ uploads: withUpload(d.uploads, inp.key, f) })}
                      />
                    </details>
                  </>
                ) : (
                  <>
                    <div className="step-head" style={{ marginBottom: 8 }}>
                      <div>
                        <h3>
                          {inp.label} {!inp.required && <span className="tag">optional</span>}
                        </h3>
                      </div>
                    </div>
                    <FilePicker
                      kind="audio"
                      label={`Choose ${inp.label.toLowerCase()}`}
                      sub={inp.help}
                      value={d.uploads[inp.key] ?? null}
                      onChange={(f) => set({ uploads: withUpload(d.uploads, inp.key, f) })}
                    />
                  </>
                )}
              </div>
            ))}
            <div className="section">
              <div className="step-head" style={{ marginBottom: 8 }}>
                <div>
                  <h3>Steps</h3>
                </div>
              </div>
              <StepsPicker task={task} chosen={d.steps} onChange={(steps) => set({ steps })} />
            </div>
          </div>
          <div>
            {textParam && (
              <div className="section">
                <div className="step-head" style={{ marginBottom: 8 }}>
                  <div>
                    <h3 id="mode-label">Mode</h3>
                    <p>
                      {batchMode
                        ? "Each line becomes its own audio file. Lines run one after another."
                        : "One text, one audio file."}
                    </p>
                  </div>
                </div>
                <div className="seg" role="group" aria-labelledby="mode-label">
                  {(["single", "batch"] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      className={d.mode === m ? "on" : ""}
                      aria-pressed={d.mode === m}
                      onClick={() => set({ mode: m })}
                    >
                      {m === "single" ? "Single" : "Batch"}
                    </button>
                  ))}
                </div>
                {batchMode && (
                  <label className="field" style={{ marginTop: 12 }}>
                    <span className="lbl">
                      Lines to speak
                      <span className="tag" aria-live="polite">
                        {lines.length} {lines.length === 1 ? "file" : "files"}
                      </span>
                    </span>
                    <textarea
                      className="batch-text"
                      value={d.batchText}
                      placeholder={"Welcome to the show.\nToday we talk about voices.\nThanks for listening!"}
                      onChange={(e) => set({ batchText: e.target.value })}
                      aria-describedby="batch-help"
                    />
                    <small id="batch-help">
                      One line per audio file, blank lines are ignored, up to {MAX_BATCH_LINES} lines.
                      Every line runs on its own Colab VM, which is released when the line is done.
                    </small>
                  </label>
                )}
              </div>
            )}
            <div className="section">
              <div className="step-head" style={{ marginBottom: 8 }}>
                <div>
                  <h3>Settings</h3>
                  <p>
                    {task.eta}
                    {batchMode && lines.length > 1 ? ` per line` : ""}
                  </p>
                </div>
              </div>
              <ParamsBlock task={shownTask} values={d.params} onChange={(params) => set({ params })} />
            </div>
            <div className="section">
              <div className="step-head" style={{ marginBottom: 8 }}>
                <div>
                  <h3>Colab GPU</h3>
                </div>
              </div>
              <GpuPicker gpus={app.gpus} selected={gpu} recommended={task.recommendedGpu} onChange={(g) => set({ gpu: g })} />
            </div>
            <button className="btn dark big" id="start" type="button" onClick={start}>
              <span className="spark" aria-hidden="true">
                ✦
              </span>{" "}
              {batchMode
                ? `Queue ${lines.length} ${lines.length === 1 ? "line" : "lines"} on Colab`
                : `${task.label} on Colab`}
            </button>
          </div>
        </div>
      </section>
      {batches.length > 0 && (
        <section aria-labelledby="batches-head">
          <div className="list-head">
            <h2 id="batches-head">
              Batches <span className="tag">{batches.length}</span>
            </h2>
            <a className="btn sm" href="#/jobs">
              Open job queue
            </a>
          </div>
          {batches.slice(0, RECENT_BATCHES).map((b) => (
            <BatchList key={b.id} batch={b} />
          ))}
        </section>
      )}
    </>
  );
}

function withUpload(
  uploads: Record<string, PickedFile>,
  key: string,
  file: PickedFile | null,
): Record<string, PickedFile> {
  const next = { ...uploads };
  if (file) next[key] = file;
  else delete next[key];
  return next;
}
