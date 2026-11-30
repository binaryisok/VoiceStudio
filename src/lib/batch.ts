import { useSyncExternalStore } from "react";
import { isLive, type Job, type JobRequest, type JobState } from "../types";
import { api } from "./api";

// Batch generation: many lines of text, one Colab job per line. The queue
// lives outside React so it keeps running while the user moves between pages.
// Jobs run one after another: every job allocates its own Colab VM, so running
// them all at once would hold several GPUs and burn compute units in parallel.

export const MAX_BATCH_LINES = 200;

export type BatchItemState = "waiting" | "submitting" | JobState | "error" | "skipped";

export interface BatchItem {
  index: number;
  text: string;
  state: BatchItemState;
  jobId: string | null;
  progress: number;
  error: string | null;
  /** The downloaded audio of a finished line. */
  audio: string | null;
}

export interface Batch {
  id: string;
  name: string;
  createdAt: number;
  items: BatchItem[];
  running: boolean;
  cancelled: boolean;
}

export interface BatchDeps {
  createJob: (request: JobRequest) => Promise<Job>;
  getJob: (id: string) => Promise<Job>;
  cancelJob: (id: string) => Promise<Job>;
  pollMs: number;
}

const defaults: BatchDeps = {
  createJob: (r) => api.createJob(r),
  getJob: (id) => api.job(id),
  cancelJob: (id) => api.cancelJob(id),
  pollMs: 2000,
};
let deps: BatchDeps = defaults;

/** Swap the IPC calls or the poll interval (tests). */
export function configureBatch(patch: Partial<BatchDeps>): void {
  deps = { ...deps, ...patch };
}

let batches: Batch[] = [];
let seq = 0;
const listeners = new Set<() => void>();
const emit = () => listeners.forEach((l) => l());

const subscribe = (l: () => void) => {
  listeners.add(l);
  return () => listeners.delete(l);
};
const snapshot = () => batches;

/** All batches, newest first. */
export function useBatches(): Batch[] {
  return useSyncExternalStore(subscribe, snapshot, snapshot);
}

export function getBatches(): Batch[] {
  return batches;
}

/** Reset between tests. Running loops notice and stop. */
export function resetBatches(): void {
  batches = [];
  seq = 0;
  deps = defaults;
  emit();
}

/** Non-empty trimmed lines of a text box. */
export function splitLines(text: string): string[] {
  return text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
}

export const isItemDone = (s: BatchItemState): boolean =>
  s === "completed" || s === "failed" || s === "cancelled" || s === "error" || s === "skipped";

export function batchCounts(batch: Batch): { done: number; ok: number; failed: number; total: number } {
  let done = 0;
  let ok = 0;
  let failed = 0;
  for (const item of batch.items) {
    if (isItemDone(item.state)) done++;
    if (item.state === "completed") ok++;
    if (item.state === "failed" || item.state === "error") failed++;
  }
  return { done, ok, failed, total: batch.items.length };
}

/** Overall progress, 0..1: finished items plus the fraction of the running one. */
export function batchProgress(batch: Batch): number {
  if (!batch.items.length) return 1;
  const sum = batch.items.reduce((acc, i) => acc + (isItemDone(i.state) ? 1 : i.progress), 0);
  return sum / batch.items.length;
}

function update(id: string, change: (b: Batch) => Batch): void {
  let found = false;
  batches = batches.map((b) => {
    if (b.id !== id) return b;
    found = true;
    return change(b);
  });
  if (found) emit();
}

function patchItem(id: string, index: number, patch: Partial<BatchItem>): void {
  update(id, (b) => ({
    ...b,
    items: b.items.map((i) => (i.index === index ? { ...i, ...patch } : i)),
  }));
}

const find = (id: string) => batches.find((b) => b.id === id);
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export interface BatchRequest {
  /** Prefix of every job name; the line number is appended. */
  name: string;
  /** The request shared by every line. */
  request: JobRequest;
  /** The param that receives each line (the task's textarea). */
  textKey: string;
  lines: string[];
}

/** Queue a batch and start working through it. Returns the batch id. */
export function startBatch(req: BatchRequest): string {
  const lines = req.lines.slice(0, MAX_BATCH_LINES);
  if (!lines.length) throw new Error("Add at least one line of text.");
  const id = `batch${++seq}`;
  const batch: Batch = {
    id,
    name: req.name,
    createdAt: Date.now() / 1000,
    items: lines.map((text, index) => ({
      index,
      text,
      state: "waiting",
      jobId: null,
      progress: 0,
      error: null,
      audio: null,
    })),
    running: true,
    cancelled: false,
  };
  batches = [batch, ...batches];
  emit();
  void run(id, req);
  return id;
}

async function run(id: string, req: BatchRequest): Promise<void> {
  const total = req.lines.length;
  for (;;) {
    const batch = find(id);
    if (!batch || batch.cancelled) break;
    const item = batch.items.find((i) => i.state === "waiting");
    if (!item) break;
    patchItem(id, item.index, { state: "submitting" });
    let job: Job;
    try {
      job = await deps.createJob({
        ...req.request,
        // A kept VM per line would leave many GPUs running.
        keepSession: false,
        name: `${req.name} ${item.index + 1}/${total}`,
        params: { ...req.request.params, [req.textKey]: item.text },
      });
    } catch (e) {
      patchItem(id, item.index, { state: "error", error: message(e) });
      continue;
    }
    patchItem(id, item.index, { jobId: job.id, state: job.state, progress: job.progress });
    let cancelSent = false;
    while (isLive(job)) {
      await sleep(deps.pollMs);
      const current = find(id);
      if (!current) return;
      if (current.cancelled && !cancelSent) {
        cancelSent = true;
        try {
          job = await deps.cancelJob(job.id);
        } catch {
          /* the next poll reports the real state */
        }
      }
      try {
        job = await deps.getJob(job.id);
      } catch (e) {
        patchItem(id, item.index, { state: "error", error: message(e) });
        break;
      }
      patchItem(id, item.index, {
        state: job.state,
        progress: job.progress,
        error: job.state === "failed" ? job.error : null,
        audio: job.artifacts?.find((a) => a.kind === "audio" && a.downloaded)?.name ?? null,
      });
    }
  }
  update(id, (b) => ({
    ...b,
    running: false,
    items: b.items.map((i) => (i.state === "waiting" ? { ...i, state: "skipped" } : i)),
  }));
}

/** Stop a batch: waiting lines are skipped and the running job is cancelled. */
export function cancelBatch(id: string): void {
  update(id, (b) => ({
    ...b,
    cancelled: true,
    items: b.items.map((i) => (i.state === "waiting" ? { ...i, state: "skipped" } : i)),
  }));
}

/** Remove finished batches from the list. Their jobs stay in Jobs. */
export function clearFinishedBatches(): void {
  const next = batches.filter((b) => b.running);
  if (next.length !== batches.length) {
    batches = next;
    emit();
  }
}
