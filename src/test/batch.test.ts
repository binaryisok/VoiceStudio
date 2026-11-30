import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  batchCounts,
  batchProgress,
  cancelBatch,
  clearFinishedBatches,
  configureBatch,
  getBatches,
  MAX_BATCH_LINES,
  resetBatches,
  splitLines,
  startBatch,
  type BatchRequest,
} from "../lib/batch";
import type { Job, JobRequest, JobState } from "../types";

const job = (id: string, state: JobState, progress = 0): Job =>
  ({ id, name: id, state, progress, error: state === "failed" ? "GPU quota exceeded" : null }) as Job;

const request: BatchRequest = {
  name: "Narrator batch",
  textKey: "text",
  lines: ["one", "two", "three"],
  request: {
    framework: "f5_tts",
    task: "infer",
    gpu: "T4",
    keepSession: true,
    params: { speed: 1 },
    inputs: { voice: { voiceId: "v1" } },
  },
};

const until = async (check: () => boolean) => {
  await vi.waitFor(() => expect(check()).toBe(true), { timeout: 2000, interval: 5 });
};
const batch = () => getBatches()[0]!;

/** A fake shell where every job needs `ticks` polls to finish. */
function fakeShell(ticks = 2, outcome: (n: number) => JobState = () => "completed") {
  const created: JobRequest[] = [];
  const polls = new Map<string, number>();
  const live = new Set<string>();
  const deps = {
    createJob: vi.fn(async (r: JobRequest) => {
      created.push(r);
      const id = `j${created.length}`;
      live.add(id);
      expect([...live]).toHaveLength(1); // never more than one Colab VM at a time
      return job(id, "queued");
    }),
    getJob: vi.fn(async (id: string) => {
      const n = (polls.get(id) ?? 0) + 1;
      polls.set(id, n);
      if (n < ticks) return job(id, "running", n / ticks);
      live.delete(id);
      return job(id, outcome(Number(id.slice(1))));
    }),
    cancelJob: vi.fn(async (id: string) => {
      polls.set(id, ticks);
      return job(id, "stopping");
    }),
    pollMs: 1,
  };
  configureBatch(deps);
  return { deps, created };
}

beforeEach(() => resetBatches());

describe("splitLines", () => {
  it("keeps non-empty trimmed lines", () => {
    expect(splitLines("  a \r\n\n b\n   \nc")).toEqual(["a", "b", "c"]);
    expect(splitLines("")).toEqual([]);
  });
});

describe("batch queue", () => {
  it("runs one job per line, one after another", async () => {
    const { created } = fakeShell();
    startBatch(request);
    expect(batch().items.map((i) => i.state)).toContain("waiting");
    await until(() => !batch().running);

    expect(created.map((r) => r.params.text)).toEqual(["one", "two", "three"]);
    expect(created.map((r) => r.name)).toEqual([
      "Narrator batch 1/3",
      "Narrator batch 2/3",
      "Narrator batch 3/3",
    ]);
    // Shared params and inputs are kept; a kept VM per line is never requested.
    expect(created[0]).toMatchObject({ keepSession: false, params: { speed: 1 }, inputs: request.request.inputs });
    expect(batch().items.map((i) => i.state)).toEqual(["completed", "completed", "completed"]);
    expect(batch().items.map((i) => i.jobId)).toEqual(["j1", "j2", "j3"]);
    expect(batchCounts(batch())).toEqual({ done: 3, ok: 3, failed: 0, total: 3 });
    expect(batchProgress(batch())).toBe(1);
  });

  it("records failures and carries on", async () => {
    const { deps } = fakeShell(1, (n) => (n === 2 ? "failed" : "completed"));
    deps.createJob.mockRejectedValueOnce(new Error("Connect Google first."));
    startBatch(request);
    await until(() => !batch().running);
    const items = batch().items;
    expect(items[0]).toMatchObject({ state: "error", error: "Connect Google first.", jobId: null });
    expect(items[1]).toMatchObject({ state: "completed" });
    expect(items[2]).toMatchObject({ state: "failed", error: "GPU quota exceeded" });
    expect(batchCounts(batch())).toMatchObject({ ok: 1, failed: 2 });
  });

  it("stops: cancels the running job and skips the rest", async () => {
    const { deps } = fakeShell(1000);
    startBatch(request);
    await until(() => batch().items[0]!.state === "running");
    cancelBatch(batch().id);
    await until(() => !batch().running);
    expect(deps.cancelJob).toHaveBeenCalledTimes(1);
    expect(deps.cancelJob).toHaveBeenCalledWith("j1");
    expect(deps.createJob).toHaveBeenCalledTimes(1);
    expect(batch().items.slice(1).map((i) => i.state)).toEqual(["skipped", "skipped"]);
  });

  it("rejects empty batches and caps the line count", () => {
    fakeShell();
    expect(() => startBatch({ ...request, lines: [] })).toThrow(/at least one line/);
    startBatch({ ...request, lines: Array.from({ length: MAX_BATCH_LINES + 5 }, (_, i) => `l${i}`) });
    expect(batch().items).toHaveLength(MAX_BATCH_LINES);
    cancelBatch(batch().id);
  });

  it("clears finished batches only", async () => {
    const { deps } = fakeShell(1);
    startBatch({ ...request, lines: ["x"] });
    await until(() => !batch().running);
    deps.getJob.mockImplementation(async (id: string) => job(id, "running", 0.5));
    startBatch(request);
    const running = batch().id;
    clearFinishedBatches();
    expect(getBatches().map((b) => b.id)).toEqual([running]);
    cancelBatch(running);
  });
});
