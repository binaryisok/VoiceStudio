import { vi } from "vitest";
import { fakeInvoke } from "../dev/fake-engine";
import type { Job, JobRequest } from "../types";

/** Create a job in the fake engine and, unless `live`, run it to completion. */
export async function seedJob(
  request: Partial<JobRequest> & Pick<JobRequest, "framework" | "task">,
  live = false,
): Promise<Job> {
  await fakeInvoke("auth_connect");
  let job = (await fakeInvoke("job_create", {
    request: { gpu: "T4", params: {}, inputs: {}, ...request },
  })) as Job;
  if (live) return job;
  for (let i = 0; i < 10 && job.state !== "completed"; i++) {
    job = (await fakeInvoke("job_get", { id: job.id })) as Job;
  }
  return job;
}

/** jsdom has no media playback or blob URLs; give the audio element just enough. */
export function stubMedia(): void {
  let n = 0;
  Object.defineProperty(URL, "createObjectURL", {
    configurable: true,
    value: vi.fn(() => `blob:test/${++n}`),
  });
  Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
  const paused = new WeakMap<HTMLMediaElement, boolean>();
  Object.defineProperty(HTMLMediaElement.prototype, "paused", {
    configurable: true,
    get(this: HTMLMediaElement) {
      return paused.get(this) ?? true;
    },
  });
  Object.defineProperty(HTMLMediaElement.prototype, "play", {
    configurable: true,
    value(this: HTMLMediaElement) {
      paused.set(this, false);
      this.dispatchEvent(new Event("play"));
      return Promise.resolve();
    },
  });
  Object.defineProperty(HTMLMediaElement.prototype, "pause", {
    configurable: true,
    value(this: HTMLMediaElement) {
      paused.set(this, true);
      this.dispatchEvent(new Event("pause"));
    },
  });
}
