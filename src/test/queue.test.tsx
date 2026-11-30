import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import App from "../App";
import { fakeInvoke, resetFakeEngine } from "../dev/fake-engine";
import { api } from "../lib/api";
import { configureBatch, resetBatches } from "../lib/batch";
import { clearDrafts } from "../lib/draft";
import { resetVoiceNames } from "../lib/voiceNames";
import type { Job } from "../types";
import { seedJob, stubMedia } from "./helpers";

beforeEach(() => {
  clearDrafts();
  resetVoiceNames();
  resetBatches();
  resetFakeEngine({ connected: true });
  stubMedia();
});

describe("job queue", () => {
  it("separates active jobs from history, filters and cancels", async () => {
    await seedJob({ framework: "f5_tts", task: "train", name: "Finished voice" });
    await seedJob({ framework: "rvc", task: "train", name: "Running voice" }, true);
    window.location.hash = "#/jobs";
    render(<App />);

    const active = await screen.findByRole("region", { name: /Active/ });
    expect(within(active).getByRole("article", { name: "Running voice, queued" })).toBeInTheDocument();
    const history = screen.getByRole("region", { name: /History/ });
    expect(within(history).getByRole("article", { name: "Finished voice, completed" })).toBeInTheDocument();
    expect(within(active).getByRole("progressbar", { name: "Running voice progress" })).toHaveAttribute(
      "aria-valuenow",
      "0",
    );
    expect(screen.getByText("1 job running")).toBeInTheDocument();

    const filters = screen.getByRole("group", { name: "Filter jobs" });
    fireEvent.click(within(filters).getByRole("button", { name: /Failed/ }));
    expect(screen.getByText("No failed jobs")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Show all jobs" }));

    fireEvent.click(screen.getByRole("button", { name: "Cancel Running voice" }));
    const dialog = screen.getByRole("alertdialog", { name: "Cancel “Running voice”?" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel job" }));
    await waitFor(() => expect(screen.queryByRole("region", { name: /Active/ })).not.toBeInTheDocument());
    expect(screen.getByRole("article", { name: "Running voice, cancelled" })).toBeInTheDocument();
  });

  it("shows an empty queue with next steps", async () => {
    window.location.hash = "#/jobs";
    render(<App />);
    expect(await screen.findByText("No jobs yet")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Train a voice" })).toHaveAttribute("href", "#/clone");
    expect(screen.getByRole("link", { name: "Generate speech" })).toHaveAttribute("href", "#/generate");
  });

  it("marks the current page in the navigation", async () => {
    window.location.hash = "#/jobs";
    render(<App />);
    await screen.findByText("No jobs yet");
    expect(screen.getByRole("link", { name: /^Jobs/ })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("link", { name: /^Generate$/ })).not.toHaveAttribute("aria-current");
  });
});

/** hashchange fires asynchronously; wait until the queue page is on screen. */
async function openJobs() {
  await act(async () => {
    window.location.hash = "#/jobs";
  });
  await screen.findByRole("group", { name: "Filter jobs" });
}

describe("batch generation", () => {
  it("turns many lines into many audio files with a progress list", async () => {
    configureBatch({ pollMs: 5 });
    await seedJob({ framework: "f5_tts", task: "train", name: "Narrator" });
    window.location.hash = "#/generate?voice=job1";
    render(<App />);
    await screen.findByRole("option", { name: /Narrator/ });

    fireEvent.click(screen.getByRole("button", { name: "Batch" }));
    expect(screen.getByRole("button", { name: "Batch" })).toHaveAttribute("aria-pressed", "true");
    // The single text field is replaced by the batch box.
    expect(screen.queryByRole("textbox", { name: "Text" })).not.toBeInTheDocument();
    const box = screen.getByRole("textbox", { name: /Lines to speak/ });
    fireEvent.change(box, { target: { value: "First line.\n\n  Second line.  \nThird line." } });
    expect(screen.getByText("3 files")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Queue 3 lines on Colab" }));
    const batch = await screen.findByRole("region", { name: /Narrator batch/ });
    expect(within(batch).getAllByRole("listitem")).toHaveLength(3);
    await waitFor(() => expect(within(batch).getByText(/Finished · 3 of 3 generated/)).toBeInTheDocument(), {
      timeout: 5000,
    });

    const jobs = (await api.jobs()).filter((j) => j.task === "infer");
    expect(jobs.map((j) => [j.name, j.params.text]).reverse()).toEqual([
      ["Narrator batch 1/3", "First line."],
      ["Narrator batch 2/3", "Second line."],
      ["Narrator batch 3/3", "Third line."],
    ]);
    // Every finished line can be played, here and in the job queue.
    expect(within(batch).getByRole("button", { name: "Play line 3" })).toBeInTheDocument();
    await openJobs();
    const queue = await screen.findByRole("region", { name: /Narrator batch/ });
    fireEvent.click(within(queue).getByRole("button", { name: "Play line 1" }));
    expect(await within(queue).findByRole("button", { name: "Pause line 1" })).toBeInTheDocument();
  }, 20000);

  it("refuses an empty batch", async () => {
    window.location.hash = "#/generate";
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Batch" }));
    fireEvent.click(screen.getByRole("button", { name: "Queue 0 lines on Colab" }));
    expect(await screen.findByText("Add at least one line of text, one per audio file.")).toBeInTheDocument();
    expect(await fakeInvoke("jobs_list")).toEqual([]);
  });

  it("can be stopped from the job queue", async () => {
    configureBatch({ pollMs: 60_000 });
    await seedJob({ framework: "f5_tts", task: "train", name: "Narrator" });
    window.location.hash = "#/generate?voice=job1";
    render(<App />);
    await screen.findByRole("option", { name: /Narrator/ });
    fireEvent.click(screen.getByRole("button", { name: "Batch" }));
    fireEvent.change(screen.getByRole("textbox", { name: /Lines to speak/ }), { target: { value: "a\nb" } });
    fireEvent.click(screen.getByRole("button", { name: "Queue 2 lines on Colab" }));
    await openJobs();
    const batch = await screen.findByRole("region", { name: /Narrator batch/ });
    await within(batch).findByText(/queued/);
    fireEvent.click(within(batch).getByRole("button", { name: "Stop batch" }));
    expect(within(batch).getByText(/skipped/)).toBeInTheDocument();
    // Only the first line was ever submitted.
    const infer = ((await fakeInvoke("jobs_list")) as Job[]).filter((j) => j.task === "infer");
    expect(infer).toHaveLength(1);
  });
});
