import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { resetFakeEngine } from "../dev/fake-engine";
import { api } from "../lib/api";
import { clearDrafts } from "../lib/draft";
import { EngineError } from "../lib/ipc";
import { resetVoiceNames } from "../lib/voiceNames";
import { seedJob, stubMedia } from "./helpers";

beforeEach(async () => {
  clearDrafts();
  resetVoiceNames();
  resetFakeEngine({ connected: true });
  stubMedia();
  await seedJob({ framework: "f5_tts", task: "train", name: "Alice Narrator" });
  await seedJob({ framework: "rvc", task: "train", name: "Bob Singer" });
  window.location.hash = "#/library";
});
afterEach(() => vi.restoreAllMocks());

const row = (name: string) => screen.getByRole("article", { name });

describe("voice library", () => {
  it("lists voices with search and a framework filter", async () => {
    render(<App />);
    expect(await screen.findByText("2 trained")).toBeInTheDocument();
    expect(row("Alice Narrator")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("searchbox", { name: "Search voices" }), { target: { value: "bob" } });
    expect(screen.queryByRole("article", { name: "Alice Narrator" })).not.toBeInTheDocument();
    expect(row("Bob Singer")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "nobody" } });
    expect(screen.getByText("No matching voices")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));

    const filter = screen.getByRole("group", { name: "Filter by framework" });
    fireEvent.click(within(filter).getByRole("button", { name: "RVC" }));
    expect(within(filter).getByRole("button", { name: "RVC" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByRole("article", { name: "Alice Narrator" })).not.toBeInTheDocument();
    expect(row("Bob Singer")).toBeInTheDocument();
  });

  it("plays and pauses the sample", async () => {
    render(<App />);
    await screen.findByText("2 trained");
    const play = within(row("Alice Narrator")).getByRole("button", { name: "Play Alice Narrator sample" });
    expect(play).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(play);
    await waitFor(() => expect(play).toHaveAttribute("aria-pressed", "true"));
    expect(play).toHaveAccessibleName("Pause Alice Narrator sample");
    fireEvent.click(play);
    await waitFor(() => expect(play).toHaveAttribute("aria-pressed", "false"));
  });

  it("shows a sample that fails to load and lets the user retry", async () => {
    const bytes = vi.spyOn(api, "artifactBytes").mockRejectedValueOnce(new EngineError("not_found", "File missing."));
    render(<App />);
    await screen.findByText("2 trained");
    fireEvent.click(within(row("Alice Narrator")).getByRole("button", { name: /Play Alice/ }));
    const failed = await screen.findByRole("button", { name: /Could not load Alice Narrator sample: File missing/ });
    fireEvent.click(failed);
    await waitFor(() => expect(bytes).toHaveBeenCalledTimes(2));
    expect(await screen.findByRole("button", { name: /Pause Alice/ })).toBeInTheDocument();
  });

  it("renames a voice; Escape discards and the new name is used on Generate", async () => {
    render(<App />);
    await screen.findByText("2 trained");
    fireEvent.click(screen.getByRole("button", { name: "Rename Alice Narrator" }));
    const input = screen.getByRole("textbox", { name: "Voice name" });
    expect(input).toHaveFocus();
    fireEvent.change(input, { target: { value: "Ignored" } });
    fireEvent.keyDown(input, { key: "Escape" });
    expect(row("Alice Narrator")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Rename Alice Narrator" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Voice name" }), { target: { value: "  Audiobook   Alice " } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(row("Audiobook Alice")).toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem("voicestudio.voiceNames")!)).toEqual({ job1: "Audiobook Alice" });

    window.location.hash = "#/generate";
    expect(await screen.findByRole("option", { name: /Audiobook Alice/ })).toBeInTheDocument();
  });

  it("deletes a voice after confirmation", async () => {
    render(<App />);
    await screen.findByText("2 trained");
    const remove = screen.getByRole("button", { name: "Delete Bob Singer" });

    remove.focus();
    fireEvent.click(remove);
    let dialog = screen.getByRole("alertdialog", { name: "Delete “Bob Singer”?" });
    expect(within(dialog).getByRole("button", { name: "Cancel" })).toHaveFocus();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(remove).toHaveFocus();

    fireEvent.click(remove);
    dialog = screen.getByRole("alertdialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete voice" }));
    await waitFor(() => expect(screen.queryByRole("article", { name: "Bob Singer" })).not.toBeInTheDocument());
    expect(screen.getByText("1 trained")).toBeInTheDocument();
    expect(screen.getByText("Deleted Bob Singer")).toBeInTheDocument();
    expect(await api.jobs()).toHaveLength(1);
  });

  it("shows an error state with retry", async () => {
    const voices = vi.spyOn(api, "voices").mockRejectedValueOnce(new EngineError("internal", "Disk unavailable."));
    render(<App />);
    expect(await screen.findByText("Could not load your voices")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Disk unavailable.");
    voices.mockRestore();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("2 trained")).toBeInTheDocument();
  });

  it("shows the empty state", async () => {
    resetFakeEngine({ connected: true });
    render(<App />);
    expect(await screen.findByText("No voices yet")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Start cloning" })).toHaveAttribute("href", "#/clone");
  });
});
