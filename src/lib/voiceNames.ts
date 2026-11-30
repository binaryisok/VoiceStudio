import { useCallback, useSyncExternalStore } from "react";

// Display names for library voices. The shell has no rename command, so a
// rename is kept on this computer (localStorage) and shown everywhere the UI
// lists a voice. The job on disk keeps its original name.

const KEY = "voicestudio.voiceNames";
export const MAX_VOICE_NAME = 80;

type Names = Record<string, string>;

const listeners = new Set<() => void>();
let cache: Names | null = null;

function read(): Names {
  if (cache) return cache;
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(KEY) ?? "{}");
    cache = {};
    if (parsed && typeof parsed === "object") {
      for (const [id, name] of Object.entries(parsed)) {
        if (typeof name === "string" && name.trim()) cache[id] = name;
      }
    }
  } catch {
    cache = {};
  }
  return cache;
}

function write(next: Names): void {
  cache = next;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    /* storage full or disabled: the rename lasts for this session only */
  }
  listeners.forEach((l) => l());
}

/** Normalise user input: trimmed, single-line, at most MAX_VOICE_NAME characters. */
export function cleanVoiceName(name: string): string {
  return name.replace(/\s+/g, " ").trim().slice(0, MAX_VOICE_NAME);
}

/** Set a display name. An empty name, or the original job name, removes the override. */
export function renameVoice(id: string, name: string, original?: string): void {
  const clean = cleanVoiceName(name);
  const next = { ...read() };
  if (!clean || clean === original) delete next[id];
  else next[id] = clean;
  write(next);
}

/** Drop the override of a deleted voice. */
export function forgetVoice(id: string): void {
  if (!(id in read())) return;
  const next = { ...read() };
  delete next[id];
  write(next);
}

/** For tests. */
export function resetVoiceNames(): void {
  cache = null;
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
  listeners.forEach((l) => l());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Returns a function that gives the display name of a voice job. */
export function useVoiceName(): (voice: { id: string; name: string }) => string {
  const names = useSyncExternalStore(subscribe, read, read);
  return useCallback((voice) => names[voice.id] ?? voice.name, [names]);
}
