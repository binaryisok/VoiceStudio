import { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";

export interface ArtifactAudio {
  url: string | null;
  error: string | null;
}

/** Loads a downloaded artifact through IPC and plays it from a blob URL. */
export function useArtifactAudio(
  jobId: string,
  name: string,
  enabled = true,
  /** Bump to load again after an error. */
  attempt = 0,
): ArtifactAudio {
  const [state, setState] = useState<ArtifactAudio>({ url: null, error: null });
  useEffect(() => {
    if (!enabled) return;
    let revoked = false;
    let made: string | null = null;
    setState({ url: null, error: null });
    api
      .artifactBytes(jobId, name)
      .then((bytes) => {
        if (revoked) return;
        made = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
        setState({ url: made, error: null });
      })
      .catch((e: unknown) => {
        if (!revoked) setState({ url: null, error: e instanceof Error ? e.message : String(e) });
      });
    return () => {
      revoked = true;
      if (made) URL.revokeObjectURL(made);
    };
  }, [jobId, name, enabled, attempt]);
  return state;
}

/** The blob URL of an artifact, or null while loading or on failure. */
export function useArtifactUrl(jobId: string, name: string, enabled = true): string | null {
  return useArtifactAudio(jobId, name, enabled).url;
}

export function AudioArtifact({ jobId, name, label }: { jobId: string; name: string; label?: string }) {
  const { url, error } = useArtifactAudio(jobId, name);
  if (error)
    return (
      <div className="mono note bad" role="alert">
        Could not load {name}: {error}
      </div>
    );
  if (!url)
    return (
      <div className="mono note" role="status">
        Loading audio…
      </div>
    );
  return <audio controls style={{ width: "100%", marginTop: 8 }} src={url} aria-label={label ?? name} />;
}

/** The round play/pause button of a library or batch row. */
export function SamplePlayer({
  jobId,
  name,
  label = "sample",
}: {
  jobId: string | null;
  name: string | null;
  /** What is being played, for the accessible name ("Play <label>"). */
  label?: string;
}) {
  const audio = useRef<HTMLAudioElement>(null);
  const [wanted, setWanted] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const { url, error } = useArtifactAudio(
    jobId ?? "",
    name ?? "",
    wanted && !!jobId && !!name,
    attempt,
  );
  useEffect(() => {
    if (wanted && url) audio.current?.play()?.catch(() => setPlaying(false));
  }, [wanted, url]);

  const available = !!jobId && !!name;
  const loading = wanted && !url && !error;
  const title = !available
    ? "No sample rendered"
    : error
      ? `Could not load ${label}: ${error}`
      : `${playing ? "Pause" : "Play"} ${label}`;
  return (
    <>
      <button
        className={`play${playing ? " on" : ""}${error ? " err" : ""}`}
        type="button"
        disabled={!available}
        title={title}
        aria-label={title}
        aria-pressed={available ? playing : undefined}
        aria-busy={loading || undefined}
        onClick={() => {
          if (!wanted) return setWanted(true);
          if (error) return setAttempt((n) => n + 1);
          const el = audio.current;
          if (!el) return;
          if (el.paused) el.play()?.catch(() => setPlaying(false));
          else el.pause();
        }}
      >
        <svg viewBox="0 0 24 24" aria-hidden="true">
          {playing ? <path d="M7 5h4v14H7zM13 5h4v14h-4z" /> : <path d="M8 5v14l11-7z" />}
        </svg>
      </button>
      {url && (
        <audio
          ref={audio}
          className="hidden"
          src={url}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => setPlaying(false)}
        />
      )}
    </>
  );
}
