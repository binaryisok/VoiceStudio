// In-memory stand-in for the Rust shell. Used by `npm run dev` in a browser
// and by the tests. It implements the same commands with the same shapes.
import type {
  ConnectionStatus,
  Framework,
  Job,
  JobRequest,
  Param,
  Settings,
  Step,
  Task,
} from "../types";

const step = (id: string, label: string, optional = false, def = true): Step => ({
  id,
  label,
  description: "",
  optional,
  default: def,
});
const param = (p: Partial<Param> & Pick<Param, "key" | "label" | "type" | "default">): Param => ({
  help: "",
  min: null,
  max: null,
  step: null,
  options: null,
  advanced: false,
  ...p,
});
const task = (t: Partial<Task> & Pick<Task, "id" | "label">): Task => ({
  description: "",
  steps: [],
  params: [],
  inputs: [],
  recommendedGpu: "T4",
  eta: "About 20 minutes",
  ...t,
});

export const FAKE_FRAMEWORKS: Framework[] = [
  {
    id: "f5_tts",
    name: "F5-TTS",
    category: "Zero-shot TTS",
    description: "Flow-matching text to speech that clones a voice from a short clip.",
    homepage: "https://github.com/SWivid/F5-TTS",
    tasks: [
      task({
        id: "train",
        label: "Train",
        description: "Fine-tune F5-TTS on your recordings.",
        steps: [
          step("isolate_vocals", "Isolate vocals", true, false),
          step("transcribe", "Transcribe"),
          step("train", "Fine-tune"),
          step("quality_report", "Quality report", true, false),
        ],
        params: [
          param({ key: "epochs", label: "Epochs", type: "int", default: 20, min: 1, max: 500 }),
          param({
            key: "precision",
            label: "Precision",
            type: "select",
            default: "bf16",
            options: ["bf16", "fp16"],
            advanced: true,
          }),
        ],
        inputs: [
          {
            key: "audio",
            label: "Training audio",
            kind: "audio",
            required: true,
            help: "10 to 60 minutes of one speaker.",
          },
        ],
        recommendedGpu: "A100",
      }),
      task({
        id: "infer",
        label: "Generate speech",
        description: "Speak text in a trained or reference voice.",
        steps: [step("synthesize", "Synthesize")],
        params: [
          param({ key: "text", label: "Text", type: "textarea", default: "Hello from VoiceStudio." }),
          param({ key: "speed", label: "Speed", type: "float", default: 1, min: 0.5, max: 2 }),
        ],
        inputs: [
          { key: "voice", label: "Voice", kind: "voice", required: false, help: "A trained voice." },
          {
            key: "reference",
            label: "Reference clip",
            kind: "audio",
            required: false,
            help: "A few seconds of the target voice.",
          },
        ],
      }),
    ],
  },
  {
    id: "rvc",
    name: "RVC",
    category: "Voice conversion",
    description: "Retrieval-based voice conversion.",
    homepage: "https://github.com/RVC-Project",
    tasks: [
      task({
        id: "train",
        label: "Train",
        steps: [step("preprocess", "Preprocess"), step("train", "Train")],
        inputs: [
          { key: "audio", label: "Training audio", kind: "audio", required: true, help: "Clean singing or speech." },
        ],
      }),
      task({
        id: "infer",
        label: "Convert voice",
        steps: [step("convert", "Convert")],
        inputs: [
          { key: "voice", label: "Voice", kind: "voice", required: true, help: "A trained RVC voice." },
          { key: "source", label: "Source audio", kind: "audio", required: true, help: "Audio to convert." },
        ],
      }),
    ],
  },
];

const GPUS = ["T4", "L4", "G4", "A100", "H100"];

interface FakeState {
  connected: boolean;
  settings: Settings;
  jobs: Job[];
  ticks: Map<string, number>;
  nextId: number;
  picked: Map<string, { name: string; size: number }>;
}

const fresh = (): FakeState => ({
  connected: false,
  settings: {
    keepAlive: true,
    keepAliveIntervalSeconds: 60,
    keepVm: false,
    defaultGpu: "T4",
    highMem: false,
  },
  jobs: [],
  ticks: new Map(),
  nextId: 1,
  picked: new Map(),
});
let state = fresh();

/** Reset between tests. */
export function resetFakeEngine(opts: { connected?: boolean } = {}): void {
  state = fresh();
  state.connected = opts.connected ?? false;
}

const status = (): ConnectionStatus => ({
  connected: state.connected,
  reason: state.connected ? null : "not_connected",
  email: state.connected ? "demo@example.com" : null,
  user: state.connected
    ? { sub: "1", email: "demo@example.com", name: "Demo User", picture: null }
    : null,
  warning: null,
  storage: "memory",
  customClient: false,
});

const now = () => Date.now() / 1000;

function makeJob(request: JobRequest): Job {
  const fw = FAKE_FRAMEWORKS.find((f) => f.id === request.framework);
  const t = fw?.tasks.find((x) => x.id === request.task);
  if (!fw || !t) throw { code: "invalid_input", message: "Unknown framework or task." };
  const id = `job${state.nextId++}`;
  const chosen = t.steps.filter((s) => !s.optional || request.steps?.includes(s.id));
  return {
    id,
    name: request.name || `${fw.name} ${t.label}`,
    framework: fw.id,
    task: t.id,
    gpu: request.gpu,
    highMem: !!request.highMem,
    keepSession: !!request.keepSession,
    params: request.params,
    inputs: {},
    steps: chosen.map((s) => ({
      id: s.id,
      label: s.label,
      status: "pending",
      progress: 0,
      seconds: null,
    })),
    state: "queued",
    phase: "Queued",
    error: null,
    session: null,
    colabUrl: null,
    gpuInfo: null,
    artifacts: [],
    createdAt: now(),
    startedAt: null,
    finishedAt: null,
    logLines: 0,
    voiceSlug: id,
    progress: 0,
  };
}

/** Each read of a live job moves it forward one tick. */
function advance(job: Job): void {
  if (["completed", "failed", "cancelled"].includes(job.state)) return;
  const tick = (state.ticks.get(job.id) ?? 0) + 1;
  state.ticks.set(job.id, tick);
  job.startedAt ??= now();
  job.state = "running";
  job.gpuInfo = { name: "Tesla T4", vram_gb: 15 };
  job.session = `vs-${job.id}`;
  const idx = Math.min(job.steps.length, tick) - 1;
  job.steps.forEach((s, i) => {
    s.status = i < idx ? "done" : i === idx ? "running" : "pending";
    s.progress = i === idx ? 0.5 : 0;
  });
  job.phase = job.steps[idx]?.label ?? "Starting";
  job.progress = Math.min(0.95, 0.05 + 0.9 * (tick / (job.steps.length + 1)));
  job.logLines = tick * 2;
  if (tick > job.steps.length) {
    job.steps.forEach((s) => {
      s.status = "done";
      s.progress = 1;
    });
    job.state = "completed";
    job.phase = "Done";
    job.progress = 1;
    job.finishedAt = now();
    if (job.steps.some((s) => s.id === "quality_report")) {
      job.quality = {
        speakerSimilarity: 0.82,
        errorRate: 0.06,
        errorUnit: "word",
        referenceText: "Hello! This is my cloned voice.",
        transcript: "Hello, this is my cloned voice.",
        speakerModel: "speechbrain/spkrec-ecapa-voxceleb",
        asrModel: "large-v3-turbo",
        referenceClips: 8,
        errors: [],
      };
    }
    job.artifacts =
      job.task === "train"
        ? [
            { name: "voice.zip", kind: "model", remote: "/content/voice.zip", size: 41_000_000, primary: true, path: "/fake/voice.zip", downloaded: true },
            { name: "sample.wav", kind: "audio", remote: "/content/sample.wav", size: 1000, primary: false, path: "/fake/sample.wav", downloaded: true },
          ]
        : [{ name: "output.wav", kind: "audio", remote: "/content/output.wav", size: 1000, primary: true, path: "/fake/output.wav", downloaded: true }];
  }
}

const find = (id: unknown): Job => {
  const job = state.jobs.find((j) => j.id === id);
  if (!job) throw { code: "not_found", message: "Job not found." };
  return job;
};

/** A silent mono 8 kHz WAV, enough for an <audio> element. */
function silentWav(): ArrayBuffer {
  const samples = 800;
  const buf = new ArrayBuffer(44 + samples * 2);
  const v = new DataView(buf);
  const tag = (o: number, s: string) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  tag(0, "RIFF");
  v.setUint32(4, 36 + samples * 2, true);
  tag(8, "WAVEfmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, 8000, true);
  v.setUint32(28, 16000, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  tag(36, "data");
  v.setUint32(40, samples * 2, true);
  return buf;
}

export async function fakeInvoke(
  command: string,
  args: Record<string, unknown> = {},
): Promise<unknown> {
  switch (command) {
    case "app_info":
      return { version: "0.1.0-dev", os: "browser", arch: "none", dataDir: "(in memory)" };
    case "frameworks_get":
      return { frameworks: FAKE_FRAMEWORKS, gpus: GPUS };
    case "auth_status":
      return status();
    case "auth_connect":
      state.connected = true;
      return status().user;
    case "auth_cancel":
      return null;
    case "auth_disconnect":
      state.connected = false;
      return null;
    case "account_get":
      return { user: status().user, colab: null, error: null };
    case "quota_get":
      return {
        paidComputeUnits: 42.5,
        consumptionRateHourly: 1.76,
        minutesRemaining: 1448,
        statusText: "1.76/hr",
        tooltip: "",
        errors: [],
      };
    case "settings_get":
      return state.settings;
    case "settings_update":
      state.settings = { ...state.settings, ...(args.patch as object) };
      return state.settings;
    case "jobs_list":
      return [...state.jobs].reverse();
    case "job_get": {
      const job = find(args.id);
      advance(job);
      return job;
    }
    case "job_logs": {
      const job = find(args.id);
      const since = Number(args.since ?? 0);
      const lines = Array.from({ length: Math.max(0, job.logLines - since) }, (_, i) =>
        i % 2 ? `step ${since + i}` : `[voicestudio] ${job.phase}`,
      );
      return { next: job.logLines, lines };
    }
    case "job_create": {
      if (!state.connected) throw { code: "not_connected", message: "Connect Google first." };
      const job = makeJob(args.request as JobRequest);
      state.jobs.push(job);
      return job;
    }
    case "job_cancel": {
      const job = find(args.id);
      job.state = "cancelled";
      job.phase = "Cancelled";
      return job;
    }
    case "job_delete":
      state.jobs = state.jobs.filter((j) => j.id !== args.id);
      return null;
    case "voices_list": {
      const fw = args.framework as string | null;
      return state.jobs.filter(
        (j) =>
          j.task === "train" &&
          j.state === "completed" &&
          (!fw || j.framework === fw),
      );
    }
    case "pick_file": {
      const id = `pick${state.picked.size + 1}`;
      const file = { name: args.kind === "voice" ? "voice.zip" : "recording.wav", size: 5_300_000 };
      state.picked.set(id, file);
      return { id, ...file };
    }
    case "artifact_export":
      return `/fake/exported/${String(args.name)}`;
    case "artifact_reveal":
    case "open_url":
      return null;
    case "artifact_bytes":
      return silentWav();
    default:
      throw { code: "internal", message: `Unknown command ${command}` };
  }
}
