// Shapes of the IPC payloads. They mirror the serde output of the Rust
// crates (camelCase) and are the only contract between UI and shell.

export type ParamType = "int" | "float" | "bool" | "select" | "text" | "textarea";

export interface Param {
  key: string;
  label: string;
  type: ParamType;
  default: unknown;
  help: string;
  min: number | null;
  max: number | null;
  step: number | null;
  options: string[] | null;
  advanced: boolean;
}

export interface Step {
  id: string;
  label: string;
  description: string;
  optional: boolean;
  default: boolean;
}

export interface TaskInput {
  key: string;
  label: string;
  kind: "audio" | "voice";
  required: boolean;
  help: string;
}

export interface Task {
  id: string;
  label: string;
  description: string;
  steps: Step[];
  params: Param[];
  inputs: TaskInput[];
  recommendedGpu: string;
  eta: string;
}

export interface Framework {
  id: string;
  name: string;
  category: string;
  description: string;
  homepage: string;
  tasks: Task[];
}

export interface FrameworksView {
  frameworks: Framework[];
  gpus: string[];
}

export type JobState =
  | "queued"
  | "provisioning"
  | "uploading"
  | "running"
  | "downloading"
  | "stopping"
  | "completed"
  | "failed"
  | "cancelled";

export type StepStatus = "pending" | "running" | "done" | "failed" | "skipped";

export interface StepState {
  id: string;
  label: string;
  status: StepStatus;
  progress: number;
  seconds: number | null;
}

export interface Artifact {
  name: string;
  kind: string;
  remote: string;
  size: number;
  primary: boolean;
  path: string | null;
  downloaded: boolean;
}

/** Post-training scores from the optional "quality_report" step. */
export interface QualityReport {
  speakerSimilarity: number | null;
  errorRate: number | null;
  errorUnit: "word" | "character" | null;
  referenceText: string | null;
  transcript: string | null;
  speakerModel: string | null;
  asrModel: string | null;
  referenceClips: number;
  errors: string[];
}

export interface Job {
  id: string;
  name: string;
  framework: string;
  task: string;
  gpu: string;
  highMem: boolean;
  keepSession: boolean;
  params: Record<string, unknown>;
  inputs: Record<string, string | null>;
  steps: StepState[];
  state: JobState;
  phase: string;
  error: string | null;
  session: string | null;
  colabUrl: string | null;
  gpuInfo: { name?: string; vram_gb?: number } | null;
  artifacts: Artifact[];
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
  logLines: number;
  voiceSlug: string;
  progress: number;
  quality?: QualityReport | null;
}

export interface LogChunk {
  next: number;
  lines: string[];
}

export interface GoogleUser {
  sub: string;
  email: string;
  name: string | null;
  picture: string | null;
}

export interface ConnectionStatus {
  connected: boolean;
  reason: string | null;
  email: string | null;
  user: GoogleUser | null;
  warning: string | null;
  storage: string;
  customClient: boolean;
}

export interface Quota {
  paidComputeUnits: number;
  consumptionRateHourly: number;
  minutesRemaining: number | null;
  statusText: string;
  tooltip: string;
  errors: string[];
}

export interface Settings {
  keepAlive: boolean;
  keepAliveIntervalSeconds: number;
  keepVm: boolean;
  defaultGpu: string;
  highMem: boolean;
}

export type SettingsPatch = Partial<Settings>;

export interface AppInfo {
  version: string;
  os: string;
  arch: string;
  dataDir: string;
}

export interface PickedFile {
  id: string;
  name: string;
  size: number;
}

export interface InputRef {
  uploadId?: string;
  voiceId?: string;
}

export interface JobRequest {
  framework: string;
  task: string;
  name?: string;
  gpu: string;
  highMem?: boolean;
  keepSession?: boolean;
  steps?: string[] | null;
  params: Record<string, unknown>;
  inputs: Record<string, InputRef>;
}

export const LIVE_STATES: JobState[] = [
  "queued",
  "provisioning",
  "uploading",
  "running",
  "downloading",
  "stopping",
];
export const isLive = (job: Job): boolean => LIVE_STATES.includes(job.state);
