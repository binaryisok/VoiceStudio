//! The job manager: validates a request, then drives a VM through provision,
//! upload, run, download and release, keeping every job on disk.
//!
//! Reliability rules:
//! - a VM that was (or may have been) allocated is released however the job
//!   ends: success, failure, cancellation, a crash of the job task, or the app
//!   closing (`shutdown`, then `recover` on the next launch);
//! - transient download and release failures are retried with backoff;
//! - a trained model is never thrown away: when it cannot be downloaded, the
//!   VM is kept and `retry_downloads` fetches it later;
//! - at most `JobOptions::max_concurrent` jobs hold a VM at once.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{json, Map, Value};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};
use tokio::task::{JoinError, JoinHandle};
use vs_engine::{Error, Result};

use crate::frameworks::{self, InputKind, GPU_CHOICES};
use crate::job::{
    marker_payload, parse_marker, Artifact, Job, JobState, Marker, StepState, StepStatus,
};
use crate::names::{safe_filename, slugify};
use crate::runner::{LineSink, Runner};

/// Log lines kept in memory per job (the full log stays in `log.txt`).
pub const MAX_MEMORY_LOG: usize = 5000;

/// File types accepted for audio inputs.
pub const AUDIO_EXTENSIONS: &[&str] = &[
    "wav", "mp3", "m4a", "flac", "ogg", "aac", "opus", "wma", "aiff", "aif", "webm", "mp4", "mkv",
];

/// Where one input of a job comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputSource {
    /// A local file the user chose.
    File(PathBuf),
    /// A trained voice (a finished training job) from the library.
    Voice(String),
}

#[derive(Clone, Debug)]
pub struct CreateJob {
    pub framework: String,
    pub task: String,
    pub name: String,
    pub gpu: String,
    pub high_mem: bool,
    pub keep_session: bool,
    /// `None` runs the default steps.
    pub steps: Option<Vec<String>>,
    pub params: Map<String, Value>,
    pub inputs: BTreeMap<String, InputSource>,
}

/// What the shell forwards to the UI.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum JobEvent {
    Updated { job: Box<Job> },
    Log { job_id: String, index: usize, line: String },
    Deleted { job_id: String },
}

pub type EventSink = Arc<dyn Fn(JobEvent) + Send + Sync>;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LogChunk {
    /// Pass this back as `since` to get only newer lines.
    pub next: usize,
    pub lines: Vec<String>,
}

/// Limits and retry policy of the job runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobOptions {
    /// Jobs that hold or request a Colab VM at the same time. Later jobs wait
    /// in the queue (Colab caps the VMs an account may hold).
    pub max_concurrent: usize,
    /// Tries per artifact download before giving up.
    pub download_attempts: u32,
    /// Tries to release a VM before reporting it as still allocated.
    pub release_attempts: u32,
    /// Wait before the first retry, doubled after each failure.
    pub retry_delay: Duration,
    /// Longest wait between two tries.
    pub max_retry_delay: Duration,
}

impl Default for JobOptions {
    fn default() -> Self {
        Self {
            max_concurrent: 2,
            download_attempts: 5,
            release_attempts: 4,
            retry_delay: Duration::from_secs(2),
            max_retry_delay: Duration::from_secs(60),
        }
    }
}

impl JobOptions {
    /// The wait after failed try number `attempt` (1-based).
    pub fn backoff(&self, attempt: u32) -> Duration {
        let factor = 1u32.checked_shl(attempt.saturating_sub(1)).unwrap_or(u32::MAX);
        self.retry_delay.saturating_mul(factor).min(self.max_retry_delay)
    }
}

#[derive(Default)]
struct State {
    jobs: BTreeMap<String, Job>,
    logs: HashMap<String, VecDeque<String>>,
    cancels: HashMap<String, Arc<Notify>>,
    /// The task driving each job that is still in progress.
    tasks: HashMap<String, JoinHandle<()>>,
    /// Jobs found unfinished at load, with the state they were in.
    interrupted: Vec<(String, JobState)>,
}

struct Inner {
    root: PathBuf,
    runner: Arc<dyn Runner>,
    events: EventSink,
    options: JobOptions,
    slots: Arc<Semaphore>,
    /// Set by `shutdown`: no new jobs, cancelled jobs say why.
    closing: AtomicBool,
    state: Mutex<State>,
}

/// What a job task does once it holds a VM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Upload, run the script, download.
    Full,
    /// Only fetch the artifacts not downloaded yet (from a kept VM).
    Downloads,
}

/// Why a job stopped, and whether its VM must outlive it.
struct Failure {
    error: Error,
    /// The VM still holds a file that could not be downloaded.
    keep_vm: bool,
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self { error, keep_vm: false }
    }
}

impl From<std::io::Error> for Failure {
    fn from(error: std::io::Error) -> Self {
        Error::from(error).into()
    }
}

#[derive(Clone)]
pub struct JobManager {
    inner: Arc<Inner>,
}

impl JobManager {
    /// Open the jobs folder `root`, loading earlier jobs. A job that was still
    /// running when the app closed is marked failed: its VM may still be up.
    pub fn new(root: PathBuf, runner: Arc<dyn Runner>, events: EventSink) -> Result<Self> {
        Self::with_options(root, runner, events, JobOptions::default())
    }

    /// `new` with explicit limits and retry policy.
    pub fn with_options(
        root: PathBuf,
        runner: Arc<dyn Runner>,
        events: EventSink,
        options: JobOptions,
    ) -> Result<Self> {
        std::fs::create_dir_all(&root)?;
        let slots = Arc::new(Semaphore::new(options.max_concurrent.max(1)));
        let inner = Arc::new(Inner {
            root,
            runner,
            events,
            options,
            slots,
            closing: AtomicBool::new(false),
            state: Mutex::new(State::default()),
        });
        inner.load();
        Ok(Self { inner })
    }

    pub fn options(&self) -> &JobOptions {
        &self.inner.options
    }

    pub fn list(&self) -> Vec<Job> {
        let mut jobs: Vec<Job> = self.inner.state().jobs.values().cloned().collect();
        jobs.sort_by(|a, b| b.created_at.total_cmp(&a.created_at));
        jobs
    }

    pub fn get(&self, id: &str) -> Result<Job> {
        self.inner.snapshot(id).ok_or_else(|| Error::not_found("Job not found."))
    }

    pub fn logs(&self, id: &str, since: usize) -> Result<LogChunk> {
        let state = self.inner.state();
        let job = state.jobs.get(id).ok_or_else(|| Error::not_found("Job not found."))?;
        let lines = state.logs.get(id);
        let kept = lines.map_or(0, VecDeque::len);
        let dropped = job.log_lines.saturating_sub(kept);
        let start = since.saturating_sub(dropped);
        Ok(LogChunk {
            next: job.log_lines,
            lines: lines.map(|l| l.iter().skip(start).cloned().collect()).unwrap_or_default(),
        })
    }

    /// Finished training jobs whose model is on disk, newest first.
    pub fn voices(&self, framework: Option<&str>) -> Vec<Job> {
        self.list()
            .into_iter()
            .filter(|job| {
                job.task == "train"
                    && job.state == JobState::Completed
                    && framework.is_none_or(|wanted| job.framework == wanted)
                    && job.primary_model().is_some()
            })
            .collect()
    }

    /// The local file of a downloaded artifact.
    pub fn artifact_path(&self, id: &str, name: &str) -> Result<PathBuf> {
        let job = self.get(id)?;
        job.artifacts
            .iter()
            .find(|artifact| artifact.name == name)
            .and_then(|artifact| artifact.path.as_deref())
            .map(PathBuf::from)
            .filter(|path| path.is_file())
            .ok_or_else(|| Error::not_found("That file has not been downloaded."))
    }

    /// Validate and start a job. Must be called inside a Tokio runtime.
    pub fn create(&self, request: CreateJob) -> Result<Job> {
        if self.inner.closing.load(Ordering::SeqCst) {
            return Err(Error::invalid("VoiceStudio is closing: no new jobs can start."));
        }
        let framework = frameworks::get(&request.framework)?;
        let plan = framework.normalize(&request.task, request.steps.as_deref(), &request.params)?;
        if !GPU_CHOICES.contains(&request.gpu.as_str()) {
            return Err(Error::invalid(format!("GPU must be one of {GPU_CHOICES:?}.")));
        }
        let name: String = request.name.trim().chars().take(80).collect();
        let name =
            if name.is_empty() { format!("{} {}", framework.name, plan.task.label) } else { name };

        for key in request.inputs.keys() {
            if !plan.task.inputs.iter().any(|input| input.key == key) {
                return Err(Error::invalid(format!("Unknown input '{key}'.")));
            }
        }
        let mut inputs = BTreeMap::new();
        for input in &plan.task.inputs {
            let path = match request.inputs.get(input.key) {
                None => None,
                Some(InputSource::File(path)) => Some(check_file(input.kind, input.label, path)?),
                Some(InputSource::Voice(voice_id)) => {
                    if input.kind != InputKind::Voice {
                        return Err(Error::invalid(format!(
                            "{} takes an audio file, not a voice.",
                            input.label
                        )));
                    }
                    Some(self.voice_model_path(voice_id, &request.framework)?)
                }
            };
            if path.is_none() && input.required {
                return Err(Error::invalid(format!("Missing input: {}.", input.label)));
            }
            inputs.insert(input.key.to_owned(), path.map(|p| p.to_string_lossy().into_owned()));
        }
        let provided = |key: &str| inputs.get(key).is_some_and(Option::is_some);
        if request.framework == "f5_tts"
            && request.task == "infer"
            && !provided("voice")
            && !provided("ref_audio")
        {
            return Err(Error::invalid("Choose a trained voice or add a reference clip."));
        }

        let steps = plan
            .task
            .steps
            .iter()
            .map(|step| {
                let chosen = plan.steps.iter().any(|id| id == step.id);
                let status = if chosen { StepStatus::Pending } else { StepStatus::Skipped };
                StepState::new(step.id, step.label, status)
            })
            .collect();
        let id: String = uuid::Uuid::new_v4().simple().to_string().chars().take(12).collect();
        let mut job = Job {
            id: id.clone(),
            voice_slug: slugify(&name),
            name,
            framework: request.framework,
            task: request.task,
            gpu: request.gpu,
            high_mem: request.high_mem,
            keep_session: request.keep_session,
            params: plan.params,
            inputs,
            steps,
            state: JobState::Queued,
            phase: "Queued".to_owned(),
            error: None,
            session: None,
            colab_url: None,
            session_kept: false,
            gpu_info: None,
            artifacts: Vec::new(),
            created_at: now(),
            started_at: None,
            finished_at: None,
            log_lines: 0,
            progress: 0.0,
            quality: None,
        };
        job.refresh_progress();

        {
            let mut state = self.inner.state();
            state.jobs.insert(id.clone(), job.clone());
            state.logs.insert(id.clone(), VecDeque::new());
            state.cancels.insert(id.clone(), Arc::new(Notify::new()));
        }
        self.inner.save(&job);
        (self.inner.events)(JobEvent::Updated { job: Box::new(job.clone()) });
        self.inner.spawn(&id, Mode::Full);
        Ok(job)
    }

    /// Download again the files a failed job could not fetch, from the Colab
    /// VM that was kept for them. The VM is released once they are all here.
    /// Must be called inside a Tokio runtime.
    pub fn retry_downloads(&self, id: &str) -> Result<Job> {
        if self.inner.closing.load(Ordering::SeqCst) {
            return Err(Error::invalid("VoiceStudio is closing."));
        }
        let job = {
            let mut state = self.inner.state();
            let job = state.jobs.get_mut(id).ok_or_else(|| Error::not_found("Job not found."))?;
            let missing = job.artifacts.iter().any(|artifact| !artifact.downloaded);
            if job.state != JobState::Failed || !job.session_kept || job.session.is_none() {
                return Err(Error::invalid(
                    "Only a failed job whose Colab runtime was kept can retry its downloads.",
                ));
            }
            if !missing {
                return Err(Error::invalid("Every file of this job is already downloaded."));
            }
            prepare_retry(job);
            let job = job.clone();
            state.cancels.insert(id.to_owned(), Arc::new(Notify::new()));
            job
        };
        self.inner.save(&job);
        (self.inner.events)(JobEvent::Updated { job: Box::new(job.clone()) });
        self.inner.spawn(id, Mode::Downloads);
        Ok(job)
    }

    /// App exit: stop taking jobs, cancel the running ones (each releases its
    /// VM) and wait up to `grace` for them. Jobs that are downloading their
    /// results are left to finish instead, so a model is not lost at the last
    /// step. Whatever is still unfinished after `grace` is picked up by
    /// `recover` on the next launch.
    pub async fn shutdown(&self, grace: Duration) {
        self.inner.closing.store(true, Ordering::SeqCst);
        let (cancels, tasks) = {
            let mut guard = self.inner.state();
            let state = &mut *guard;
            let cancels: Vec<(String, Arc<Notify>)> = state
                .jobs
                .values()
                .filter(|job| !job.state.is_terminal() && job.state != JobState::Downloading)
                .filter_map(|job| Some((job.id.clone(), state.cancels.get(&job.id)?.clone())))
                .collect();
            let tasks: Vec<JoinHandle<()>> = state.tasks.drain().map(|(_, task)| task).collect();
            (cancels, tasks)
        };
        for (id, cancel) in cancels {
            self.inner.log(&id, "[voicestudio] VoiceStudio is closing: stopping the job".into());
            cancel.notify_one();
        }
        let all = async {
            for task in tasks {
                let _ = task.await;
            }
        };
        if tokio::time::timeout(grace, all).await.is_err() {
            tracing::warn!(
                "Jobs still running after {grace:?} at exit; they are recovered on next launch"
            );
        }
    }

    /// Next launch after a crash or a forced exit: release the VMs of jobs
    /// that were still running, or, when a job had finished its pipeline but
    /// not its downloads, fetch the files first. Call once at startup, after
    /// the engine has reconnected its sessions. Must be called inside a Tokio
    /// runtime.
    pub async fn recover(&self) {
        let interrupted = std::mem::take(&mut self.inner.state().interrupted);
        for (id, was) in interrupted {
            let Some(job) = self.inner.snapshot(&id) else { continue };
            let Some(session) = job.session.clone() else { continue };
            if job.keep_session || was == JobState::Queued {
                continue;
            }
            let pending_model = job.artifacts.iter().any(|a| !a.downloaded && must_keep(a));
            if was == JobState::Downloading && pending_model {
                self.inner.log(
                    &id,
                    "[voicestudio] Resuming the downloads interrupted when VoiceStudio closed"
                        .into(),
                );
                if let Err(error) = self.retry_downloads(&id) {
                    tracing::warn!("Could not resume the downloads of job {id}: {error}");
                }
                continue;
            }
            let (message, released) = match self.inner.release_with_retry(&id, &session).await {
                Ok(()) => (
                    format!(
                        "VoiceStudio was closed while this job was running. Its Colab runtime \
                         '{session}' has been released."
                    ),
                    true,
                ),
                Err(error) => (
                    format!(
                        "VoiceStudio was closed while this job was running, and its Colab \
                         runtime '{session}' could not be released ({error}). Release it from \
                         the Colab runtimes list."
                    ),
                    false,
                ),
            };
            self.inner.log(&id, format!("[voicestudio] {message}"));
            self.inner.update(&id, true, |job| {
                job.error = Some(message);
                job.session_kept = !released;
            });
        }
    }

    /// Ask a running job to stop. The VM is released before it reports `cancelled`.
    pub fn cancel(&self, id: &str) -> Result<Job> {
        let job = self.get(id)?;
        if job.state.is_terminal() {
            return Ok(job);
        }
        let notify = self.inner.state().cancels.get(id).cloned();
        if let Some(notify) = notify {
            notify.notify_one();
        }
        self.inner.log(id, "[voicestudio] Cancellation requested".to_owned());
        Ok(job)
    }

    /// Remove a finished job and its files.
    pub fn delete(&self, id: &str) -> Result<()> {
        let job = self.get(id)?;
        if !job.state.is_terminal() {
            return Err(Error::invalid("Cancel the job before deleting it."));
        }
        {
            let mut state = self.inner.state();
            state.jobs.remove(id);
            state.logs.remove(id);
            state.cancels.remove(id);
        }
        match std::fs::remove_dir_all(self.inner.job_dir(id)) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error.into()),
            _ => {}
        }
        (self.inner.events)(JobEvent::Deleted { job_id: id.to_owned() });
        Ok(())
    }

    fn voice_model_path(&self, voice_id: &str, framework: &str) -> Result<PathBuf> {
        let source = self.get(voice_id)?;
        if source.framework != framework {
            return Err(Error::invalid(format!(
                "'{}' is a {} voice, not {framework}.",
                source.name, source.framework
            )));
        }
        let model = source
            .primary_model()
            .and_then(|artifact| artifact.path.clone())
            .ok_or_else(|| Error::invalid(format!("'{}' has no downloaded model.", source.name)))?;
        Ok(PathBuf::from(model))
    }
}

fn check_file(kind: InputKind, label: &str, path: &Path) -> Result<PathBuf> {
    if !path.is_file() {
        return Err(Error::invalid(format!("{label}: {} is not a file.", path.display())));
    }
    let extension =
        path.extension().and_then(|ext| ext.to_str()).unwrap_or_default().to_ascii_lowercase();
    let allowed = match kind {
        InputKind::Audio => AUDIO_EXTENSIONS.contains(&extension.as_str()),
        InputKind::Voice => extension == "zip",
    };
    if !allowed {
        let expected = match kind {
            InputKind::Audio => "an audio file (WAV, MP3, M4A, FLAC, ...)",
            InputKind::Voice => "a .zip voice model",
        };
        return Err(Error::invalid(format!("{label} must be {expected}.")));
    }
    Ok(path.to_path_buf())
}

pub fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 32 && id.chars().all(|c| c.is_ascii_alphanumeric())
}

fn state_label(state: JobState) -> &'static str {
    match state {
        JobState::Queued => "queued",
        JobState::Provisioning => "provisioning",
        JobState::Uploading => "uploading",
        JobState::Running => "running",
        JobState::Downloading => "downloading",
        JobState::Stopping => "stopping",
        JobState::Completed => "completed",
        JobState::Failed => "failed",
        JobState::Cancelled => "cancelled",
    }
}

fn write_job(dir: &Path, job: &Job) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let bytes = serde_json::to_vec_pretty(job).map_err(std::io::Error::other)?;
    let tmp = dir.join("job.json.tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, dir.join("job.json"))
}

impl Inner {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn job_dir(&self, id: &str) -> PathBuf {
        self.root.join(id)
    }

    fn snapshot(&self, id: &str) -> Option<Job> {
        self.state().jobs.get(id).cloned()
    }

    fn save(&self, job: &Job) {
        if let Err(error) = write_job(&self.job_dir(&job.id), job) {
            tracing::warn!("Could not save job {}: {error}", job.id);
        }
    }

    fn load(&self) {
        let Ok(entries) = std::fs::read_dir(&self.root) else { return };
        for entry in entries.flatten() {
            let dir = entry.path();
            let Ok(text) = std::fs::read_to_string(dir.join("job.json")) else { continue };
            let Ok(mut job) = serde_json::from_str::<Job>(&text) else { continue };
            if !valid_id(&job.id) {
                continue;
            }
            if !job.state.is_terminal() {
                self.state().interrupted.push((job.id.clone(), job.state));
                job.session_kept = job.session.is_some() && job.state != JobState::Queued;
                job.state = JobState::Failed;
                job.phase = "Failed".to_owned();
                job.error = Some(format!(
                    "VoiceStudio was closed while this job was running. The Colab runtime '{}' may \
                     still be active: release it from the Colab runtimes list.",
                    job.session.as_deref().unwrap_or("?")
                ));
                if job.finished_at.is_none() {
                    job.finished_at = Some(now());
                }
                job.refresh_progress();
                self.save(&job);
            }
            let log = std::fs::read_to_string(dir.join("log.txt")).unwrap_or_default();
            let all: Vec<&str> = log.lines().collect();
            let tail = all[all.len().saturating_sub(MAX_MEMORY_LOG)..]
                .iter()
                .map(|line| (*line).to_owned())
                .collect();
            let mut state = self.state();
            state.logs.insert(job.id.clone(), tail);
            state.jobs.insert(job.id.clone(), job);
        }
    }

    /// Change a job, then save it (when `persist`) and tell the UI.
    fn update(&self, id: &str, persist: bool, change: impl FnOnce(&mut Job)) -> Option<Job> {
        let snapshot = {
            let mut state = self.state();
            let job = state.jobs.get_mut(id)?;
            change(job);
            job.refresh_progress();
            job.clone()
        };
        if persist {
            self.save(&snapshot);
        }
        (self.events)(JobEvent::Updated { job: Box::new(snapshot.clone()) });
        Some(snapshot)
    }

    fn set_state(&self, id: &str, state: JobState, phase: String) {
        self.update(id, true, |job| {
            job.state = state;
            job.phase.clone_from(&phase);
        });
        self.log(id, format!("[voicestudio] {phase}"));
    }

    fn log(&self, id: &str, line: String) {
        let index = {
            let mut guard = self.state();
            let state = &mut *guard;
            let Some(job) = state.jobs.get_mut(id) else { return };
            let index = job.log_lines;
            job.log_lines += 1;
            let buffer = state.logs.entry(id.to_owned()).or_default();
            buffer.push_back(line.clone());
            while buffer.len() > MAX_MEMORY_LOG {
                buffer.pop_front();
            }
            index
        };
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.job_dir(id).join("log.txt"));
        if let Ok(mut file) = file {
            let _ = writeln!(file, "{line}");
        }
        (self.events)(JobEvent::Log { job_id: id.to_owned(), index, line });
    }

    /// One line of output from the VM: a progress marker or plain log text.
    fn on_line(&self, id: &str, line: String) {
        match marker_payload(&line) {
            None => self.log(id, line),
            Some(payload) => {
                if let Some(marker) = parse_marker(payload) {
                    // Progress ticks are frequent and not worth a disk write.
                    let durable = !matches!(marker, Marker::Progress { .. });
                    self.update(id, durable, |job| {
                        job.apply(marker);
                    });
                }
            }
        }
    }

    /// Start the task that drives a job, remembering it for `shutdown`.
    fn spawn(self: &Arc<Self>, id: &str, mode: Mode) {
        let task = tokio::spawn(Arc::clone(self).run(id.to_owned(), mode));
        let mut state = self.state();
        // A task that already finished has removed its entry and must not leave one behind.
        let running = state.jobs.get(id).is_some_and(|job| !job.state.is_terminal());
        if running && !task.is_finished() {
            state.tasks.insert(id.to_owned(), task);
        }
    }

    /// Run `op` up to `attempts` times, waiting longer after each failure.
    /// Errors that a retry cannot fix are returned at once.
    async fn retry<T, F, Fut>(&self, id: &str, what: &str, attempts: u32, mut op: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let attempts = attempts.max(1);
        let mut attempt = 1;
        loop {
            match op().await {
                Ok(value) => return Ok(value),
                Err(error) if attempt >= attempts || !transient(&error) => return Err(error),
                Err(error) => {
                    let delay = self.options.backoff(attempt);
                    self.log(
                        id,
                        format!(
                            "[voicestudio] {what} failed (attempt {attempt} of {attempts}): \
                             {error}. Retrying in {:.1} s",
                            delay.as_secs_f64()
                        ),
                    );
                    tokio::time::sleep(delay).await;
                    attempt += 1;
                }
            }
        }
    }

    async fn release_with_retry(&self, id: &str, session: &str) -> Result<()> {
        let what = format!("Release of Colab session {session}");
        self.retry(id, &what, self.options.release_attempts, || self.runner.release(session)).await
    }

    /// Wait for a free slot. `None` when the job is cancelled first.
    async fn wait_for_slot(&self, id: &str, cancel: &Notify) -> Option<OwnedSemaphorePermit> {
        if tokio::time::timeout(Duration::ZERO, cancel.notified()).await.is_ok() {
            return None;
        }
        if let Ok(permit) = Arc::clone(&self.slots).try_acquire_owned() {
            return Some(permit);
        }
        let max = self.options.max_concurrent.max(1);
        let phase = format!(
            "Waiting for a free slot ({max} job{} already running)",
            if max == 1 { " is" } else { "s are" }
        );
        self.update(id, true, |job| job.phase.clone_from(&phase));
        self.log(id, format!("[voicestudio] {phase}"));
        tokio::select! {
            biased;
            () = cancel.notified() => None,
            permit = Arc::clone(&self.slots).acquire_owned() => permit.ok(),
        }
    }

    async fn run(self: Arc<Self>, id: String, mode: Mode) {
        let Some(job) = self.snapshot(&id) else { return };
        let cancel = self.state().cancels.get(&id).cloned().unwrap_or_default();
        let session = match (mode, &job.session) {
            (Mode::Downloads, Some(session)) => session.clone(),
            _ => format!("vs-{}", id.chars().take(8).collect::<String>()),
        };

        // Whether a VM is (or may be) allocated and must be released.
        let mut created = mode == Mode::Downloads;
        let mut outcome: Result<(), Failure> = Ok(());
        let mut _slot = None;
        if mode == Mode::Full {
            self.update(&id, false, |job| job.started_at = Some(now()));
            self.update(&id, true, |job| job.session = Some(session.clone()));
            match self.wait_for_slot(&id, &cancel).await {
                Some(permit) => _slot = Some(permit),
                None => outcome = Err(Error::Cancelled.into()),
            }
            if outcome.is_ok() {
                self.set_state(
                    &id,
                    JobState::Provisioning,
                    format!("Requesting a {} runtime on Google Colab", job.gpu),
                );
                // Not cancellable: dropping the request could leave a VM allocated
                // that nobody releases. A cancel waits for the allocation instead.
                // Its own task, so a crash there still reaches the release below.
                let provision = {
                    let this = Arc::clone(&self);
                    let (session, gpu) = (session.clone(), job.gpu.clone());
                    tokio::spawn(async move {
                        this.runner.provision(&session, &gpu, job.high_mem).await
                    })
                };
                match provision.await {
                    Ok(Ok(provisioned)) => {
                        created = true;
                        self.update(&id, true, |job| {
                            job.colab_url = provisioned.colab_url.clone();
                        });
                    }
                    Ok(Err(error)) => outcome = Err(error.into()),
                    Err(error) => {
                        // It may have allocated the VM before failing.
                        created = true;
                        outcome = Err(crashed(error).into());
                    }
                }
            }
        }
        if created && outcome.is_ok() {
            // Its own task, so a panic fails the job instead of skipping the release.
            let mut work =
                tokio::spawn(Inner::stage(Arc::clone(&self), id.clone(), session.clone(), mode));
            outcome = tokio::select! {
                joined = &mut work => joined.unwrap_or_else(|error| Err(crashed(error).into())),
                () = cancel.notified() => {
                    work.abort();
                    let _ = work.await;
                    Err(Error::Cancelled.into())
                }
            };
        }

        let cancelled =
            matches!(&outcome, Err(failure) if matches!(failure.error, Error::Cancelled));
        // A retry that is cancelled must not throw the files away either.
        let keep_files = match &outcome {
            Err(failure) => failure.keep_vm || (mode == Mode::Downloads && cancelled),
            Ok(()) => false,
        };
        let mut kept = false;
        let mut release_error = None;
        if created {
            if job.keep_session {
                kept = true;
                self.log(
                    &id,
                    format!("[voicestudio] Keeping Colab session {session} alive (release it when done)"),
                );
            } else if keep_files {
                kept = true;
                self.log(
                    &id,
                    format!(
                        "[voicestudio] Keeping Colab session {session} so its files are not lost"
                    ),
                );
            } else {
                self.set_state(
                    &id,
                    JobState::Stopping,
                    format!("Releasing Colab session {session}"),
                );
                if let Err(error) = self.release_with_retry(&id, &session).await {
                    kept = true;
                    self.log(
                        &id,
                        format!(
                            "[voicestudio] WARNING: could not release session {session}: {error}. \
                             Release it from the Colab runtimes list."
                        ),
                    );
                    release_error = Some(format!(
                        "The Colab runtime '{session}' could not be released ({error}). Release \
                         it from the Colab runtimes list."
                    ));
                }
            }
        }
        drop(_slot);

        let (state, mut error) = match outcome {
            Ok(()) => (JobState::Completed, None),
            Err(failure) if matches!(failure.error, Error::Cancelled) => {
                (JobState::Cancelled, None)
            }
            Err(failure) => (JobState::Failed, Some(failure.error.to_string())),
        };
        if let Some(error) = &error {
            self.log(&id, format!("[voicestudio] ERROR: {error}"));
        }
        if let Some(release_error) = release_error {
            error = Some(match error {
                Some(error) => format!("{error} {release_error}"),
                None => release_error,
            });
        }
        let phase = match state {
            JobState::Completed if kept && !job.keep_session => {
                "Completed, but the Colab runtime is still allocated"
            }
            JobState::Completed => "Completed",
            JobState::Cancelled if self.closing.load(Ordering::SeqCst) => {
                "Cancelled: VoiceStudio was closed"
            }
            JobState::Cancelled => "Cancelled",
            _ => "Failed",
        };
        // Logged before the final update, so a reader that sees the job finish
        // also sees every line.
        self.log(&id, format!("[voicestudio] Job {}", state_label(state)));
        self.update(&id, true, |job| {
            job.state = state;
            phase.clone_into(&mut job.phase);
            job.error.clone_from(&error);
            job.session_kept = kept;
            job.finished_at = Some(now());
            for step in &mut job.steps {
                if step.status == StepStatus::Running {
                    step.status = if state == JobState::Failed {
                        StepStatus::Failed
                    } else {
                        StepStatus::Pending
                    };
                }
            }
        });
        let mut state = self.state();
        state.cancels.remove(&id);
        state.tasks.remove(&id);
    }

    /// The part of a job that runs on an allocated VM.
    async fn stage(
        this: Arc<Self>,
        id: String,
        session: String,
        mode: Mode,
    ) -> Result<(), Failure> {
        if mode == Mode::Full {
            Inner::pipeline(&this, &id, &session).await?;
        }
        Inner::downloads(&this, &id, &session).await
    }

    /// Upload inputs and run the generated script.
    async fn pipeline(this: &Arc<Self>, id: &str, session: &str) -> Result<()> {
        let job = this.snapshot(id).ok_or_else(|| Error::not_found("Job not found."))?;
        let framework = frameworks::get(&job.framework)?;

        let mut remote_inputs = Map::new();
        for (key, local) in &job.inputs {
            let Some(local) = local else {
                remote_inputs.insert(key.clone(), Value::Null);
                continue;
            };
            let local = Path::new(local);
            let file = local.file_name().and_then(|name| name.to_str()).unwrap_or("input");
            let remote = format!("/content/vs_in_{key}_{}", safe_filename(file, "file"));
            this.set_state(id, JobState::Uploading, format!("Uploading {file}"));
            this.runner.upload(session, local, &remote).await.map_err(|error| {
                Error::runtime(error.status(), format!("Upload of {file} failed: {error}"))
            })?;
            remote_inputs.insert(key.clone(), Value::String(remote));
        }

        let steps: Vec<&str> = job
            .steps
            .iter()
            .filter(|step| step.status != StepStatus::Skipped)
            .map(|step| step.id.as_str())
            .collect();
        let config = json!({
            "job_id": job.id,
            "voice_slug": job.voice_slug,
            "params": job.params,
            "inputs": remote_inputs,
            "steps": steps,
        });
        let script = framework.build_script(&job.task, &config)?;
        tokio::fs::create_dir_all(this.job_dir(id)).await?;
        tokio::fs::write(this.job_dir(id).join("remote_job.py"), &script).await?;

        this.set_state(id, JobState::Running, "Running pipeline on Colab".to_owned());
        let sink: LineSink = {
            let this = Arc::clone(this);
            let id = id.to_owned();
            Arc::new(move |line: String| this.on_line(&id, line))
        };
        let outcome = this.runner.exec(session, &script, sink).await?;
        if !outcome.ok {
            let detail = outcome.error.map(|error| format!(" ({error})")).unwrap_or_default();
            return Err(Error::runtime(
                None,
                format!("The pipeline failed on Colab{detail}. See the log for details."),
            ));
        }
        Ok(())
    }

    /// Download every artifact not downloaded yet, retrying transient errors.
    /// A model that still cannot be fetched keeps the VM; an optional file
    /// (a test sample) is only a warning.
    async fn downloads(this: &Arc<Self>, id: &str, session: &str) -> Result<(), Failure> {
        let out_dir = this.job_dir(id).join("artifacts");
        tokio::fs::create_dir_all(&out_dir).await?;
        let attempts = this.options.download_attempts.max(1);
        let artifacts = this.snapshot(id).map(|job| job.artifacts).unwrap_or_default();
        let mut lost = Vec::new();
        for (index, artifact) in artifacts.iter().enumerate() {
            let present = artifact.path.as_deref().is_some_and(|path| Path::new(path).is_file());
            if artifact.downloaded && present {
                continue;
            }
            this.set_state(id, JobState::Downloading, format!("Downloading {}", artifact.name));
            let local = out_dir.join(&artifact.name);
            let (runner, remote, target) =
                (&this.runner, artifact.remote.as_str(), local.as_path());
            let what = format!("Download of {}", artifact.name);
            let name = artifact.name.as_str();
            let result = this
                .retry(id, &what, attempts, || async move {
                    runner.download(session, remote, target).await?;
                    tokio::fs::metadata(target).await.map_err(|_| {
                        Error::runtime(
                            None,
                            format!("Download of {name} reported success but no file was written."),
                        )
                    })
                })
                .await;
            match result {
                Ok(metadata) => {
                    this.update(id, true, |job| {
                        if let Some(artifact) = job.artifacts.get_mut(index) {
                            artifact.path = Some(local.to_string_lossy().into_owned());
                            artifact.size = metadata.len();
                            artifact.downloaded = true;
                        }
                    });
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled.into()),
                Err(error) if must_keep(artifact) => lost.push(format!("{name} ({error})")),
                Err(error) => this.log(
                    id,
                    format!("[voicestudio] WARNING: skipped optional file {name}: {error}"),
                ),
            }
        }
        if !lost.is_empty() {
            let error = Error::runtime(
                None,
                format!(
                    "Could not download {} after {attempts} attempts. The Colab runtime \
                     '{session}' was kept so nothing is lost: retry the download, or release \
                     the runtime from the Colab runtimes list once you no longer need it.",
                    lost.join(", ")
                ),
            );
            return Err(Failure { error, keep_vm: true });
        }
        let produced = this
            .snapshot(id)
            .is_some_and(|job| job.artifacts.iter().any(|a| a.primary && a.path.is_some()));
        if !produced {
            return Err(
                Error::runtime(None, "The pipeline finished but produced no output file.").into()
            );
        }
        Ok(())
    }
}

/// An artifact whose loss would waste the job: the main output or a model.
fn must_keep(artifact: &Artifact) -> bool {
    artifact.primary || artifact.kind == "model"
}

/// Whether trying the same call again may succeed.
fn transient(error: &Error) -> bool {
    !matches!(
        error,
        Error::Cancelled
            | Error::NotFound(_)
            | Error::InvalidInput(_)
            | Error::NotConnected
            | Error::AuthExpired(_)
    )
}

/// A job task that panicked or was aborted.
fn crashed(error: JoinError) -> Error {
    if error.is_cancelled() {
        return Error::Cancelled;
    }
    let panic = error.into_panic();
    let detail = panic
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown error".to_owned());
    Error::internal(format!("The job stopped unexpectedly: {detail}"))
}

/// Reset a failed job so its missing downloads can run again.
fn prepare_retry(job: &mut Job) {
    job.state = JobState::Downloading;
    "Retrying downloads".clone_into(&mut job.phase);
    job.error = None;
    job.finished_at = None;
    job.refresh_progress();
}
