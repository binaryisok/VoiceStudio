//! The job manager: validates a request, then drives a VM through provision,
//! upload, run, download and release, keeping every job on disk.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{json, Map, Value};
use tokio::sync::Notify;
use vs_engine::{Error, Result};

use crate::frameworks::{self, InputKind, GPU_CHOICES};
use crate::job::{marker_payload, parse_marker, Job, JobState, Marker, StepState, StepStatus};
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

#[derive(Default)]
struct State {
    jobs: BTreeMap<String, Job>,
    logs: HashMap<String, VecDeque<String>>,
    cancels: HashMap<String, Arc<Notify>>,
}

struct Inner {
    root: PathBuf,
    runner: Arc<dyn Runner>,
    events: EventSink,
    state: Mutex<State>,
}

#[derive(Clone)]
pub struct JobManager {
    inner: Arc<Inner>,
}

impl JobManager {
    /// Open the jobs folder `root`, loading earlier jobs. A job that was still
    /// running when the app closed is marked failed: its VM may still be up.
    pub fn new(root: PathBuf, runner: Arc<dyn Runner>, events: EventSink) -> Result<Self> {
        std::fs::create_dir_all(&root)?;
        let inner = Arc::new(Inner { root, runner, events, state: Mutex::new(State::default()) });
        inner.load();
        Ok(Self { inner })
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
        tokio::spawn(Arc::clone(&self.inner).run(id));
        Ok(job)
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

    async fn run(self: Arc<Self>, id: String) {
        let Some(job) = self.snapshot(&id) else { return };
        let cancel = self.state().cancels.get(&id).cloned().unwrap_or_default();
        let session = format!("vs-{}", id.chars().take(8).collect::<String>());
        self.update(&id, false, |job| job.started_at = Some(now()));
        self.update(&id, true, |job| job.session = Some(session.clone()));

        let mut created = false;
        let mut outcome: Result<()> = Ok(());
        let cancelled_early = tokio::time::timeout(Duration::ZERO, cancel.notified()).await.is_ok();
        if cancelled_early {
            outcome = Err(Error::Cancelled);
        } else {
            self.set_state(
                &id,
                JobState::Provisioning,
                format!("Requesting a {} runtime on Google Colab", job.gpu),
            );
            // Not cancellable: dropping the request could leave a VM allocated
            // that nobody releases. A cancel waits for the allocation instead.
            match self.runner.provision(&session, &job.gpu, job.high_mem).await {
                Ok(provisioned) => {
                    created = true;
                    self.update(&id, true, |job| job.colab_url = provisioned.colab_url.clone());
                }
                Err(error) => outcome = Err(error),
            }
        }
        if created {
            tokio::select! {
                result = Inner::pipeline(&self, &id, &session) => outcome = result,
                () = cancel.notified() => outcome = Err(Error::Cancelled),
            }
        }

        if created {
            if job.keep_session {
                self.log(
                    &id,
                    format!("[voicestudio] Keeping Colab session {session} alive (release it when done)"),
                );
            } else {
                self.set_state(
                    &id,
                    JobState::Stopping,
                    format!("Releasing Colab session {session}"),
                );
                if let Err(error) = self.runner.release(&session).await {
                    self.log(
                        &id,
                        format!(
                            "[voicestudio] WARNING: could not release session {session}: {error}. \
                             Release it from the Colab runtimes list."
                        ),
                    );
                }
            }
        }

        let (state, error) = match outcome {
            Ok(()) => (JobState::Completed, None),
            Err(Error::Cancelled) => (JobState::Cancelled, None),
            Err(error) => (JobState::Failed, Some(error.to_string())),
        };
        if let Some(error) = &error {
            self.log(&id, format!("[voicestudio] ERROR: {error}"));
        }
        // Logged before the final update, so a reader that sees the job finish
        // also sees every line.
        self.log(&id, format!("[voicestudio] Job {}", state_label(state)));
        self.update(&id, true, |job| {
            job.state = state;
            job.phase = match state {
                JobState::Completed => "Completed",
                JobState::Cancelled => "Cancelled",
                _ => "Failed",
            }
            .to_owned();
            job.error.clone_from(&error);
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
        self.state().cancels.remove(&id);
    }

    /// Upload inputs, run the generated script, download the artifacts.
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
            this.runner.upload(session, local, &remote).await?;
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

        let out_dir = this.job_dir(id).join("artifacts");
        tokio::fs::create_dir_all(&out_dir).await?;
        let artifacts = this.snapshot(id).map(|job| job.artifacts).unwrap_or_default();
        for (index, artifact) in artifacts.iter().enumerate() {
            this.set_state(id, JobState::Downloading, format!("Downloading {}", artifact.name));
            let local = out_dir.join(&artifact.name);
            this.runner.download(session, &artifact.remote, &local).await?;
            let Ok(metadata) = tokio::fs::metadata(&local).await else {
                return Err(Error::runtime(
                    None,
                    format!(
                        "Download of {} reported success but no file was written.",
                        artifact.name
                    ),
                ));
            };
            this.update(id, true, |job| {
                if let Some(artifact) = job.artifacts.get_mut(index) {
                    artifact.path = Some(local.to_string_lossy().into_owned());
                    artifact.size = metadata.len();
                    artifact.downloaded = true;
                }
            });
        }
        let produced = this
            .snapshot(id)
            .is_some_and(|job| job.artifacts.iter().any(|a| a.primary && a.path.is_some()));
        if !produced {
            return Err(Error::runtime(None, "The pipeline finished but produced no output file."));
        }
        Ok(())
    }
}
