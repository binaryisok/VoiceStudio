//! Reliability of the job layer against the mock Google: VMs are released
//! however a job ends (failure, cancel, crash, app exit, next launch), flaky
//! downloads and releases are retried, a model that cannot be downloaded keeps
//! its VM until a retry fetches it, and concurrent jobs are capped.
//!
//! Provisioning, uploads, downloads and releases go through the real
//! `ColabRunner` and the mock; only the script run is scripted, because the
//! mock kernel cannot execute the generated Python.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::json;
use vs_engine::auth::{AuthManager, OAuthClient};
use vs_engine::colab::ColabClient;
use vs_engine::config::Endpoints;
use vs_engine::history::HistoryLog;
use vs_engine::secrets::{MemoryStore, SecretStore};
use vs_engine::session::SessionManager;
use vs_engine::Result;
use vs_mock_colab::{MockFile, MockGoogle};
use vs_studio::{
    ColabRunner, CreateJob, EventSink, ExecOutcome, InputSource, Job, JobManager, JobOptions,
    JobState, LineSink, Provisioned, Runner,
};

const MODEL: &[u8] = b"PK-trained-model";

const LINES: &[&str] = &[
    r#"@@VS {"type":"step","id":"train","status":"running"}"#,
    "training...",
    r#"@@VS {"type":"step","id":"train","status":"done","seconds":9}"#,
    r#"@@VS {"type":"artifact","remote":"/content/vs_output/voice_model.zip","name":"voice_model.zip","kind":"model","size":16,"primary":true}"#,
    r#"@@VS {"type":"artifact","remote":"/content/vs_output/sample.wav","name":"sample.wav","kind":"audio","size":4,"primary":false}"#,
];

/// `ColabRunner` with a scripted `exec`.
struct Scripted {
    colab: ColabRunner,
    hang: AtomicBool,
    crash: AtomicBool,
    running: Arc<AtomicUsize>,
    peak: AtomicUsize,
}

/// Counts a running script until it returns or is aborted.
struct Running(Arc<AtomicUsize>);

impl Drop for Running {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl Runner for Scripted {
    async fn provision(&self, session: &str, gpu: &str, high_mem: bool) -> Result<Provisioned> {
        self.colab.provision(session, gpu, high_mem).await
    }

    async fn upload(&self, session: &str, local: &Path, remote: &str) -> Result<()> {
        self.colab.upload(session, local, remote).await
    }

    async fn exec(&self, _session: &str, _script: &str, on_line: LineSink) -> Result<ExecOutcome> {
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        let _running = Running(self.running.clone());
        self.peak.fetch_max(now, Ordering::SeqCst);
        if self.crash.load(Ordering::SeqCst) {
            panic!("simulated crash in the job task");
        }
        for line in LINES {
            on_line((*line).to_owned());
        }
        if self.hang.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_secs(3600)).await;
        }
        Ok(ExecOutcome { ok: true, error: None })
    }

    async fn download(&self, session: &str, remote: &str, local: &Path) -> Result<u64> {
        self.colab.download(session, remote, local).await
    }

    async fn release(&self, session: &str) -> Result<()> {
        self.colab.release(session).await
    }
}

struct Env {
    mock: MockGoogle,
    sessions: SessionManager,
    runner: Arc<Scripted>,
    manager: JobManager,
    dir: tempfile::TempDir,
}

fn fast() -> JobOptions {
    JobOptions {
        max_concurrent: 2,
        download_attempts: 3,
        release_attempts: 3,
        retry_delay: Duration::from_millis(10),
        max_retry_delay: Duration::from_millis(40),
    }
}

async fn env(options: JobOptions) -> Env {
    let mock = MockGoogle::start().await;
    {
        let mut state = mock.state();
        let files = &mut state.new_runtime_files;
        files.insert("content/vs_output".into(), MockFile::Directory);
        files.insert("content/vs_output/voice_model.zip".into(), MockFile::Binary(MODEL.into()));
        files.insert("content/vs_output/sample.wav".into(), MockFile::Binary(b"RIFF".to_vec()));
    }
    let store = Arc::new(MemoryStore::default());
    store.set("google-refresh-token", &mock.state().grant_refresh_token()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let auth = Arc::new(AuthManager::new(
        vs_engine::http::build_client().unwrap(),
        Endpoints::single_host(&mock.base_url),
        OAuthClient { client_id: "test-client".into(), client_secret: None },
        store,
        dir.path().join("account.json"),
    ));
    let sessions = SessionManager::new(
        Arc::new(ColabClient::new(auth)),
        Arc::new(HistoryLog::new(dir.path().join("history"))),
        dir.path().join("sessions.json"),
    );
    let runner = scripted(&sessions);
    let manager = open(dir.path(), runner.clone(), options);
    Env { mock, sessions, runner, manager, dir }
}

fn scripted(sessions: &SessionManager) -> Arc<Scripted> {
    Arc::new(Scripted {
        colab: ColabRunner::new(sessions.clone()),
        hang: AtomicBool::new(false),
        crash: AtomicBool::new(false),
        running: Arc::default(),
        peak: AtomicUsize::new(0),
    })
}

fn open(dir: &Path, runner: Arc<Scripted>, options: JobOptions) -> JobManager {
    let events: EventSink = Arc::new(|_| {});
    JobManager::with_options(dir.join("jobs"), runner, events, options).unwrap()
}

impl Env {
    fn request(&self) -> CreateJob {
        let input = self.dir.path().join("take.wav");
        std::fs::write(&input, b"RIFF-voice").unwrap();
        CreateJob {
            framework: "f5_tts".into(),
            task: "train".into(),
            name: "Voice".into(),
            gpu: "T4".into(),
            high_mem: false,
            keep_session: false,
            steps: None,
            params: json!({"epochs": 2}).as_object().cloned().unwrap_or_default(),
            inputs: BTreeMap::from([("audio".to_owned(), InputSource::File(input))]),
        }
    }

    fn vms(&self) -> usize {
        self.mock.state().assignments.len()
    }

    fn log(&self, manager: &JobManager, id: &str) -> Vec<String> {
        manager.logs(id, 0).unwrap().lines
    }
}

async fn wait_for(manager: &JobManager, id: &str, done: impl Fn(&Job) -> bool) -> Job {
    for _ in 0..1000 {
        let job = manager.get(id).unwrap();
        if done(&job) {
            return job;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let job = manager.get(id).unwrap();
    panic!("timed out; state {:?}, phase {}, error {:?}", job.state, job.phase, job.error);
}

async fn finished(manager: &JobManager, id: &str) -> Job {
    wait_for(manager, id, |job| job.state.is_terminal()).await
}

fn model(job: &Job) -> &vs_studio::Artifact {
    job.artifacts.iter().find(|artifact| artifact.kind == "model").unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_flaky_download_is_retried_and_the_vm_released() {
    let env = env(fast()).await;
    env.mock.state().fail_file_reads = 2;
    let created = env.manager.create(env.request()).unwrap();
    let job = finished(&env.manager, &created.id).await;

    assert_eq!(job.state, JobState::Completed, "{:?}", job.error);
    assert_eq!(job.error, None);
    assert!(!job.session_kept);
    assert_eq!(std::fs::read(model(&job).path.as_ref().unwrap()).unwrap(), MODEL);
    let log = env.log(&env.manager, &job.id);
    assert!(log.iter().any(|line| line.contains("attempt 1 of 3")), "{log:?}");
    assert_eq!(env.vms(), 0, "the VM is released");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_cannot_be_downloaded_keeps_its_vm_until_a_retry_fetches_it() {
    let env = env(fast()).await;
    env.mock.state().fail_file_reads = 1000;
    let created = env.manager.create(env.request()).unwrap();
    let job = finished(&env.manager, &created.id).await;

    assert_eq!(job.state, JobState::Failed);
    let error = job.error.clone().unwrap();
    assert!(error.contains("voice_model.zip") && error.contains("after 3 attempts"), "{error}");
    assert!(error.contains("was kept"), "{error}");
    assert!(job.session_kept);
    assert!(!model(&job).downloaded);
    assert_eq!(env.vms(), 1, "the VM holding the model is not released");
    // A failed transfer leaves no truncated file behind.
    let artifacts = env.dir.path().join("jobs").join(&job.id).join("artifacts");
    let leftovers: Vec<_> = std::fs::read_dir(&artifacts).unwrap().flatten().collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    // Only a failed job with a kept VM can retry, and only once at a time.
    assert!(env.manager.retry_downloads("nope").is_err());

    env.mock.state().fail_file_reads = 0;
    let retrying = env.manager.retry_downloads(&job.id).unwrap();
    assert_eq!(retrying.state, JobState::Downloading);
    assert_eq!(retrying.error, None);
    assert!(env.manager.retry_downloads(&job.id).is_err());
    let job = finished(&env.manager, &job.id).await;

    assert_eq!(job.state, JobState::Completed, "{:?}", job.error);
    assert_eq!(std::fs::read(model(&job).path.as_ref().unwrap()).unwrap(), MODEL);
    assert!(job.artifacts.iter().all(|artifact| artifact.downloaded));
    assert!(!job.session_kept);
    assert_eq!(env.vms(), 0, "released once the files are safe");
    assert!(env.manager.retry_downloads(&job.id).is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_optional_file_that_cannot_be_downloaded_is_only_a_warning() {
    let env = env(fast()).await;
    // The script announces a test sample that is not on the VM.
    env.mock.state().new_runtime_files.remove("content/vs_output/sample.wav");
    let created = env.manager.create(env.request()).unwrap();
    let job = finished(&env.manager, &created.id).await;

    assert_eq!(job.state, JobState::Completed, "{:?}", job.error);
    assert!(model(&job).downloaded);
    let sample = job.artifacts.iter().find(|artifact| artifact.name == "sample.wav").unwrap();
    assert!(!sample.downloaded);
    let log = env.log(&env.manager, &job.id);
    assert!(log.iter().any(|line| line.contains("skipped optional file sample.wav")), "{log:?}");
    assert!(!job.session_kept);
    assert_eq!(env.vms(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_flaky_release_is_retried_until_colab_confirms() {
    let env = env(fast()).await;
    env.mock.state().fail_unassigns = 2;
    let created = env.manager.create(env.request()).unwrap();
    let job = finished(&env.manager, &created.id).await;

    assert_eq!(job.state, JobState::Completed, "{:?}", job.error);
    assert_eq!(job.phase, "Completed");
    assert!(!job.session_kept);
    assert_eq!(env.vms(), 0);
    let log = env.log(&env.manager, &job.id);
    assert!(log.iter().any(|line| line.contains("Release of Colab session")), "{log:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_release_that_keeps_failing_is_reported_clearly() {
    let env = env(fast()).await;
    env.mock.state().fail_unassigns = 1000;
    let created = env.manager.create(env.request()).unwrap();
    let job = finished(&env.manager, &created.id).await;

    // The model is safe, so the job completed, but the user is told.
    assert_eq!(job.state, JobState::Completed);
    assert!(model(&job).downloaded);
    assert!(job.phase.contains("still allocated"), "{}", job.phase);
    assert!(job.error.as_deref().unwrap().contains("could not be released"), "{:?}", job.error);
    assert!(job.session_kept);
    assert_eq!(env.vms(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_crashing_job_still_releases_its_vm() {
    let env = env(fast()).await;
    env.runner.crash.store(true, Ordering::SeqCst);
    let created = env.manager.create(env.request()).unwrap();
    let job = finished(&env.manager, &created.id).await;

    assert_eq!(job.state, JobState::Failed);
    let error = job.error.unwrap();
    assert!(error.contains("stopped unexpectedly") && error.contains("simulated crash"), "{error}");
    assert!(!job.session_kept);
    assert_eq!(env.vms(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelling_a_job_releases_its_vm() {
    let env = env(fast()).await;
    env.runner.hang.store(true, Ordering::SeqCst);
    let created = env.manager.create(env.request()).unwrap();
    wait_for(&env.manager, &created.id, |job| job.state == JobState::Running).await;
    assert_eq!(env.vms(), 1);

    env.manager.cancel(&created.id).unwrap();
    let job = finished(&env.manager, &created.id).await;
    assert_eq!(job.state, JobState::Cancelled);
    assert_eq!(job.phase, "Cancelled");
    assert_eq!(env.vms(), 0);
    assert_eq!(env.runner.running.load(Ordering::SeqCst), 0, "the script task was stopped");
}

#[tokio::test(flavor = "multi_thread")]
async fn closing_the_app_cancels_jobs_and_releases_their_vms() {
    let env = env(fast()).await;
    env.runner.hang.store(true, Ordering::SeqCst);
    let first = env.manager.create(env.request()).unwrap();
    let second = env.manager.create(env.request()).unwrap();
    for id in [&first.id, &second.id] {
        wait_for(&env.manager, id, |job| job.state == JobState::Running).await;
    }
    assert_eq!(env.vms(), 2);

    env.manager.shutdown(Duration::from_secs(10)).await;
    for id in [&first.id, &second.id] {
        let job = env.manager.get(id).unwrap();
        assert_eq!(job.state, JobState::Cancelled);
        assert_eq!(job.phase, "Cancelled: VoiceStudio was closed");
    }
    assert_eq!(env.vms(), 0);
    let refused = env.manager.create(env.request()).unwrap_err();
    assert!(refused.to_string().contains("closing"), "{refused}");
}

#[tokio::test(flavor = "multi_thread")]
async fn jobs_beyond_the_limit_wait_for_a_free_slot() {
    let env = env(JobOptions { max_concurrent: 1, ..fast() }).await;
    env.runner.hang.store(true, Ordering::SeqCst);
    let first = env.manager.create(env.request()).unwrap();
    wait_for(&env.manager, &first.id, |job| job.state == JobState::Running).await;

    let second = env.manager.create(env.request()).unwrap();
    let third = env.manager.create(env.request()).unwrap();
    let waiting = wait_for(&env.manager, &second.id, |job| job.phase.contains("free slot")).await;
    assert_eq!(waiting.state, JobState::Queued);
    assert_eq!(env.vms(), 1, "a queued job holds no VM");

    // A queued job can be cancelled without ever allocating a VM.
    env.manager.cancel(&second.id).unwrap();
    let cancelled = finished(&env.manager, &second.id).await;
    assert_eq!(cancelled.state, JobState::Cancelled);
    assert_eq!(cancelled.colab_url, None);

    // When the running job ends, the next one starts.
    env.manager.cancel(&first.id).unwrap();
    finished(&env.manager, &first.id).await;
    wait_for(&env.manager, &third.id, |job| job.state == JobState::Running).await;
    assert_eq!(env.vms(), 1);
    env.manager.cancel(&third.id).unwrap();
    finished(&env.manager, &third.id).await;

    assert_eq!(env.runner.peak.load(Ordering::SeqCst), 1);
    assert_eq!(env.vms(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_next_launch_releases_the_vm_of_a_job_the_app_left_running() {
    let env = env(fast()).await;
    env.runner.hang.store(true, Ordering::SeqCst);
    let created = env.manager.create(env.request()).unwrap();
    wait_for(&env.manager, &created.id, |job| job.state == JobState::Running).await;
    assert_eq!(env.vms(), 1);

    // The app died: a new manager opens the same folder.
    let reopened = open(env.dir.path(), scripted(&env.sessions), fast());
    let job = reopened.get(&created.id).unwrap();
    assert_eq!(job.state, JobState::Failed);
    assert!(job.session_kept);
    reopened.recover().await;

    let job = reopened.get(&created.id).unwrap();
    assert_eq!(job.state, JobState::Failed);
    assert!(job.error.as_deref().unwrap().contains("has been released"), "{:?}", job.error);
    assert!(!job.session_kept);
    assert_eq!(env.vms(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_next_launch_finishes_a_download_the_app_interrupted() {
    // The first run is stuck retrying its download when the app dies.
    let slow = JobOptions {
        download_attempts: 100,
        retry_delay: Duration::from_secs(3600),
        max_retry_delay: Duration::from_secs(3600),
        ..fast()
    };
    let env = env(slow).await;
    env.mock.state().fail_file_reads = 1;
    let created = env.manager.create(env.request()).unwrap();
    wait_for(&env.manager, &created.id, |job| job.state == JobState::Downloading).await;
    wait_for(&env.manager, &created.id, |_| env.mock.state().fail_file_reads == 0).await;

    let reopened = open(env.dir.path(), scripted(&env.sessions), fast());
    reopened.recover().await;
    let job = finished(&reopened, &created.id).await;

    assert_eq!(job.state, JobState::Completed, "{:?}", job.error);
    assert_eq!(std::fs::read(model(&job).path.as_ref().unwrap()).unwrap(), MODEL);
    assert_eq!(env.vms(), 0);
}

#[test]
fn backoff_doubles_up_to_the_cap() {
    let options = JobOptions::default();
    assert_eq!(options.backoff(1), Duration::from_secs(2));
    assert_eq!(options.backoff(2), Duration::from_secs(4));
    assert_eq!(options.backoff(3), Duration::from_secs(8));
    assert_eq!(options.backoff(10), Duration::from_secs(60));
    assert_eq!(options.backoff(100), Duration::from_secs(60));
}

#[tokio::test(flavor = "multi_thread")]
async fn keep_session_leaves_the_vm_up_and_flags_the_job() {
    let env = env(fast()).await;
    let mut request = env.request();
    request.keep_session = true;
    let created = env.manager.create(request).unwrap();
    let job = finished(&env.manager, &created.id).await;
    assert_eq!(job.state, JobState::Completed);
    assert_eq!(job.phase, "Completed");
    assert!(job.session_kept);
    assert_eq!(env.vms(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_and_recover_can_run_on_a_spawned_task() {
    // The desktop shell spawns `recover` and blocks on `shutdown`.
    fn spawnable<T: std::future::Future + Send + 'static>(_: &T) {}
    let env = env(fast()).await;
    let manager = env.manager.clone();
    let recover = async move { manager.recover().await };
    spawnable(&recover);
    tokio::spawn(recover).await.unwrap();
    let manager = env.manager.clone();
    let shutdown = async move { manager.shutdown(Duration::from_secs(1)).await };
    spawnable(&shutdown);
    tokio::spawn(shutdown).await.unwrap();
}
