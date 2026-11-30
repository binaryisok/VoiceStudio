//! Shared application state.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use tokio::task::AbortHandle;
use vs_engine::{Engine, ErrorPayload};
use vs_studio::JobManager;

/// How long app exit waits for running jobs to release their VMs.
const JOB_SHUTDOWN_GRACE: Duration = Duration::from_secs(30);

/// What a failed command returns to the webview: `{ code, message, status? }`.
pub type CmdResult<T> = Result<T, ErrorPayload>;

pub struct AppState {
    pub engine: Arc<Engine>,
    pub jobs: JobManager,
    /// Files the user picked in a native dialog, by the id the webview holds.
    /// The webview never supplies a path, so it cannot ask for arbitrary files.
    uploads: Mutex<HashMap<String, Upload>>,
    /// The Google sign-in in progress, if any.
    login: Mutex<Option<AbortHandle>>,
    /// Test builds only: write URLs here instead of opening a browser.
    pub open_log: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Upload {
    pub name: String,
    pub path: PathBuf,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl AppState {
    pub fn new(engine: Arc<Engine>, jobs: JobManager, open_log: Option<PathBuf>) -> Self {
        Self {
            engine,
            jobs,
            uploads: Mutex::new(HashMap::new()),
            login: Mutex::new(None),
            open_log,
        }
    }

    /// Remember a picked file and return the id the webview uses for it.
    pub fn add_upload(&self, name: String, path: PathBuf) -> String {
        let id = uuid::Uuid::new_v4().simple().to_string();
        lock(&self.uploads).insert(id.clone(), Upload { name, path });
        id
    }

    pub fn upload(&self, id: &str) -> Option<Upload> {
        lock(&self.uploads).get(id).cloned()
    }

    /// Track the sign-in task (a new sign-in replaces the previous one).
    pub fn set_login(&self, handle: Option<AbortHandle>) {
        if let Some(previous) = std::mem::replace(&mut *lock(&self.login), handle) {
            previous.abort();
        }
    }

    /// App exit: cancel running jobs so their Colab VMs are released (jobs
    /// that are downloading results get to finish), waiting at most
    /// `JOB_SHUTDOWN_GRACE`; then stop local background work. Jobs still
    /// unfinished are recovered on the next launch.
    pub fn shutdown(&self) {
        self.set_login(None);
        tauri::async_runtime::block_on(self.jobs.shutdown(JOB_SHUTDOWN_GRACE));
        self.engine.shutdown();
    }
}

/// Helpers shared by the shell's unit tests.
#[cfg(test)]
pub(crate) mod testing {
    use std::path::Path;
    use std::sync::Arc;

    use vs_engine::config::Endpoints;
    use vs_engine::paths::AppPaths;
    use vs_engine::{Engine, EngineOptions};
    use vs_studio::{ColabRunner, EventSink, JobManager};

    use super::AppState;

    /// An app state in a temp folder whose Google endpoints go nowhere.
    pub fn state(dir: &Path) -> AppState {
        let engine = Arc::new(
            Engine::new(EngineOptions {
                paths: AppPaths::under(dir),
                endpoints: Endpoints::single_host("http://127.0.0.1:9"),
                use_keychain: false,
                oauth_client: None,
                sessions_file: None,
            })
            .unwrap(),
        );
        let events: EventSink = Arc::new(|_| {});
        let jobs = JobManager::new(
            dir.join("data").join("jobs"),
            Arc::new(ColabRunner::new(engine.sessions.clone())),
            events,
        )
        .unwrap();
        AppState::new(engine, jobs, None)
    }
}

#[cfg(test)]
mod tests {
    use vs_engine::{Error, ErrorCode};

    use super::testing::state;
    use super::*;

    #[test]
    fn picked_files_are_looked_up_by_id() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let id = state.add_upload("take.wav".into(), dir.path().join("take.wav"));
        assert_eq!(state.upload(&id).unwrap().name, "take.wav");
        assert!(state.upload("../../etc/passwd").is_none());
        assert_ne!(id, state.add_upload("a".into(), dir.path().join("a")));
    }

    #[tokio::test]
    async fn engine_errors_cross_ipc_as_code_and_message() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let status = state.engine.status().await;
        assert_eq!(status.reason, Some("not_connected"));
        let payload = ErrorPayload::from(Error::NotConnected);
        assert_eq!(payload.code, ErrorCode::NotConnected);
        let json = serde_json::to_value(payload).unwrap();
        assert_eq!(json["code"], "not_connected");
        assert!(json.get("status").is_none());
    }
}
