//! IPC commands. Names are `snake_case`; arguments and results are camelCase
//! JSON. A failed command rejects with `{ code, message, status? }`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tauri::{AppHandle, State};
use tauri_plugin_opener::OpenerExt;
use vs_engine::auth::{GoogleUser, LOGIN_TIMEOUT};
use vs_engine::colab::{quota, Quota};
use vs_engine::engine::{AccountInfo, ConnectionStatus};
use vs_engine::settings::{Settings, SettingsPatch};
use vs_engine::Error;
use vs_studio::frameworks::{self, Framework, GPU_CHOICES};
use vs_studio::manager::AUDIO_EXTENSIONS;
use vs_studio::{CreateJob, InputSource, Job, LogChunk};

use crate::dialogs;
use crate::state::{AppState, CmdResult};

const VOICE_EXTENSIONS: &[&str] = &["zip"];
/// Largest artifact the webview may read into memory (for audio playback).
const MAX_PLAYBACK_BYTES: u64 = 256 * 1024 * 1024;

// ------------------------------------------------------------------- app

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AppInfo {
    pub version: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
    pub data_dir: String,
}

#[tauri::command]
pub fn app_info(state: State<'_, AppState>) -> AppInfo {
    AppInfo {
        version: vs_engine::VERSION,
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        data_dir: state.engine.paths.data_dir.to_string_lossy().into_owned(),
    }
}

#[derive(Serialize)]
pub struct FrameworksView {
    pub frameworks: &'static [Framework],
    pub gpus: &'static [&'static str],
}

/// Everything the forms are rendered from.
#[tauri::command]
pub fn frameworks_get() -> FrameworksView {
    FrameworksView { frameworks: frameworks::all(), gpus: GPU_CHOICES }
}

/// Open an `https://` link in the user's browser. Nothing else is allowed
/// out of the webview.
pub fn open_external(app: &AppHandle, state: &AppState, url: &str) -> vs_engine::Result<()> {
    check_external_url(url)?;
    if let Some(log) = &state.open_log {
        use std::io::Write as _;
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(log)?;
        writeln!(file, "{url}")?;
        return Ok(());
    }
    app.opener()
        .open_url(url, None::<&str>)
        .map_err(|error| Error::internal(format!("Could not open the browser: {error}")))
}

/// Only `https://` leaves the app (plain `http://` to loopback is allowed in
/// development builds, for the mock Google server).
pub fn check_external_url(url: &str) -> vs_engine::Result<()> {
    let parsed = url::Url::parse(url).map_err(|_| Error::invalid("That is not a valid link."))?;
    let loopback = matches!(parsed.host_str(), Some("127.0.0.1" | "localhost"));
    let allowed = parsed.scheme() == "https"
        || (cfg!(debug_assertions) && loopback && parsed.scheme() == "http");
    if allowed {
        Ok(())
    } else {
        Err(Error::invalid("Only https:// links can be opened."))
    }
}

#[tauri::command]
pub fn open_url(app: AppHandle, state: State<'_, AppState>, url: String) -> CmdResult<()> {
    open_external(&app, &state, &url).map_err(Into::into)
}

// ---------------------------------------------------------------- google

#[tauri::command]
pub async fn auth_status(state: State<'_, AppState>) -> CmdResult<ConnectionStatus> {
    Ok(state.engine.status().await)
}

/// Sign in with the loopback flow: opens Google's consent page in the
/// browser and resolves once the redirect comes back (or fails, times out,
/// or is cancelled with `auth_cancel`).
#[tauri::command]
pub async fn auth_connect(app: AppHandle, state: State<'_, AppState>) -> CmdResult<GoogleUser> {
    let engine = state.engine.clone();
    let login = engine.auth.begin_loopback(None).await?;
    open_external(&app, &state, &login.auth_url)?;
    let task = tokio::spawn(async move {
        let user = engine.auth.finish_loopback(login, LOGIN_TIMEOUT).await?;
        engine.resume().await;
        Ok::<_, Error>(user)
    });
    state.set_login(Some(task.abort_handle()));
    match task.await {
        Ok(result) => result.map_err(Into::into),
        Err(error) if error.is_cancelled() => Err(Error::Cancelled.into()),
        Err(error) => Err(Error::internal(error.to_string()).into()),
    }
}

#[tauri::command]
pub fn auth_cancel(state: State<'_, AppState>) {
    state.set_login(None);
}

/// Forget the Google connection (releasing any runtime this app holds).
#[tauri::command]
pub async fn auth_disconnect(state: State<'_, AppState>) -> CmdResult<()> {
    state.engine.disconnect().await.map_err(Into::into)
}

#[tauri::command]
pub async fn account_get(state: State<'_, AppState>) -> CmdResult<AccountInfo> {
    state.engine.account().await.map_err(Into::into)
}

/// Compute-unit balance, burn rate and free-time estimate.
#[tauri::command]
pub async fn quota_get(state: State<'_, AppState>) -> CmdResult<Quota> {
    quota::fetch(&state.engine.colab).await.map_err(Into::into)
}

// -------------------------------------------------------------- settings

#[tauri::command]
pub fn settings_get(state: State<'_, AppState>) -> Settings {
    state.engine.settings.get()
}

/// Async so it runs inside the runtime (keep-alive tasks are started).
#[tauri::command]
pub async fn settings_update(
    state: State<'_, AppState>,
    patch: SettingsPatch,
) -> CmdResult<Settings> {
    state.engine.update_settings(patch).map_err(Into::into)
}

// ------------------------------------------------------------------ jobs

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputRef {
    /// A file picked with `pick_file`.
    pub upload_id: Option<String>,
    /// A trained voice (the id of its training job).
    pub voice_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobRequest {
    pub framework: String,
    pub task: String,
    #[serde(default)]
    pub name: Option<String>,
    pub gpu: String,
    #[serde(default)]
    pub high_mem: bool,
    #[serde(default)]
    pub keep_session: bool,
    #[serde(default)]
    pub steps: Option<Vec<String>>,
    #[serde(default)]
    pub params: Map<String, Value>,
    #[serde(default)]
    pub inputs: BTreeMap<String, InputRef>,
}

/// Turn the webview's references into local files and voices. An empty
/// reference means "not provided".
pub fn resolve_inputs(
    state: &AppState,
    inputs: BTreeMap<String, InputRef>,
) -> vs_engine::Result<BTreeMap<String, InputSource>> {
    let mut resolved = BTreeMap::new();
    for (key, reference) in inputs {
        match (reference.upload_id, reference.voice_id) {
            (Some(id), None) => {
                let upload = state.upload(&id).ok_or_else(|| {
                    Error::invalid("That file is no longer available. Choose it again.")
                })?;
                resolved.insert(key, InputSource::File(upload.path));
            }
            (None, Some(voice)) => {
                resolved.insert(key, InputSource::Voice(voice));
            }
            (None, None) => {}
            (Some(_), Some(_)) => {
                return Err(Error::invalid(format!(
                    "Choose either a file or a voice for '{key}'."
                )));
            }
        }
    }
    Ok(resolved)
}

#[tauri::command]
pub fn jobs_list(state: State<'_, AppState>) -> Vec<Job> {
    state.jobs.list()
}

#[tauri::command]
pub fn job_get(state: State<'_, AppState>, id: String) -> CmdResult<Job> {
    state.jobs.get(&id).map_err(Into::into)
}

#[tauri::command]
pub fn job_logs(state: State<'_, AppState>, id: String, since: usize) -> CmdResult<LogChunk> {
    state.jobs.logs(&id, since).map_err(Into::into)
}

/// Async so the job's task starts inside the runtime.
#[tauri::command]
pub async fn job_create(state: State<'_, AppState>, request: JobRequest) -> CmdResult<Job> {
    let inputs = resolve_inputs(&state, request.inputs)?;
    let job = state.jobs.create(CreateJob {
        framework: request.framework,
        task: request.task,
        name: request.name.unwrap_or_default(),
        gpu: request.gpu,
        high_mem: request.high_mem,
        keep_session: request.keep_session,
        steps: request.steps,
        params: request.params,
        inputs,
    })?;
    Ok(job)
}

#[tauri::command]
pub fn job_cancel(state: State<'_, AppState>, id: String) -> CmdResult<Job> {
    state.jobs.cancel(&id).map_err(Into::into)
}

/// Fetch the files a failed job could not download from its kept Colab VM.
/// Async so the job's task starts inside the runtime.
#[tauri::command]
pub async fn job_retry_downloads(state: State<'_, AppState>, id: String) -> CmdResult<Job> {
    state.jobs.retry_downloads(&id).map_err(Into::into)
}

#[tauri::command]
pub fn job_delete(state: State<'_, AppState>, id: String) -> CmdResult<()> {
    state.jobs.delete(&id).map_err(Into::into)
}

/// Finished training jobs whose model is on disk.
#[tauri::command]
pub fn voices_list(state: State<'_, AppState>, framework: Option<String>) -> Vec<Job> {
    state.jobs.voices(framework.as_deref())
}

// ----------------------------------------------------------------- files

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PickedFile {
    pub id: String,
    pub name: String,
    pub size: u64,
}

/// Ask the user for an input file (`audio` or `voice`). The webview gets an
/// id, never the path. `null` when the dialog is cancelled.
#[tauri::command]
pub async fn pick_file(
    app: AppHandle,
    state: State<'_, AppState>,
    kind: String,
) -> CmdResult<Option<PickedFile>> {
    let (label, extensions): (&str, &[&str]) = match kind.as_str() {
        "audio" => ("Audio", AUDIO_EXTENSIONS),
        "voice" => ("Voice model", VOICE_EXTENSIONS),
        _ => return Err(Error::invalid("Unknown file kind.").into()),
    };
    let Some(path) = dialogs::pick_file(&app, label, extensions).await? else {
        return Ok(None);
    };
    let size = tokio::fs::metadata(&path).await.map_err(Error::from)?.len();
    let name = path
        .file_name()
        .map_or_else(|| "file".to_owned(), |name| name.to_string_lossy().into_owned());
    let id = state.add_upload(name.clone(), path);
    Ok(Some(PickedFile { id, name, size }))
}

/// Copy a downloaded artifact to a place the user picks. Returns the new
/// path, or `null` when the dialog is cancelled.
#[tauri::command]
pub async fn artifact_export(
    app: AppHandle,
    state: State<'_, AppState>,
    job_id: String,
    name: String,
) -> CmdResult<Option<String>> {
    let source = state.jobs.artifact_path(&job_id, &name)?;
    let Some(destination) = dialogs::save_path(&app, &name).await? else {
        return Ok(None);
    };
    tokio::fs::copy(&source, &destination).await.map_err(Error::from)?;
    Ok(Some(destination.to_string_lossy().into_owned()))
}

/// Show a downloaded artifact in the system file manager.
#[tauri::command]
pub fn artifact_reveal(
    app: AppHandle,
    state: State<'_, AppState>,
    job_id: String,
    name: String,
) -> CmdResult<()> {
    let path = state.jobs.artifact_path(&job_id, &name)?;
    app.opener()
        .reveal_item_in_dir(&path)
        .map_err(|error| Error::internal(error.to_string()).into())
}

/// The bytes of a downloaded artifact, for playing audio in the webview.
#[tauri::command]
pub async fn artifact_bytes(
    state: State<'_, AppState>,
    job_id: String,
    name: String,
) -> CmdResult<tauri::ipc::Response> {
    let path = state.jobs.artifact_path(&job_id, &name)?;
    let size = tokio::fs::metadata(&path).await.map_err(Error::from)?.len();
    if size > MAX_PLAYBACK_BYTES {
        return Err(
            Error::invalid("That file is too large to play here. Export it instead.").into()
        );
    }
    let bytes = tokio::fs::read(&path).await.map_err(Error::from)?;
    Ok(tauri::ipc::Response::new(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::testing::state;

    #[test]
    fn only_https_leaves_the_app() {
        assert!(check_external_url("https://colab.research.google.com/").is_ok());
        assert!(check_external_url("https://accounts.google.com/o/oauth2/v2/auth?x=1").is_ok());
        for refused in [
            "http://example.com/",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "ms-settings:privacy",
            "not a url",
        ] {
            assert!(check_external_url(refused).is_err(), "{refused}");
        }
        // The loopback exception exists only in development builds.
        assert_eq!(check_external_url("http://127.0.0.1:9/auth").is_ok(), cfg!(debug_assertions));
    }

    fn reference(upload: Option<&str>, voice: Option<&str>) -> InputRef {
        InputRef { upload_id: upload.map(str::to_owned), voice_id: voice.map(str::to_owned) }
    }

    #[test]
    fn inputs_resolve_to_picked_files_and_voices() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let path = dir.path().join("take.wav");
        let id = state.add_upload("take.wav".into(), path.clone());

        let resolved = resolve_inputs(
            &state,
            BTreeMap::from([
                ("audio".to_owned(), reference(Some(&id), None)),
                ("voice".to_owned(), reference(None, Some("job1"))),
                ("skipped".to_owned(), reference(None, None)),
            ]),
        )
        .unwrap();
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved["audio"], InputSource::File(path));
        assert_eq!(resolved["voice"], InputSource::Voice("job1".into()));
    }

    #[test]
    fn inputs_reject_unknown_ids_and_ambiguous_references() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        // An id the dialog never issued is refused, so a path cannot be smuggled in.
        for upload in ["nope", "/etc/passwd", "C:\\Windows\\win.ini"] {
            let error = resolve_inputs(
                &state,
                BTreeMap::from([("audio".to_owned(), reference(Some(upload), None))]),
            )
            .unwrap_err();
            assert!(error.to_string().contains("no longer available"), "{upload}");
        }
        let id = state.add_upload("a.wav".into(), dir.path().join("a.wav"));
        let both = resolve_inputs(
            &state,
            BTreeMap::from([("voice".to_owned(), reference(Some(&id), Some("job")))]),
        );
        assert!(both.is_err());
    }

    #[test]
    fn job_requests_deserialize_from_the_ui_shape() {
        let request: JobRequest = serde_json::from_value(serde_json::json!({
            "framework": "f5_tts",
            "task": "train",
            "gpu": "A100",
            "steps": ["isolate_vocals"],
            "params": {"epochs": 20},
            "inputs": {"audio": {"uploadId": "abc"}, "voice": {"voiceId": "j1"}},
        }))
        .unwrap();
        assert!(!request.high_mem && !request.keep_session);
        assert_eq!(request.inputs["audio"].upload_id.as_deref(), Some("abc"));
        assert_eq!(request.inputs["voice"].voice_id.as_deref(), Some("j1"));
        assert_eq!(request.params["epochs"], 20);
    }

    #[test]
    fn the_framework_view_serializes_for_the_forms() {
        let value = serde_json::to_value(frameworks_get()).unwrap();
        assert_eq!(value["frameworks"][0]["id"], "f5_tts");
        assert_eq!(value["gpus"][0], "T4");
    }
}
