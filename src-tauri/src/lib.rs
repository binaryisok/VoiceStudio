//! The VoiceStudio desktop shell.
//!
//! A thin adapter between the webview and `vs-studio`: IPC commands, native
//! dialogs and window setup. The logic lives in `crates/` so it is tested
//! without a window. No server is started and no port is opened (apart from
//! the one-shot loopback listener of the Google sign-in).

mod commands;
mod dialogs;
mod state;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tauri::{Emitter, Manager, RunEvent};
use vs_engine::config::Endpoints;
use vs_engine::paths::AppPaths;
use vs_engine::{Engine, EngineOptions};
use vs_studio::{ColabRunner, EventSink, JobEvent, JobManager};

use crate::state::AppState;

/// The webview event job progress is pushed on.
const JOB_EVENT: &str = "job-event";

/// Development and test builds read `VS_*` overrides (mock Google, isolated
/// data folder, no keychain, logged instead of opened URLs). Release builds
/// ignore them.
fn dev_env(name: &str) -> Option<String> {
    if cfg!(debug_assertions) {
        std::env::var(name).ok().filter(|value| !value.is_empty())
    } else {
        None
    }
}

fn build_state(app: &tauri::AppHandle) -> Result<AppState, Box<dyn std::error::Error>> {
    let paths = match dev_env("VS_DATA_DIR") {
        Some(root) => AppPaths::under(Path::new(&root)),
        None => AppPaths {
            data_dir: app.path().app_data_dir()?,
            config_dir: app.path().app_config_dir()?,
            cache_dir: app.path().app_cache_dir()?,
        },
    };
    let endpoints = if cfg!(debug_assertions) {
        Endpoints::default().with_overrides(dev_env)
    } else {
        Endpoints::default()
    };
    let engine = Arc::new(Engine::new(EngineOptions {
        paths,
        endpoints,
        use_keychain: dev_env("VS_NO_KEYCHAIN").is_none(),
        oauth_client: None,
        sessions_file: None,
    })?);

    let handle = app.clone();
    let events: EventSink = Arc::new(move |event: JobEvent| {
        if let Err(error) = handle.emit(JOB_EVENT, &event) {
            log::debug!("Could not deliver a job event: {error}");
        }
    });
    let jobs = JobManager::new(
        engine.paths.data_dir.join("jobs"),
        Arc::new(ColabRunner::new(engine.sessions.clone())),
        events,
    )?;
    Ok(AppState::new(engine, jobs, dev_env("VS_E2E_OPEN_LOG").map(PathBuf::from)))
}

fn log_plugin() -> tauri::plugin::TauriPlugin<tauri::Wry> {
    use tauri_plugin_log::{RotationStrategy, Target, TargetKind};
    tauri_plugin_log::Builder::new()
        .clear_targets()
        .target(Target::new(TargetKind::Stdout))
        .target(Target::new(TargetKind::LogDir { file_name: Some("voicestudio".into()) }))
        .level(log::LevelFilter::Info)
        // Chatty dependencies stay at warnings.
        .level_for("hyper", log::LevelFilter::Warn)
        .level_for("rustls", log::LevelFilter::Warn)
        .level_for("tungstenite", log::LevelFilter::Warn)
        .max_file_size(5 * 1024 * 1024)
        .rotation_strategy(RotationStrategy::KeepOne)
        .build()
}

/// Build and run the application.
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(log_plugin())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let state = build_state(app.handle())?;
            let engine = state.engine.clone();
            let jobs = state.jobs.clone();
            app.manage(state);
            log::info!("VoiceStudio {} started", vs_engine::VERSION);
            // Reconnect to runtimes that survived the last session, then release
            // the VMs of jobs that the last session left unfinished.
            tauri::async_runtime::spawn(async move {
                engine.resume().await;
                jobs.recover().await;
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::app_info,
            commands::frameworks_get,
            commands::open_url,
            commands::auth_status,
            commands::auth_connect,
            commands::auth_cancel,
            commands::auth_disconnect,
            commands::account_get,
            commands::quota_get,
            commands::settings_get,
            commands::settings_update,
            commands::jobs_list,
            commands::job_get,
            commands::job_logs,
            commands::job_create,
            commands::job_cancel,
            commands::job_retry_downloads,
            commands::job_delete,
            commands::voices_list,
            commands::pick_file,
            commands::artifact_export,
            commands::artifact_reveal,
            commands::artifact_bytes,
        ])
        .build(tauri::generate_context!())
        .expect("VoiceStudio failed to start");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = handle.try_state::<AppState>() {
                state.shutdown();
            }
        }
    });
}
