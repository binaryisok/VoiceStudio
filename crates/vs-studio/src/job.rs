//! The job record, its progress bookkeeping and the `@@VS` markers that the
//! remote scripts print to report progress.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::names::safe_filename;

/// A line starting a progress event in the VM's output.
pub const MARKER: &str = "@@VS ";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Provisioning,
    Uploading,
    Running,
    Downloading,
    Stopping,
    Completed,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Pending,
    Running,
    Done,
    Failed,
    Skipped,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StepState {
    pub id: String,
    pub label: String,
    pub status: StepStatus,
    pub progress: f64,
    pub seconds: Option<f64>,
}

impl StepState {
    pub fn new(id: &str, label: &str, status: StepStatus) -> Self {
        Self { id: id.to_owned(), label: label.to_owned(), status, progress: 0.0, seconds: None }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Artifact {
    pub name: String,
    pub kind: String,
    /// Where the file lives on the VM.
    pub remote: String,
    pub size: u64,
    pub primary: bool,
    /// Local path once downloaded.
    pub path: Option<String>,
    pub downloaded: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Job {
    pub id: String,
    pub name: String,
    pub framework: String,
    pub task: String,
    pub gpu: String,
    pub high_mem: bool,
    pub keep_session: bool,
    pub params: Map<String, Value>,
    /// Input key -> local file path.
    pub inputs: BTreeMap<String, Option<String>>,
    pub steps: Vec<StepState>,
    pub state: JobState,
    pub phase: String,
    pub error: Option<String>,
    pub session: Option<String>,
    pub colab_url: Option<String>,
    /// The job finished but its Colab VM is still allocated: kept on request,
    /// kept so an undownloaded model is not lost, or its release failed.
    #[serde(default)]
    pub session_kept: bool,
    pub gpu_info: Option<Value>,
    pub artifacts: Vec<Artifact>,
    pub created_at: f64,
    pub started_at: Option<f64>,
    pub finished_at: Option<f64>,
    /// Total log lines so far (the in-memory tail is shorter).
    pub log_lines: usize,
    pub voice_slug: String,
    /// 0..=1, refreshed whenever the job changes.
    pub progress: f64,
}

impl Job {
    /// Overall progress: 5% for provisioning, 90% across the steps that run,
    /// 5% for downloading. Never 1.0 until the job has completed.
    pub fn compute_progress(&self) -> f64 {
        if self.state == JobState::Completed {
            return 1.0;
        }
        let active: Vec<&StepState> =
            self.steps.iter().filter(|step| step.status != StepStatus::Skipped).collect();
        if active.is_empty() {
            return 0.0;
        }
        let total: f64 = active
            .iter()
            .map(|step| match step.status {
                StepStatus::Done | StepStatus::Failed => 1.0,
                _ => step.progress,
            })
            .sum();
        (0.05 + 0.9 * total / active.len() as f64).min(0.99)
    }

    pub fn refresh_progress(&mut self) {
        self.progress = (self.compute_progress() * 10_000.0).round() / 10_000.0;
    }

    /// The downloaded model of a finished training job, if the file is still there.
    pub fn primary_model(&self) -> Option<&Artifact> {
        self.artifacts.iter().find(|artifact| {
            artifact.kind == "model"
                && artifact.path.as_deref().is_some_and(|path| Path::new(path).exists())
        })
    }

    /// Apply a marker from the VM. Returns whether the change is worth saving
    /// to disk (progress ticks are not).
    pub fn apply(&mut self, marker: Marker) -> bool {
        match marker {
            Marker::Step { id, status, seconds } => {
                let Some(step) = self.steps.iter_mut().find(|step| step.id == id) else {
                    return false;
                };
                if let Some(status) = status {
                    step.status = status;
                    if status == StepStatus::Done {
                        step.progress = 1.0;
                    }
                    if status == StepStatus::Running {
                        self.phase = format!("{}…", step.label);
                    }
                }
                if seconds.is_some() {
                    step.seconds = seconds;
                }
                true
            }
            Marker::Progress { id, value } => {
                if let Some(step) = self.steps.iter_mut().find(|step| step.id == id) {
                    step.progress = value.clamp(0.0, 1.0);
                }
                false
            }
            Marker::Artifact(artifact) => {
                self.artifacts.push(artifact);
                true
            }
            Marker::Gpu(info) => {
                self.gpu_info = Some(info);
                true
            }
        }
    }
}

/// One parsed `@@VS` event.
#[derive(Clone, Debug, PartialEq)]
pub enum Marker {
    Step { id: String, status: Option<StepStatus>, seconds: Option<f64> },
    Progress { id: String, value: f64 },
    Artifact(Artifact),
    Gpu(Value),
}

/// The marker payload in a line of VM output, if the line carries one.
pub fn marker_payload(line: &str) -> Option<&str> {
    line.find(MARKER).map(|at| &line[at + MARKER.len()..])
}

/// Parse the JSON after `@@VS `. Unknown or malformed events give `None`.
pub fn parse_marker(payload: &str) -> Option<Marker> {
    let event: Value = serde_json::from_str(payload.trim()).ok()?;
    let text = |key: &str| event.get(key).and_then(Value::as_str).map(str::to_owned);
    match event.get("type").and_then(Value::as_str)? {
        "step" => Some(Marker::Step {
            id: text("id")?,
            status: event
                .get("status")
                .and_then(|status| serde_json::from_value::<StepStatus>(status.clone()).ok()),
            seconds: event.get("seconds").and_then(Value::as_f64),
        }),
        "progress" => Some(Marker::Progress {
            id: text("id")?,
            value: event.get("value").and_then(Value::as_f64)?,
        }),
        "artifact" => {
            let remote = text("remote")?;
            Some(Marker::Artifact(Artifact {
                name: safe_filename(&text("name").unwrap_or_else(|| "output".into()), "output"),
                kind: text("kind").unwrap_or_else(|| "file".into()),
                remote,
                size: event.get("size").and_then(Value::as_u64).unwrap_or(0),
                primary: event.get("primary").and_then(Value::as_bool).unwrap_or(false),
                path: None,
                downloaded: false,
            }))
        }
        "info" => event.get("gpu").cloned().map(Marker::Gpu),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn job(steps: Vec<StepState>) -> Job {
        Job {
            id: "abc".into(),
            name: "Voice".into(),
            framework: "f5_tts".into(),
            task: "train".into(),
            gpu: "T4".into(),
            high_mem: false,
            keep_session: false,
            params: Map::new(),
            inputs: BTreeMap::new(),
            steps,
            state: JobState::Running,
            phase: String::new(),
            error: None,
            session: None,
            colab_url: None,
            session_kept: false,
            gpu_info: None,
            artifacts: Vec::new(),
            created_at: 0.0,
            started_at: None,
            finished_at: None,
            log_lines: 0,
            voice_slug: "voice".into(),
            progress: 0.0,
        }
    }

    fn steps() -> Vec<StepState> {
        vec![
            StepState::new("a", "Step A", StepStatus::Pending),
            StepState::new("b", "Step B", StepStatus::Pending),
            StepState::new("c", "Step C", StepStatus::Skipped),
        ]
    }

    #[test]
    fn progress_ignores_skipped_steps_and_reserves_the_edges() {
        let mut job = job(steps());
        assert!((job.compute_progress() - 0.05).abs() < 1e-9);
        job.steps[0].status = StepStatus::Done;
        assert!((job.compute_progress() - (0.05 + 0.9 * 0.5)).abs() < 1e-9);
        job.steps[1].status = StepStatus::Done;
        assert!((job.compute_progress() - 0.95).abs() < 1e-9);
        job.refresh_progress();
        assert!(job.progress < 1.0);
        job.state = JobState::Completed;
        assert_eq!(job.compute_progress(), 1.0);
    }

    #[test]
    fn markers_update_steps_artifacts_and_gpu() {
        let mut job = job(steps());
        let marker = parse_marker(r#"{"type":"step","id":"a","status":"running"}"#).unwrap();
        assert!(job.apply(marker));
        assert_eq!(job.steps[0].status, StepStatus::Running);
        assert_eq!(job.phase, "Step A…");

        let marker = parse_marker(r#"{"type":"progress","id":"a","value":1.7}"#).unwrap();
        assert!(!job.apply(marker), "progress ticks are not persisted");
        assert_eq!(job.steps[0].progress, 1.0);

        let marker =
            parse_marker(r#"{"type":"step","id":"a","status":"done","seconds":12.5}"#).unwrap();
        job.apply(marker);
        assert_eq!(job.steps[0].status, StepStatus::Done);
        assert_eq!(job.steps[0].seconds, Some(12.5));

        let marker = parse_marker(
            r#"{"type":"artifact","remote":"/content/o/m.zip","name":"../m.zip","kind":"model","size":7,"primary":true}"#,
        )
        .unwrap();
        job.apply(marker);
        assert_eq!(job.artifacts[0].name, "m.zip");
        assert!(job.artifacts[0].primary);
        assert!(!job.artifacts[0].downloaded);

        let marker = parse_marker(r#"{"type":"info","gpu":{"name":"T4"}}"#).unwrap();
        job.apply(marker);
        assert_eq!(job.gpu_info, Some(json!({"name": "T4"})));

        // Unknown step ids are ignored.
        let marker = parse_marker(r#"{"type":"step","id":"zzz","status":"done"}"#).unwrap();
        assert!(!job.apply(marker));
    }

    #[test]
    fn bad_markers_are_ignored() {
        for payload in ["", "not json", "{}", r#"{"type":"step"}"#, r#"{"type":"nope"}"#] {
            assert!(parse_marker(payload).is_none(), "{payload}");
        }
        assert_eq!(marker_payload("[12:00] @@VS {\"type\":\"x\"}"), Some("{\"type\":\"x\"}"));
        assert_eq!(marker_payload("plain output"), None);
    }

    #[test]
    fn serializes_in_camel_case_and_round_trips() {
        let job = job(steps());
        let value = serde_json::to_value(&job).unwrap();
        assert_eq!(value["state"], "running");
        assert_eq!(value["voiceSlug"], "voice");
        assert_eq!(value["steps"][2]["status"], "skipped");
        assert_eq!(serde_json::from_value::<Job>(value).unwrap(), job);
    }
}
