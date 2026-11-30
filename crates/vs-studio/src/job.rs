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

/// Post-training quality scores from the optional `quality_report` step.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct QualityReport {
    /// Cosine similarity of speaker embeddings, generated audio vs. training clips (-1..=1).
    pub speaker_similarity: Option<f64>,
    /// Edit distance over reference length (0 = perfect, can exceed 1).
    pub error_rate: Option<f64>,
    /// `"word"` (WER) or `"character"` (CER, for scripts without spaces).
    pub error_unit: Option<String>,
    pub reference_text: Option<String>,
    pub transcript: Option<String>,
    pub speaker_model: Option<String>,
    pub asr_model: Option<String>,
    /// Training clips the speaker embedding was averaged over.
    pub reference_clips: u64,
    /// Metrics that could not be computed, and why.
    pub errors: Vec<String>,
}

const MAX_REPORT_TEXT: usize = 2_000;
const MAX_REPORT_ERRORS: usize = 8;

impl QualityReport {
    /// Read a report sent by the VM, keeping only sane values.
    fn from_marker(report: &Value) -> Self {
        let text = |key: &str| {
            report
                .get(key)
                .and_then(Value::as_str)
                .map(|t| t.chars().take(MAX_REPORT_TEXT).collect())
        };
        let number = |key: &str| report.get(key).and_then(Value::as_f64).filter(|n| n.is_finite());
        Self {
            speaker_similarity: number("speakerSimilarity").map(|n| n.clamp(-1.0, 1.0)),
            error_rate: number("errorRate").filter(|n| *n >= 0.0),
            error_unit: text("errorUnit").filter(|unit| unit == "word" || unit == "character"),
            reference_text: text("referenceText"),
            transcript: text("transcript"),
            speaker_model: text("speakerModel"),
            asr_model: text("asrModel"),
            reference_clips: report.get("referenceClips").and_then(Value::as_u64).unwrap_or(0),
            errors: report
                .get("errors")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .take(MAX_REPORT_ERRORS)
                .map(|e| e.chars().take(MAX_REPORT_TEXT).collect())
                .collect(),
        }
    }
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
    /// Set by the optional quality report step. Absent in older job files.
    #[serde(default)]
    pub quality: Option<QualityReport>,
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
            Marker::Quality(report) => {
                self.quality = Some(*report);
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
    Quality(Box<QualityReport>),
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
        "quality" => event
            .get("report")
            .filter(|report| report.is_object())
            .map(|report| Marker::Quality(Box::new(QualityReport::from_marker(report)))),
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
            quality: None,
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
    fn quality_marker_sets_a_sanitized_report() {
        let mut job = job(steps());
        let payload = json!({
            "type": "quality",
            "report": {
                "speakerSimilarity": 1.7,
                "errorRate": 0.125,
                "errorUnit": "word",
                "referenceText": "hello world",
                "transcript": "x".repeat(MAX_REPORT_TEXT + 50),
                "speakerModel": "speechbrain/spkrec-ecapa-voxceleb",
                "referenceClips": 8,
                "errors": ["a", 3, "b"],
                "extra": true,
            }
        });
        let marker = parse_marker(&payload.to_string()).unwrap();
        assert!(job.apply(marker), "reports are persisted");
        let report = job.quality.as_ref().unwrap();
        assert_eq!(report.speaker_similarity, Some(1.0));
        assert_eq!(report.error_rate, Some(0.125));
        assert_eq!(report.error_unit.as_deref(), Some("word"));
        assert_eq!(report.transcript.as_ref().unwrap().chars().count(), MAX_REPORT_TEXT);
        assert_eq!(report.asr_model, None);
        assert_eq!(report.reference_clips, 8);
        assert_eq!(report.errors, ["a", "b"]);

        let bad = r#"{"type":"quality","report":{"errorRate":-1,"errorUnit":"<b>","speakerSimilarity":"high"}}"#;
        job.apply(parse_marker(bad).unwrap());
        let report = job.quality.as_ref().unwrap();
        assert_eq!((report.error_rate, report.error_unit.as_deref()), (None, None));
        assert_eq!(report.speaker_similarity, None);

        assert!(parse_marker(r#"{"type":"quality"}"#).is_none());
        assert!(parse_marker(r#"{"type":"quality","report":[1]}"#).is_none());

        let value = serde_json::to_value(&job).unwrap();
        assert_eq!(value["quality"]["errors"], json!([]));
        assert!(value["quality"].get("speakerSimilarity").is_some());
    }

    #[test]
    fn job_files_without_a_quality_report_still_load() {
        let mut value = serde_json::to_value(job(steps())).unwrap();
        value.as_object_mut().unwrap().remove("quality");
        assert_eq!(serde_json::from_value::<Job>(value).unwrap().quality, None);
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
