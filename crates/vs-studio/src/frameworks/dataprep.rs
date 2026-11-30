//! Optional dataset-preparation and quality steps shared by the training
//! tasks. Their Colab side lives in `remote/dataprep.py`.

use serde_json::json;

use super::{Param, ParamKind, Step};

pub(super) const SCRIPT: &str = "dataprep.py";

pub(super) const WHISPER_MODELS: &[&str] = &["large-v3-turbo", "large-v3", "medium", "small"];
pub(super) const LANGUAGES: &[&str] =
    &["auto", "en", "zh", "hi", "es", "fr", "de", "ja", "ko", "pt", "ru", "it"];

pub(super) fn denoise() -> Step {
    Step::new(
        "denoise",
        "Denoise",
        "Reduce steady background noise (hiss, hum, fans) with spectral gating.",
    )
    .optional(false)
}

pub(super) fn slice_silence() -> Step {
    Step::new(
        "slice_silence",
        "Slice on silence",
        "Cut the recording into clips at pauses, dropping long silences.",
    )
    .optional(false)
}

/// Runs after packaging and never fails the job: the model is kept even if
/// scoring breaks.
pub(super) fn quality_report(description: &'static str) -> Step {
    Step::new("quality_report", "Quality report", description).optional(false)
}

pub(super) fn denoise_params() -> Vec<Param> {
    vec![Param::new("denoise_strength", "Denoise strength", ParamKind::Float, json!(0.8))
        .range(0.1, 1.0)
        .step(0.05)
        .advanced()
        .help("Share of the estimated noise to remove. Lower keeps more of the voice's texture.")]
}

pub(super) fn slicing_params() -> Vec<Param> {
    vec![
        Param::new(
            "silence_threshold_db",
            "Silence threshold (dBFS)",
            ParamKind::Float,
            json!(-40.0),
        )
        .range(-80.0, -10.0)
        .step(1.0)
        .advanced()
        .help("Quieter than this counts as silence when slicing."),
        Param::new("min_silence_seconds", "Min pause to cut (s)", ParamKind::Float, json!(0.3))
            .range(0.05, 3.0)
            .step(0.05)
            .advanced(),
    ]
}

pub(super) fn clip_length_params() -> Vec<Param> {
    vec![
        Param::new("min_clip_seconds", "Min clip length (s)", ParamKind::Float, json!(2.0))
            .range(0.5, 10.0)
            .advanced(),
        Param::new("max_clip_seconds", "Max clip length (s)", ParamKind::Float, json!(15.0))
            .range(3.0, 30.0)
            .advanced(),
    ]
}

pub(super) fn whisper_params(language_help: &'static str) -> Vec<Param> {
    vec![
        Param::new("language", "Transcription language", ParamKind::Select, json!("auto"))
            .options(LANGUAGES)
            .help(language_help),
        Param::new("whisper_model", "Whisper model", ParamKind::Select, json!("large-v3-turbo"))
            .options(WHISPER_MODELS)
            .advanced(),
    ]
}
