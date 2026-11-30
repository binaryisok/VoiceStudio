//! XTTS-v2 (Coqui, maintained as `idiap/coqui-ai-TTS`): multilingual
//! zero-shot cloning from a few seconds of audio, or a fine-tuned voice.

use serde_json::json;

use super::{Framework, Input, InputKind, Param, ParamKind, Step, Task};

/// Languages XTTS-v2 was trained on.
pub(super) const LANGUAGES: &[&str] = &[
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "hu", "ko",
    "ja", "hi",
];

fn language() -> Param {
    Param::new("language", "Language", ParamKind::Select, json!("en")).options(LANGUAGES)
}

fn train() -> Task {
    Task {
        id: "train",
        label: "Fine-tune voice",
        description: "Fine-tune the XTTS-v2 GPT on your recordings for closer likeness than zero-shot. Best with 5-30 min of clean speech.",
        scripts: &["xtts_common.py", "xtts_train.py"],
        recommended_gpu: "T4",
        eta: "~30-60 min on T4 for 10 epochs",
        inputs: vec![Input::new(
            "audio",
            "Training audio",
            InputKind::Audio,
            "One or more minutes of a single speaker (WAV, MP3, M4A, FLAC).",
        )],
        steps: vec![
            Step::new("setup", "Install Coqui TTS", "Install coqui-tts and faster-whisper."),
            Step::new(
                "isolate_vocals",
                "Isolate vocals (Demucs)",
                "Strip music and background noise before training.",
            )
            .optional(false),
            Step::new("normalize", "Normalize audio", "22.05 kHz mono, loudness-normalized."),
            Step::new(
                "transcribe",
                "Slice & transcribe",
                "Whisper + VAD cut the audio into short clips with text.",
            ),
            Step::new("train", "Fine-tune", "Fine-tune the GPT part of XTTS-v2."),
            Step::new("sample", "Render test sample", "Speak a sentence with the new voice.")
                .optional(true),
            Step::new(
                "package",
                "Package model",
                "Zip weights, config, vocab and a reference clip for download.",
            ),
        ],
        params: vec![
            Param::new("epochs", "Epochs", ParamKind::Int, json!(10))
                .range(1.0, 200.0)
                .help("~10 for 10-20 min of audio. Too many epochs overfit."),
            Param::new("batch_size", "Batch size", ParamKind::Int, json!(2))
                .range(1.0, 8.0)
                .help("2 fits a 16 GB T4."),
            Param::new("grad_accum", "Gradient accumulation", ParamKind::Int, json!(1))
                .range(1.0, 64.0)
                .advanced(),
            Param::new("learning_rate", "Learning rate", ParamKind::Float, json!(5e-6))
                .range(1e-7, 1e-4)
                .step(1e-7)
                .advanced(),
            language().help("Language of the recording."),
            Param::new("whisper_model", "Whisper model", ParamKind::Select, json!("large-v3-turbo"))
                .options(&["large-v3-turbo", "large-v3", "medium", "small"])
                .advanced(),
            Param::new("min_clip_seconds", "Min clip length (s)", ParamKind::Float, json!(1.0))
                .range(0.5, 5.0)
                .advanced(),
            Param::new("max_clip_seconds", "Max clip length (s)", ParamKind::Float, json!(11.0))
                .range(3.0, 11.5)
                .advanced()
                .help("XTTS training drops clips longer than ~11.6 s."),
            Param::new(
                "sample_text",
                "Test sentence",
                ParamKind::Textarea,
                json!("Hello! This is my cloned voice, generated with VoiceStudio."),
            ),
        ],
    }
}

fn infer() -> Task {
    Task {
        id: "infer",
        label: "Text to speech",
        description:
            "Speak any text in a fine-tuned voice, or zero-shot from a 6-30 s reference clip.",
        scripts: &["xtts_common.py", "xtts_infer.py"],
        recommended_gpu: "T4",
        eta: "~4-7 min including setup",
        inputs: vec![
            Input::new(
                "voice",
                "Trained voice",
                InputKind::Voice,
                "A fine-tuned XTTS-v2 voice. Leave empty for zero-shot cloning.",
            )
            .optional(),
            Input::new(
                "ref_audio",
                "Reference clip",
                InputKind::Audio,
                "6-30 s of the target speaker. Required for zero-shot.",
            )
            .optional(),
        ],
        steps: vec![
            Step::new("setup", "Install Coqui TTS", ""),
            Step::new("synthesize", "Synthesize speech", ""),
        ],
        params: vec![
            Param::new(
                "text",
                "Text to speak",
                ParamKind::Textarea,
                json!("Once upon a time, in a digital kingdom, there lived a little robot."),
            ),
            language(),
            Param::new("temperature", "Temperature", ParamKind::Float, json!(0.75))
                .range(0.05, 1.5)
                .step(0.05)
                .help("Lower is steadier, higher is more expressive."),
            Param::new("speed", "Speed", ParamKind::Float, json!(1.0)).range(0.5, 2.0).step(0.05),
            Param::new("repetition_penalty", "Repetition penalty", ParamKind::Float, json!(10.0))
                .range(1.0, 20.0)
                .step(0.5)
                .advanced(),
            Param::new("top_p", "Top-p", ParamKind::Float, json!(0.85))
                .range(0.05, 1.0)
                .step(0.05)
                .advanced(),
            Param::new("split_sentences", "Split long text", ParamKind::Bool, json!(true))
                .advanced()
                .help("XTTS handles about 250 characters at a time."),
        ],
    }
}

pub(super) fn definition() -> Framework {
    Framework {
        id: "xtts_v2",
        name: "XTTS-v2",
        category: "Multilingual voice cloning TTS",
        description: "Clone a voice in 17 languages from a 6 s clip, or fine-tune on your recordings. Weights use the Coqui Public Model License (non-commercial).",
        homepage: "https://github.com/idiap/coqui-ai-TTS",
        tasks: vec![train(), infer()],
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Map};

    use super::*;

    #[test]
    fn languages_match_the_whisper_mapping() {
        let common = crate::remote::source("xtts_common.py").unwrap();
        assert!(common.contains("\"zh-cn\": \"zh\""));
        assert_eq!(LANGUAGES.len(), 17);
    }

    #[test]
    fn schema_limits() {
        let framework = definition();
        let params = |value: serde_json::Value| value.as_object().cloned().unwrap();
        assert!(framework.normalize("train", None, &params(json!({"batch_size": 9}))).is_err());
        assert!(framework
            .normalize("train", None, &params(json!({"max_clip_seconds": 12})))
            .is_err());
        assert!(framework.normalize("infer", None, &params(json!({"language": "xx"}))).is_err());
        let plan = framework.normalize("train", None, &Map::new()).unwrap();
        assert!(plan.steps.contains(&"sample".to_owned()));
        assert!(!plan.steps.contains(&"isolate_vocals".to_owned()));
        assert_eq!(plan.params["learning_rate"], json!(5e-6));
    }
}
