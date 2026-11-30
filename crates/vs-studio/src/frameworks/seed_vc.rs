//! Seed-VC (`Plachtaa/seed-vc`): diffusion-transformer voice conversion.
//! Converts zero-shot from a short reference clip, or with a fine-tuned voice.

use serde_json::json;

use super::{Framework, Input, InputKind, Param, ParamKind, Step, Task};

/// Seed-VC has no release tags; this is the tested commit on `main`.
pub(super) const PINNED_COMMIT: &str = "51383efd921027683c89e5348211d93ff12ac2a8";

fn version() -> Param {
    Param::new(
        "seedvc_version",
        "Seed-VC git commit/branch",
        ParamKind::Select,
        json!(PINNED_COMMIT),
    )
    .options(&[PINNED_COMMIT, "main"])
    .advanced()
    .help("Pinned commit by default; 'main' tracks upstream and may change.")
}

fn mode() -> Param {
    Param::new("mode", "Model", ParamKind::Select, json!("speech"))
        .options(&["speech", "singing"])
        .help("speech: 22 kHz Whisper-small model. singing: 44 kHz pitch-conditioned model.")
}

fn train() -> Task {
    Task {
        id: "train",
        label: "Fine-tune voice",
        description: "Fine-tune Seed-VC on a speaker for closer likeness than zero-shot. Works with 1-30 min of speech or singing.",
        scripts: &["seed_vc_common.py", "seed_vc_train.py"],
        recommended_gpu: "T4",
        eta: "~20-40 min on T4 for 1000 steps",
        inputs: vec![Input::new(
            "audio",
            "Training audio",
            InputKind::Audio,
            "Single speaker or singer, as clean as possible.",
        )],
        steps: vec![
            Step::new("setup", "Install Seed-VC", "Clone Seed-VC and install its dependencies."),
            Step::new(
                "isolate_vocals",
                "Isolate vocals (Demucs)",
                "Remove music/background first.",
            )
            .optional(false),
            Step::new(
                "prepare_dataset",
                "Prepare dataset",
                "Mono WAV, loudness-normalized, cut into 10 s clips.",
            ),
            Step::new("train", "Fine-tune", "Fine-tune the diffusion transformer."),
            Step::new("package", "Package model", "Zip weights, config and a reference clip."),
        ],
        params: vec![
            mode(),
            Param::new("max_steps", "Training steps", ParamKind::Int, json!(1000))
                .range(50.0, 20_000.0)
                .help("~1000 steps is enough for most voices."),
            Param::new("batch_size", "Batch size", ParamKind::Int, json!(2)).range(1.0, 16.0),
            Param::new("save_every", "Checkpoint every N steps", ParamKind::Int, json!(500))
                .range(50.0, 20_000.0)
                .advanced(),
            Param::new("clip_seconds", "Clip length (s)", ParamKind::Int, json!(10))
                .range(3.0, 25.0)
                .advanced(),
            version(),
        ],
    }
}

fn infer() -> Task {
    Task {
        id: "infer",
        label: "Convert voice",
        description: "Re-voice a recording (speech or singing): zero-shot from a 1-25 s reference clip, or with a fine-tuned voice.",
        scripts: &["seed_vc_common.py", "seed_vc_infer.py"],
        recommended_gpu: "T4",
        eta: "~5-8 min including setup",
        inputs: vec![
            Input::new(
                "voice",
                "Trained voice",
                InputKind::Voice,
                "A fine-tuned Seed-VC voice. Leave empty for zero-shot.",
            )
            .optional(),
            Input::new(
                "ref_audio",
                "Reference clip",
                InputKind::Audio,
                "1-25 s of the target voice. Required for zero-shot.",
            )
            .optional(),
            Input::new("source", "Source audio", InputKind::Audio, "The recording to convert."),
        ],
        steps: vec![
            Step::new("setup", "Install Seed-VC", ""),
            Step::new(
                "isolate_vocals",
                "Isolate vocals (Demucs)",
                "Convert only the vocals of a song.",
            )
            .optional(false),
            Step::new("convert", "Convert", ""),
        ],
        params: vec![
            mode().help("Ignored with a trained voice, which keeps its own model."),
            Param::new("diffusion_steps", "Quality (diffusion steps)", ParamKind::Int, json!(25))
                .range(1.0, 200.0)
                .help("~25 for speech, 30-50 for singing."),
            Param::new("cfg_rate", "CFG rate", ParamKind::Float, json!(0.7))
                .range(0.0, 1.0)
                .step(0.05)
                .advanced(),
            Param::new("length_adjust", "Length factor", ParamKind::Float, json!(1.0))
                .range(0.5, 2.0)
                .step(0.05)
                .advanced()
                .help("<1 speeds the speech up, >1 slows it down."),
            Param::new("pitch", "Pitch shift (semitones)", ParamKind::Int, json!(0))
                .range(-24.0, 24.0)
                .help("Singing model only."),
            Param::new("auto_f0_adjust", "Match the reference's pitch", ParamKind::Bool, json!(false))
                .advanced()
                .help("Singing model only. Usually off for singing."),
            Param::new("fp16", "Half precision", ParamKind::Bool, json!(true)).advanced(),
            version(),
        ],
    }
}

pub(super) fn definition() -> Framework {
    Framework {
        id: "seed_vc",
        name: "Seed-VC",
        category: "Diffusion-based voice conversion",
        description: "Zero-shot speech and singing conversion from a short reference clip, with optional fine-tuning.",
        homepage: "https://github.com/Plachtaa/seed-vc",
        tasks: vec![train(), infer()],
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Map};

    use super::*;

    #[test]
    fn version_choices_are_safe_refs() {
        assert_eq!(PINNED_COMMIT.len(), 40);
        assert!(PINNED_COMMIT.chars().all(|c| c.is_ascii_hexdigit()));
        let framework = definition();
        let params = |value: serde_json::Value| value.as_object().cloned().unwrap();
        let evil = params(json!({"seedvc_version": "main --upload-pack=touch /tmp/x"}));
        assert!(framework.normalize("train", None, &evil).is_err());
        let plan = framework.normalize("infer", None, &Map::new()).unwrap();
        assert_eq!(plan.params["seedvc_version"], json!(PINNED_COMMIT));
        assert_eq!(plan.steps, ["setup", "convert"]);
    }

    #[test]
    fn source_is_required_and_mode_is_validated() {
        let framework = definition();
        let infer = framework.task("infer").unwrap();
        let required: Vec<&str> =
            infer.inputs.iter().filter(|input| input.required).map(|input| input.key).collect();
        assert_eq!(required, ["source"]);
        let params = |value: serde_json::Value| value.as_object().cloned().unwrap();
        assert!(framework.normalize("infer", None, &params(json!({"mode": "rap"}))).is_err());
        assert!(framework.normalize("infer", None, &params(json!({"pitch": 25}))).is_err());
    }
}
