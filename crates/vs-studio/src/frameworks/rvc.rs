//! RVC through Applio: train a voice-conversion model, then re-voice audio.

use serde_json::json;

use super::{dataprep, Framework, Input, InputKind, Param, ParamKind, Step, Task};

const F0_METHODS: &[&str] = &["rmvpe", "crepe", "fcpe"];

fn version() -> Param {
    Param::new("applio_version", "Applio git tag/branch", ParamKind::Select, json!("3.7.2"))
        .options(&["3.7.2", "main"])
        .advanced()
}

fn train() -> Task {
    Task {
        id: "train",
        label: "Train voice model",
        description: "Train an RVC voice-conversion model (Applio). Works with 5-30 min of clean speech or singing.",
        scripts: &["rvc_common.py", dataprep::SCRIPT, "rvc_train.py"],
        recommended_gpu: "T4",
        eta: "~30-90 min on T4 for 200 epochs",
        inputs: vec![Input::new(
            "audio",
            "Training audio",
            InputKind::Audio,
            "Single speaker, as clean as possible.",
        )],
        steps: vec![
            Step::new("setup", "Install Applio", "Clone Applio, install deps and pretrained models."),
            Step::new("isolate_vocals", "Isolate vocals (Demucs)", "Remove music/background first.")
                .optional(false),
            dataprep::denoise(),
            Step::new(
                "prepare_dataset",
                "Prepare dataset",
                "Convert to mono WAV at the training sample rate.",
            ),
            dataprep::slice_silence(),
            Step::new(
                "transcribe",
                "Transcribe (Whisper)",
                "Save faster-whisper transcripts of the training audio for review.",
            )
            .optional(false),
            Step::new("preprocess", "Slice audio", "Applio cuts the audio into training segments."),
            Step::new("extract", "Extract features", "Pitch (F0) and ContentVec embeddings."),
            Step::new("train", "Train", "Train the generator and build the retrieval index."),
            Step::new("package", "Package model", "Zip .pth weights and .index for download."),
            dataprep::quality_report(
                "Convert an excerpt of the training audio, then score speaker similarity \
                 (ECAPA embeddings) and Whisper word error rate against the original.",
            ),
        ],
        params: vec![
            Param::new("epochs", "Epochs", ParamKind::Int, json!(200)).range(1.0, 10_000.0),
            Param::new("batch_size", "Batch size", ParamKind::Int, json!(8)).range(1.0, 50.0),
            Param::new("save_every_epoch", "Save every N epochs", ParamKind::Int, json!(25))
                .range(1.0, 100.0)
                .advanced(),
            Param::new("sample_rate", "Sample rate", ParamKind::Select, json!("40000"))
                .options(&["32000", "40000", "48000"]),
            Param::new("f0_method", "Pitch extractor", ParamKind::Select, json!("rmvpe"))
                .options(F0_METHODS),
            Param::new("loudnorm", "Loudness-normalize input", ParamKind::Bool, json!(true))
                .advanced(),
            version(),
        ]
        .into_iter()
        .chain(dataprep::denoise_params())
        .chain(dataprep::slicing_params())
        .chain(dataprep::clip_length_params())
        .chain(dataprep::whisper_params("Used by the transcription and quality report steps."))
        .collect(),
    }
}

fn infer() -> Task {
    Task {
        id: "infer",
        label: "Convert voice",
        description: "Re-voice a recording (speech or singing) with a trained RVC model.",
        scripts: &["rvc_common.py", "rvc_infer.py"],
        recommended_gpu: "T4",
        eta: "~5-8 min including setup",
        inputs: vec![
            Input::new(
                "voice",
                "Trained voice",
                InputKind::Voice,
                "An RVC voice from your library or a .zip.",
            ),
            Input::new("source", "Source audio", InputKind::Audio, "The recording to convert."),
        ],
        steps: vec![
            Step::new("setup", "Install Applio", ""),
            Step::new(
                "isolate_vocals",
                "Isolate vocals (Demucs)",
                "Convert only the vocals of a song.",
            )
            .optional(false),
            Step::new("convert", "Convert", ""),
        ],
        params: vec![
            Param::new("pitch", "Pitch shift (semitones)", ParamKind::Int, json!(0))
                .range(-24.0, 24.0)
                .help("+12 for male-to-female, -12 for female-to-male."),
            Param::new("f0_method", "Pitch extractor", ParamKind::Select, json!("rmvpe"))
                .options(F0_METHODS),
            Param::new("index_rate", "Index rate", ParamKind::Float, json!(0.3))
                .range(0.0, 1.0)
                .step(0.05),
            Param::new("protect", "Protect consonants", ParamKind::Float, json!(0.33))
                .range(0.0, 0.5)
                .step(0.01)
                .advanced(),
            version(),
        ],
    }
}

pub(super) fn definition() -> Framework {
    Framework {
        id: "rvc",
        name: "RVC (Applio)",
        category: "Retrieval-based voice conversion",
        description:
            "Speech-to-speech conversion. Train a voice, then re-voice any recording or song.",
        homepage: "https://github.com/IAHispano/Applio",
        tasks: vec![train(), infer()],
    }
}
