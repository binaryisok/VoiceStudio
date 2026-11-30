//! F5-TTS (`SWivid/F5-TTS`): fine-tune a voice, or clone zero-shot.

use serde_json::json;

use super::{dataprep, Framework, Input, InputKind, Param, ParamKind, Step, Task};

fn version() -> Param {
    Param::new("f5_version", "F5-TTS git tag/branch", ParamKind::Select, json!("1.2.0"))
        .options(&["1.2.0", "main"])
        .advanced()
        .help("Pinned release by default; 'main' tracks upstream and may change.")
}

fn train() -> Task {
    Task {
        id: "train",
        label: "Fine-tune voice",
        description:
            "Fine-tune F5TTS_v1_Base on your recordings. Best with 10-60 min of clean speech.",
        scripts: &[dataprep::SCRIPT, "f5_tts_train.py"],
        recommended_gpu: "A100",
        eta: "~20-60 min on A100/G4, several hours on T4",
        inputs: vec![Input::new(
            "audio",
            "Training audio",
            InputKind::Audio,
            "One long recording of a single speaker (WAV, MP3, M4A, FLAC).",
        )],
        steps: vec![
            Step::new(
                "setup",
                "Install F5-TTS",
                "Clone F5-TTS and install dependencies on the VM.",
            ),
            Step::new(
                "isolate_vocals",
                "Isolate vocals (Demucs)",
                "Strip music and background noise before training.",
            )
            .optional(false),
            dataprep::denoise(),
            Step::new(
                "normalize",
                "Normalize audio",
                "24 kHz mono, loudness-normalized to -16 LUFS.",
            ),
            dataprep::slice_silence(),
            Step::new(
                "transcribe",
                "Slice & transcribe",
                "Whisper (faster-whisper) transcribes the clips. Without silence slicing, \
                 Whisper + VAD also cut the audio into 2-15 s clips.",
            ),
            Step::new("prepare", "Build dataset", "Pack clips into F5-TTS Arrow format."),
            Step::new("train", "Fine-tune", "Train with mixed precision (bf16 where supported)."),
            Step::new("sample", "Render test sample", "Synthesize a sentence with the new voice.")
                .optional(true),
            Step::new(
                "package",
                "Package model",
                "Zip weights, vocab and a reference clip for download.",
            ),
            dataprep::quality_report(
                "Score the test sentence: speaker similarity to the training clips (ECAPA \
                 embeddings) and Whisper word error rate against the text.",
            ),
        ],
        params: vec![
            Param::new("epochs", "Epochs", ParamKind::Int, json!(150))
                .range(1.0, 2000.0)
                .help("~150 for 30-40 min of audio. Fewer epochs for more data."),
            Param::new("learning_rate", "Learning rate", ParamKind::Float, json!(1.5e-5))
                .range(1e-7, 1e-3)
                .step(1e-6),
            Param::new(
                "save_per_updates",
                "Checkpoint every N updates",
                ParamKind::Int,
                json!(150),
            )
            .range(10.0, 100_000.0)
            .advanced(),
            Param::new("warmup_updates", "Warm-up updates", ParamKind::Int, json!(50))
                .range(0.0, 10_000.0)
                .advanced(),
            Param::new("batch_frames", "Batch size (mel frames)", ParamKind::Int, json!(0))
                .range(0.0, 200_000.0)
                .advanced()
                .help("0 = choose from GPU memory."),
            Param::new("max_samples", "Max samples per batch", ParamKind::Int, json!(0))
                .range(0.0, 1024.0)
                .advanced()
                .help("0 = choose from GPU memory."),
        ]
        .into_iter()
        .chain(dataprep::whisper_params("F5TTS_v1_Base was pre-trained on English and Chinese."))
        .chain(dataprep::clip_length_params())
        .chain(dataprep::denoise_params())
        .chain(dataprep::slicing_params())
        .chain([
            Param::new(
                "sample_text",
                "Test sentence",
                ParamKind::Textarea,
                json!("Hello! This is my cloned voice, generated with VoiceStudio."),
            ),
            Param::new("export_fp16", "Export weights in fp16", ParamKind::Bool, json!(true))
                .advanced()
                .help("Halves the download size; quality is unchanged for inference."),
            version(),
        ])
        .collect(),
    }
}

fn infer() -> Task {
    Task {
        id: "infer",
        label: "Text to speech",
        description:
            "Speak any text in a fine-tuned voice, or zero-shot from a short reference clip.",
        scripts: &["f5_tts_infer.py"],
        recommended_gpu: "T4",
        eta: "~3-6 min including setup",
        inputs: vec![
            Input::new(
                "voice",
                "Trained voice",
                InputKind::Voice,
                "A fine-tuned F5-TTS voice. Leave empty for zero-shot cloning.",
            )
            .optional(),
            Input::new(
                "ref_audio",
                "Reference clip",
                InputKind::Audio,
                "5-12 s of the target speaker. Required for zero-shot.",
            )
            .optional(),
        ],
        steps: vec![
            Step::new("setup", "Install F5-TTS", ""),
            Step::new("synthesize", "Synthesize speech", ""),
        ],
        params: vec![
            Param::new(
                "text",
                "Text to speak",
                ParamKind::Textarea,
                json!("Once upon a time, in a digital kingdom, there lived a little robot."),
            ),
            Param::new("ref_text", "Reference transcript", ParamKind::Text, json!("")).help(
                "Exact words spoken in the reference clip. Empty = transcribe automatically.",
            ),
            Param::new("nfe_step", "Quality (NFE steps)", ParamKind::Int, json!(32))
                .range(8.0, 64.0),
            Param::new("cfg_strength", "CFG strength", ParamKind::Float, json!(2.0))
                .range(0.0, 10.0)
                .step(0.1)
                .advanced(),
            Param::new("speed", "Speed", ParamKind::Float, json!(1.0)).range(0.5, 2.0).step(0.05),
            Param::new("remove_silence", "Trim long silences", ParamKind::Bool, json!(false))
                .advanced(),
            version(),
        ],
    }
}

pub(super) fn definition() -> Framework {
    Framework {
        id: "f5_tts",
        name: "F5-TTS",
        category: "Text-to-speech voice cloning",
        description: "Flow-matching TTS. Fine-tune on your recordings, or clone zero-shot from a few seconds of audio.",
        homepage: "https://github.com/SWivid/F5-TTS",
        tasks: vec![train(), infer()],
    }
}
