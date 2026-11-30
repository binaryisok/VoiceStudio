//! Kokoro-82M (`hexgrad/Kokoro-82M`): fast, light text-to-speech.
//!
//! Kokoro has no public training code. A voice is a 510 x 256 style tensor,
//! so "training" fits one: VoiceStudio blends the stock voices closest to the
//! recording and refines the blend with a speaker-similarity random walk.

use serde_json::json;

use super::{Framework, Input, InputKind, Param, ParamKind, Step, Task};

/// Kokoro v1.0 language codes (KPipeline aliases).
pub(super) const LANGUAGES: &[&str] =
    &["en-us", "en-gb", "es", "fr-fr", "hi", "it", "pt-br", "ja", "zh"];

/// Kokoro v1.0 stock voices.
pub(super) const VOICES: &[&str] = &[
    "af_heart",
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
    "ef_dora",
    "em_alex",
    "em_santa",
    "ff_siwis",
    "hf_alpha",
    "hf_beta",
    "hm_omega",
    "hm_psi",
    "if_sara",
    "im_nicola",
    "jf_alpha",
    "jf_gongitsune",
    "jf_nezumi",
    "jf_tebukuro",
    "jm_kumo",
    "pf_dora",
    "pm_alex",
    "pm_santa",
    "zf_xiaobei",
    "zf_xiaoni",
    "zf_xiaoxiao",
    "zf_xiaoyi",
    "zm_yunjian",
    "zm_yunxi",
    "zm_yunxia",
    "zm_yunyang",
];

fn language() -> Param {
    Param::new("language", "Language", ParamKind::Select, json!("en-us"))
        .options(LANGUAGES)
        .help("Pronunciation rules. A fitted voice can speak any of them.")
}

fn train() -> Task {
    Task {
        id: "train",
        label: "Fit custom voice",
        description: "Fit a Kokoro voice to your recording: blend the closest stock voices, then refine the style vector for speaker similarity. Works with 10 s to 5 min of clean speech.",
        scripts: &["kokoro_common.py", "kokoro_train.py"],
        recommended_gpu: "T4",
        eta: "~15-40 min on T4",
        inputs: vec![Input::new(
            "audio",
            "Target voice audio",
            InputKind::Audio,
            "Clean speech of a single speaker (WAV, MP3, M4A, FLAC).",
        )],
        steps: vec![
            Step::new("setup", "Install Kokoro", "Install Kokoro, espeak-ng and Resemblyzer."),
            Step::new(
                "isolate_vocals",
                "Isolate vocals (Demucs)",
                "Strip music and background noise first.",
            )
            .optional(false),
            Step::new("normalize", "Normalize audio", "24 kHz mono, loudness-normalized."),
            Step::new(
                "rank",
                "Rank stock voices",
                "Score every stock voice against your recording and blend the closest.",
            ),
            Step::new(
                "fit",
                "Fit voice",
                "Random-walk search over the style vector, keeping changes that sound closer.",
            ),
            Step::new("sample", "Render test sample", "Speak a sentence with the fitted voice.")
                .optional(true),
            Step::new("package", "Package voice", "Zip the voice tensor for download."),
        ],
        params: vec![
            Param::new("iterations", "Search iterations", ParamKind::Int, json!(400))
                .range(10.0, 5000.0)
                .help("More iterations get closer to the target. ~2-3 s each on T4."),
            Param::new("blend_top", "Voices in the starting blend", ParamKind::Int, json!(3))
                .range(1.0, 10.0)
                .advanced(),
            Param::new("step_size", "Search step size", ParamKind::Float, json!(0.1))
                .range(0.01, 1.0)
                .step(0.01)
                .advanced()
                .help("Noise scale, relative to how much the stock voices differ."),
            Param::new("seed", "Random seed", ParamKind::Int, json!(0))
                .range(0.0, 2_147_483_647.0)
                .advanced(),
            language(),
            Param::new(
                "sample_text",
                "Test sentence",
                ParamKind::Textarea,
                json!("Hello! This is my fitted Kokoro voice, generated with VoiceStudio."),
            ),
        ],
    }
}

fn infer() -> Task {
    Task {
        id: "infer",
        label: "Text to speech",
        description: "Speak any text with a fitted voice or one of Kokoro's built-in voices.",
        scripts: &["kokoro_common.py", "kokoro_infer.py"],
        recommended_gpu: "T4",
        eta: "~2-4 min including setup",
        inputs: vec![Input::new(
            "voice",
            "Fitted voice",
            InputKind::Voice,
            "A fitted Kokoro voice. Leave empty to use a built-in voice.",
        )
        .optional()],
        steps: vec![
            Step::new("setup", "Install Kokoro", ""),
            Step::new("synthesize", "Synthesize speech", ""),
        ],
        params: vec![
            Param::new(
                "text",
                "Text to speak",
                ParamKind::Textarea,
                json!("Once upon a time, in a digital kingdom, there lived a little robot."),
            ),
            Param::new("voice", "Built-in voice", ParamKind::Select, json!("af_heart"))
                .options(VOICES)
                .help(
                    "Used when no fitted voice is chosen. Prefix: a=US, b=UK; f/m = female/male.",
                ),
            language(),
            Param::new("speed", "Speed", ParamKind::Float, json!(1.0)).range(0.5, 2.0).step(0.05),
        ],
    }
}

pub(super) fn definition() -> Framework {
    Framework {
        id: "kokoro",
        name: "Kokoro",
        category: "Lightweight text-to-speech",
        description: "82M-parameter TTS with 54 built-in voices. Fit a custom voice to a recording, then speak any text quickly.",
        homepage: "https://huggingface.co/hexgrad/Kokoro-82M",
        tasks: vec![train(), infer()],
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Map};

    use super::*;

    #[test]
    fn languages_and_voices_are_known_to_the_scripts() {
        let common = crate::remote::source("kokoro_common.py").unwrap();
        for lang in LANGUAGES {
            assert!(common.contains(&format!("\"{lang}\":")), "no probe text for {lang}");
        }
        let unique: std::collections::BTreeSet<_> = VOICES.iter().collect();
        assert_eq!(unique.len(), VOICES.len());
        assert!(VOICES.iter().all(|voice| voice.len() > 3 && voice.as_bytes()[2] == b'_'));
    }

    #[test]
    fn rejects_unknown_voice_and_language() {
        let framework = definition();
        let params = |value: serde_json::Value| value.as_object().cloned().unwrap();
        let bad_voice = params(json!({"voice": "af_heart; rm -rf /"}));
        assert!(framework.normalize("infer", None, &bad_voice).is_err());
        let bad_lang = params(json!({"language": "../../etc"}));
        assert!(framework.normalize("train", None, &bad_lang).is_err());
        assert!(framework.normalize("train", None, &params(json!({"iterations": 5}))).is_err());
        let plan = framework.normalize("infer", None, &Map::new()).unwrap();
        assert_eq!(plan.params["voice"], json!("af_heart"));
        assert_eq!(plan.steps, ["setup", "synthesize"]);
    }
}
