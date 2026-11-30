//! The Python scripts that run on the Colab VM, embedded at compile time.

pub const COMMON: &str = include_str!("../remote/common.py");

/// A task script by file name (see `Task::scripts`).
pub fn source(name: &str) -> Option<&'static str> {
    Some(match name {
        "common.py" => COMMON,
        "f5_tts_train.py" => include_str!("../remote/f5_tts_train.py"),
        "f5_tts_infer.py" => include_str!("../remote/f5_tts_infer.py"),
        "rvc_common.py" => include_str!("../remote/rvc_common.py"),
        "rvc_train.py" => include_str!("../remote/rvc_train.py"),
        "rvc_infer.py" => include_str!("../remote/rvc_infer.py"),
        "kokoro_common.py" => include_str!("../remote/kokoro_common.py"),
        "kokoro_train.py" => include_str!("../remote/kokoro_train.py"),
        "kokoro_infer.py" => include_str!("../remote/kokoro_infer.py"),
        "xtts_common.py" => include_str!("../remote/xtts_common.py"),
        "xtts_train.py" => include_str!("../remote/xtts_train.py"),
        "xtts_infer.py" => include_str!("../remote/xtts_infer.py"),
        "seed_vc_common.py" => include_str!("../remote/seed_vc_common.py"),
        "seed_vc_train.py" => include_str!("../remote/seed_vc_train.py"),
        "seed_vc_infer.py" => include_str!("../remote/seed_vc_infer.py"),
        "dataprep.py" => include_str!("../remote/dataprep.py"),
        _ => return None,
    })
}
