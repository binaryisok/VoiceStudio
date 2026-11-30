# VoiceStudio
All-in-One Suite for Voice Cloning and Differential Voice Design, Supporting Multiple Models, Frameworks, and Methods - Retrieval-based Voice Conversion (RVC), Diffusion-Based Voice Conversion, Deep  Voice Cloning , etc

VoiceStudio is a desktop app (Rust + Tauri v2) with a Python backend. It trains and runs voice models on **Google Colab GPUs** through Google's official [Colab CLI](https://github.com/googlecolab/google-colab-cli). Everything happens in the GUI:

1. Open the app and connect your Google account (Colab sign-in).
2. Pick a framework, drop in an audio file, and choose which optional pipeline steps to run, the GPU (T4 / L4 / G4 / A100 / H100), and the training settings.
3. Click **Start training**. VoiceStudio allocates a Colab VM, uploads the audio, runs the pipeline, streams live logs and progress, downloads the model, and releases the VM.
4. Download the model, play the test sample, or use the voice in **Generate**.

## Supported frameworks

| Framework | Train | Inference | Optional steps |
|---|---|---|---|
| **F5-TTS** (`SWivid/F5-TTS` 1.2.0, `F5TTS_v1_Base`) | Fine-tune on your recordings (pipeline from `NoteBook/F5_TTS_G4_Voice_Cloning.ipynb`) | Text-to-speech with a trained voice, or zero-shot from a 5–12 s clip | Demucs vocal isolation, denoise, slicing on silence, test sample, quality report |
| **RVC** (Applio 3.7.2) | Train a voice-conversion model + retrieval index | Convert a recording or song into the voice | Demucs vocal isolation (train and convert); denoise, slicing on silence, Whisper transcripts, quality report (train) |

The data-prep and quality steps are shared by the training tasks (`crates/vs-studio/src/frameworks/dataprep.rs`, Colab side in `crates/vs-studio/remote/dataprep.py`):

- **Denoise**: spectral-gating noise reduction ([noisereduce](https://github.com/timsainb/noisereduce)).
- **Slice on silence**: cuts the recording at pauses (threshold in dBFS, minimum pause, clip length limits). For F5-TTS, Whisper then transcribes each clip instead of choosing the cut points itself.
- **Transcribe**: faster-whisper transcripts. Always on for F5-TTS; optional for RVC, where it saves `transcripts.csv`.
- **Quality report**: runs after the model is packaged and never fails the job. It scores a generated clip (the F5-TTS test sentence, or an RVC conversion of a training excerpt) by speaker similarity to the training clips (cosine of SpeechBrain ECAPA embeddings) and Whisper word error rate (character error rate for Chinese, Japanese and Korean). The scores appear on the job page and in `quality_report.json`.

To add a framework, create a `Framework` in `backend/voicestudio_backend/frameworks/` (it declares steps, parameters and inputs, and the UI renders them automatically) and a script in `frameworks/remote/`.

## Architecture

```
ui/            HTML/CSS/JS front-end (no build step, works offline)
src-tauri/     Tauri shell: starts the backend on a random 127.0.0.1 port with a
               per-launch token; save-file and show-in-folder commands
backend/       FastAPI service: Colab CLI wrapper, GUI sign-in flow, job manager,
               framework plugins and the scripts that run on the Colab VM
```

How a job runs: `colab new --gpu X` → `colab upload` → `colab exec -f <generated script>` (the script prints `@@VS {...}` progress markers) → `colab download` → `colab stop`. The VM is always stopped, including when a job fails or is cancelled, unless you enable "Keep the Colab VM running" in Settings.

Models and outputs are saved in the app data folder (on Linux, `~/.local/share/dev.voicestudio.desktop/jobs/<id>/artifacts/`).

## Requirements

- **Linux or macOS.** The Colab CLI does not support Windows yet.
- Python **3.12+** (the Colab CLI requires it) and [uv](https://docs.astral.sh/uv/) (recommended)
- Rust 1.77+ and the [Tauri v2 system dependencies](https://v2.tauri.app/start/prerequisites/). On Linux that means `webkit2gtk-4.1`, `libsoup-3.0`, and GTK 3 development packages.
- A Google account. Colab GPU availability depends on your plan. Free accounts usually get T4 only, and A100/H100/G4 need Colab Pro or compute units.

## Setup and run

```bash
# 1. Backend (installs FastAPI and google-colab-cli into backend/.venv)
cd backend
uv venv --python 3.12
uv pip install -e .

# 2. Desktop app (the shell finds backend/.venv automatically)
cd ../src-tauri
cargo run            # or: cargo install tauri-cli --version "^2" && cargo tauri dev
```

Bundle an installer with `cargo tauri build`. The backend package ships as a resource. Set `VOICESTUDIO_PYTHON` to a Python that has the backend dependencies installed, and set `VOICESTUDIO_BACKEND_DIR` to override where the backend is loaded from.

**Browser mode** (no Tauri, useful for development or headless machines):

```bash
cd backend && .venv/bin/python -m voicestudio_backend --ui-dir ../ui
# then open the printed http://127.0.0.1:8765/#token=... URL
```

### Signing in to Colab

Click **Connect Google account**, then **Open Google sign-in**. Approve access, paste the code that Google shows, and click **Verify**. The token is stored in your OS keyring by the Colab CLI. On Linux without a keyring service, install one (for example GNOME Keyring), or switch Settings → Authentication to *gcloud ADC* and run the `gcloud` command shown there.

## Tests

```bash
cd backend && .venv/bin/python -m pytest
```

The tests use a fake `colab` binary (`backend/tests/fake_colab.py`) to cover the full job lifecycle: sign-in, upload, step toggles, progress, failures, missing GPU quota, cancellation, downloads, and token checks. They also check the remote helpers and that user text cannot inject code into generated scripts.
