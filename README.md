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
| **F5-TTS** (`SWivid/F5-TTS` 1.2.0, `F5TTS_v1_Base`) | Fine-tune on your recordings (pipeline from `NoteBook/F5_TTS_G4_Voice_Cloning.ipynb`) | Text-to-speech with a trained voice, or zero-shot from a 5–12 s clip | Demucs vocal isolation, test sample |
| **RVC** (Applio 3.7.2) | Train a voice-conversion model + retrieval index | Convert a recording or song into the voice | Demucs vocal isolation |
| **Kokoro** (`kokoro` 0.9.4, Kokoro-82M) | Fit a custom voice tensor to a recording (stock-voice blend + speaker-similarity search; Kokoro has no public training code) | Text-to-speech with a fitted voice or one of 54 built-in voices | Demucs vocal isolation, test sample |
| **XTTS-v2** (`coqui-tts` 0.28.0) | Fine-tune the XTTS-v2 GPT on your recordings | Multilingual text-to-speech with a trained voice, or zero-shot from a 6–30 s clip | Demucs vocal isolation, test sample |
| **Seed-VC** (`Plachtaa/seed-vc`, pinned commit) | Fine-tune the diffusion transformer (speech or singing model) | Convert a recording or song, zero-shot from a 1–25 s clip or with a trained voice | Demucs vocal isolation |

All three new frameworks run on a free-tier T4. XTTS-v2 weights are under the Coqui Public Model License (non-commercial use only).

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
