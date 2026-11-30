# VoiceStudio

All-in-one desktop suite for voice cloning and voice design, supporting several models and methods: Retrieval-based Voice Conversion (RVC), diffusion-based text-to-speech (F5-TTS) and zero-shot cloning.

![VoiceStudio](screen.png)

VoiceStudio is a native desktop app written in Rust (Tauri v2) with a React front-end. It trains and runs voice models on **your own Google Colab GPU**. It talks to Google's OAuth, the Colab control plane and the runtime's Jupyter kernel directly from Rust, so you do not need Python, the Colab CLI or a local server. Everything happens in the GUI:

1. Open the app and click **Connect Google account**. Your browser opens Google's sign-in page and returns to the app when you approve.
2. On **Voice Cloning**, pick a framework and a task, add your audio, choose which optional pipeline steps to run, the GPU (T4 / L4 / G4 / A100 / H100) and the training settings.
3. Click **Start training on Colab** (or run an inference task). VoiceStudio allocates a Colab VM, uploads the inputs, runs a generated Python script on the VM, streams live logs and step progress, downloads the results and releases the VM.
4. Play, export or reveal the results from **Jobs** or **Voice Library**, or use a trained voice in **Generate**.

## Supported frameworks

| Framework | Train | Inference | Optional steps |
|---|---|---|---|
| **F5-TTS** (`SWivid/F5-TTS` 1.2.0, `F5TTS_v1_Base`) | Fine-tune on your recordings (pipeline from [`NoteBook/F5_TTS_G4_Voice_Cloning.ipynb`](NoteBook/F5_TTS_G4_Voice_Cloning.ipynb)) | Text-to-speech with a trained voice, or zero-shot from a 5–12 s reference clip | Demucs vocal isolation, test sample |
| **RVC** (Applio 3.7.2) | Train a voice-conversion model and its retrieval index | Convert a recording or song into the voice | Demucs vocal isolation |
| **Kokoro** (`kokoro` 0.9.4, Kokoro-82M) | Fit a custom voice tensor to a recording (stock-voice blend + speaker-similarity search; Kokoro has no public training code) | Text-to-speech with a fitted voice or one of 54 built-in voices | Demucs vocal isolation, test sample |
| **XTTS-v2** (`coqui-tts` 0.28.0) | Fine-tune the XTTS-v2 GPT on your recordings | Multilingual text-to-speech with a trained voice, or zero-shot from a 6–30 s clip | Demucs vocal isolation, test sample |
| **Seed-VC** (`Plachtaa/seed-vc`, pinned commit) | Fine-tune the diffusion transformer (speech or singing model) | Convert a recording or song, zero-shot from a 1–25 s clip or with a trained voice | Demucs vocal isolation |

The data-prep and quality steps are shared by the training tasks (`crates/vs-studio/src/frameworks/dataprep.rs`, Colab side in `crates/vs-studio/remote/dataprep.py`):

- **Denoise**: spectral-gating noise reduction ([noisereduce](https://github.com/timsainb/noisereduce)).
- **Slice on silence**: cuts the recording at pauses (threshold in dBFS, minimum pause, clip length limits). For F5-TTS, Whisper then transcribes each clip instead of choosing the cut points itself.
- **Transcribe**: faster-whisper transcripts. Always on for F5-TTS; optional for RVC, where it saves `transcripts.csv`.
- **Quality report**: runs after the model is packaged and never fails the job. It scores a generated clip (the F5-TTS test sentence, or an RVC conversion of a training excerpt) by speaker similarity to the training clips (cosine of SpeechBrain ECAPA embeddings) and Whisper word error rate (character error rate for Chinese, Japanese and Korean). The scores appear on the job page and in `quality_report.json`.

All three new frameworks run on a free-tier T4. XTTS-v2 weights are under the Coqui Public Model License (non-commercial use only).

The upstream version of each framework (git tag or `main`) is a job parameter.

To add a framework, add a module under [`crates/vs-studio/src/frameworks/`](crates/vs-studio/src/frameworks/). It declares tasks (train / infer), their steps, parameters and inputs, and the UI renders the forms from that description. Put the script that runs on the VM in [`crates/vs-studio/remote/`](crates/vs-studio/remote/) and register it in [`remote.rs`](crates/vs-studio/src/remote.rs), which embeds the scripts at compile time.

## Architecture

```
crates/
  vs-engine/       Google OAuth (PKCE, loopback redirect), OS keychain, Colab control
                   plane, runtime sessions, Jupyter kernel / terminal WebSockets,
                   settings and history. No Tauri dependency.
  vs-studio/       Framework definitions, the job manager and the voice library.
    remote/        Python scripts that run on the Colab VM (embedded in the binary).
  vs-mock-colab/   Mock of every Google service the engine uses, for tests and for
                   running the app without a Google account.
src-tauri/         Tauri v2 shell: IPC commands, native file dialogs, logging,
                   window and bundle configuration (tauri.conf.json).
src/               React 19 + TypeScript UI built with Vite. Pages: Voice Cloning,
                   Generate, Voice Library, Jobs, Settings.
  dev/fake-engine.ts  In-memory stand-in for the Rust shell, used by `npm run dev`
                   in a plain browser and by the front-end tests.
NoteBook/          The reference Colab notebook for the F5-TTS pipeline.
```

The shell starts no server and opens no port, apart from the one-shot loopback listener used during Google sign-in. The UI calls Rust through Tauri IPC and receives job progress as `job-event` events.

How a job runs: the job manager validates the request, then drives a `Runner` (`ColabRunner` in production) through provision → upload → run → download → release. The generated script prints `@@VS {...}` markers that update step status, progress and the artifact list. Files larger than 48 MB move in parts, so large models never sit in memory whole. The VM is released when a job finishes, fails or is cancelled, unless you turn on **Keep the Colab VM running after a job** in Settings.

### Where data is stored

Paths use the app identifier `dev.voicestudio.desktop`.

| | Jobs, models and outputs (`jobs/<id>/artifacts/`) | Settings and account | Logs |
|---|---|---|---|
| Windows | `%APPDATA%\dev.voicestudio.desktop\` | `%APPDATA%\dev.voicestudio.desktop\` | `%LOCALAPPDATA%\dev.voicestudio.desktop\logs\` |
| macOS | `~/Library/Application Support/dev.voicestudio.desktop/` | `~/Library/Application Support/dev.voicestudio.desktop/` | `~/Library/Logs/dev.voicestudio.desktop/` |
| Linux | `~/.local/share/dev.voicestudio.desktop/` | `~/.config/dev.voicestudio.desktop/` | `~/.local/share/dev.voicestudio.desktop/logs/` |

Each job folder also keeps `job.json`, the full `log.txt` and the generated `remote_job.py`.

The Google refresh token is stored in the OS keychain: Windows Credential Manager, macOS Keychain, or the Secret Service on Linux (GNOME Keyring, KWallet). When no keychain is reachable, it falls back to `secrets.json` in the config folder, readable only by your user, and Settings shows that.

## Install

Download the installers from the [Releases](../../releases) page:

| Platform | Files | Notes |
|---|---|---|
| Windows 10/11 | `.exe` (NSIS, per-user install), `.msi` | The installer downloads WebView2 if it is missing. |
| macOS 10.15+ (Apple silicon) | `.dmg` | |
| Linux (x86_64) | `.AppImage`, `.deb`, `.rpm` | Built on Ubuntu 22.04, so it needs glibc 2.35 or newer. |

The builds are not code-signed. Windows SmartScreen shows "Windows protected your PC" (choose **More info → Run anyway**). On macOS, right-click the app and choose **Open** the first time, or run `xattr -dr com.apple.quarantine /Applications/VoiceStudio.app`.

You need a Google account. Colab GPU availability depends on your plan: free accounts usually get T4 only, and L4 / G4 / A100 / H100 need Colab Pro or compute units.

## Build from source

### Prerequisites

- **Rust**, stable toolchain (minimum 1.90). [`rust-toolchain.toml`](rust-toolchain.toml) makes `rustup` pick stable with `rustfmt` and `clippy`.
- **Node.js 22** and npm.
- The [Tauri v2 system dependencies](https://v2.tauri.app/start/prerequisites/) for your platform:
  - **Windows:** Microsoft C++ Build Tools ("Desktop development with C++") and WebView2 (preinstalled on Windows 10 1803+ and Windows 11).
  - **macOS:** Xcode Command Line Tools (`xcode-select --install`).
  - **Linux (Debian/Ubuntu):**
    ```bash
    sudo apt-get install -y libwebkit2gtk-4.1-dev librsvg2-dev libdbus-1-dev pkg-config patchelf
    # only for building installers:
    sudo apt-get install -y libayatana-appindicator3-dev rpm
    ```
    On Fedora: `webkit2gtk4.1-devel librsvg2-devel dbus-devel pkgconf-pkg-config`.

Python is not needed on your machine. The scripts in `crates/vs-studio/remote/` run on the Colab VM.

### Run

```bash
npm ci
npm run tauri dev      # starts Vite on 127.0.0.1:1420 and the desktop app
```

`npm run dev` alone serves the UI in a normal browser at http://127.0.0.1:1420 against the in-memory fake engine. That is handy for UI work, but nothing reaches Google.

### Build installers

```bash
npm run tauri build
```

Bundles are written to `target/release/bundle/` (`nsis/` and `msi/` on Windows, `dmg/` and `macos/` on macOS, `appimage/`, `deb/` and `rpm/` on Linux). On macOS add `--target aarch64-apple-darwin` to match the release build; the output then lands in `target/aarch64-apple-darwin/release/bundle/`.

### Run without a Google account

`vs-mock-colab` serves fake Google OAuth, Colab and Jupyter endpoints on one port:

```bash
cargo run -p vs-mock-colab --bin mock-colab -- 9901
VS_MOCK_GOOGLE=http://127.0.0.1:9901 npm run tauri dev
```

Debug builds also read these variables. Release builds ignore all of them.

| Variable | Effect |
|---|---|
| `VS_MOCK_GOOGLE` | Send every Google request to this base URL. |
| `VS_DATA_DIR` | Keep data, config and cache under this folder instead of the platform folders. |
| `VS_NO_KEYCHAIN` | Store the refresh token in the fallback file instead of the OS keychain. |
| `VS_E2E_OPEN_LOG` | Append URLs the app would open in the browser to this file instead of opening them. |

To sign in with your own Google OAuth client instead of the built-in one, put its JSON (`{"installed": {...}}` as downloaded from Google Cloud Console) at `oauth-client.json` in the config folder.

## Tests and checks

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
npm run typecheck
npm test
python -m pytest crates/vs-studio/remote/tests -q   # helpers that run on the VM (Python 3.12)
```

The Rust tests run the real engine and job manager against `vs-mock-colab`: sign-in, runtime allocation, uploads and downloads, kernel execution, step toggles, progress markers, failures, cancellation and token checks. `tauri::generate_context!` embeds the built front-end, so run `npm run build` (or create `dist/index.html`) before building the `voicestudio` crate on a fresh checkout.

## CI and releases

- [`ci.yml`](.github/workflows/ci.yml) runs on every push to `main` and on pull requests. It runs rustfmt, clippy (warnings are errors) and the Rust tests on Linux, Windows and macOS, `cargo audit` and `npm audit` for runtime dependencies, the Python remote-script tests, and the front-end typecheck, tests and build. A new push to a pull request cancels the superseded run.
- [`release.yml`](.github/workflows/release.yml) builds the Windows, macOS (Apple silicon) and Linux installers. Run it by hand from the Actions tab to get them as artifacts, or push a tag `vX.Y.Z` that matches the version in `src-tauri/tauri.conf.json` to attach them to a draft GitHub Release.
- [`lockfile.yml`](.github/workflows/lockfile.yml) formats the code and regenerates `Cargo.lock` and `package-lock.json` on `lockfile/*` branches.

## License

MIT, see [LICENSE](LICENSE). Parts of `vs-engine`, `vs-mock-colab` and the CI setup are adapted from [NZAP Engine](https://github.com/nzap-labs/nzap-engine) (Apache-2.0), see [NOTICE](NOTICE).
