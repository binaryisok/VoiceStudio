# ---------------------------------------------------------------------------
# Shared Seed-VC (v1) setup. Concatenated after common.py for Seed-VC tasks.
# ---------------------------------------------------------------------------
SEEDVC_DIR = "/content/seed-vc"
# mode -> (preset config, whether the model is pitch (F0) conditioned)
SEEDVC_MODELS = {
    "speech": ("configs/presets/config_dit_mel_seed_uvit_whisper_small_wavenet.yml", False),
    "singing": ("configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml", True),
}
_SHA_RE = re.compile(r"[0-9a-f]{40}")


def seedvc_clone(ref):
    """Clone Seed-VC at a branch, or at an exact commit (it has no release tags)."""
    if os.path.isdir(os.path.join(SEEDVC_DIR, ".git")):
        vs_log(f"{SEEDVC_DIR} already present, reusing it")
        return
    if not _SHA_RE.fullmatch(ref):
        vs_git_clone("https://github.com/Plachtaa/seed-vc.git", SEEDVC_DIR, ref)
        return
    os.makedirs(SEEDVC_DIR, exist_ok=True)
    vs_run(["git", "init", "-q", SEEDVC_DIR])
    vs_run(["git", "-C", SEEDVC_DIR, "remote", "add", "origin", "https://github.com/Plachtaa/seed-vc.git"])
    vs_run(["git", "-C", SEEDVC_DIR, "fetch", "--depth", "1", "origin", ref])
    vs_run(["git", "-C", SEEDVC_DIR, "checkout", "-q", "FETCH_HEAD"])


def seedvc_setup():
    vs_ensure_ffmpeg()
    seedvc_clone(PARAMS["seedvc_version"])
    # requirements.txt pins torch 2.4 and GUI packages; install only what the
    # inference and training scripts import, and keep Colab's CUDA torch build.
    vs_pip("munch==4.0.0", "einops==0.8.0", "descript-audio-codec==1.0.0", "librosa>=0.10.2",
           "pydub", "soundfile", "transformers==4.46.3", "hydra-core==1.3.2", "pyyaml",
           "huggingface-hub>=0.28.1", "scipy")
    seedvc_ensure_torchcodec()


def seedvc_ensure_torchcodec():
    """torchaudio >= 2.9 reads and writes audio through torchcodec."""
    import importlib.util

    import torchaudio

    version = tuple(int(x) for x in re.findall(r"\d+", torchaudio.__version__)[:2])
    if version >= (2, 9) and importlib.util.find_spec("torchcodec") is None:
        vs_pip("torchcodec")


def seedvc_flag(value):
    """Seed-VC's str2bool flags."""
    return "True" if value else "False"
