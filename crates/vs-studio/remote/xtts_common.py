# ---------------------------------------------------------------------------
# Shared XTTS-v2 setup (coqui-tts, the maintained fork of Coqui TTS).
# Concatenated after common.py for XTTS tasks.
# ---------------------------------------------------------------------------
COQUI_TTS_VERSION = "0.28.0"
XTTS_REPO = "coqui/XTTS-v2"
XTTS_BASE = "/content/xtts_base"
XTTS_SR = 24000
# coqui-tts extras with the G2P packages some languages need.
XTTS_EXTRAS = {"ja": "ja", "ko": "ko", "zh-cn": "zh"}
# XTTS language codes that differ from Whisper's.
XTTS_WHISPER_LANG = {"zh-cn": "zh"}


def xtts_setup(lang, extra_packages=()):
    vs_ensure_ffmpeg()
    extra = XTTS_EXTRAS.get(lang)
    package = f"coqui-tts[{extra}]=={COQUI_TTS_VERSION}" if extra else f"coqui-tts=={COQUI_TTS_VERSION}"
    vs_pip(package, *extra_packages)
    xtts_ensure_torchcodec()


def xtts_ensure_torchcodec():
    """torchaudio >= 2.9 reads and writes audio through torchcodec."""
    import importlib.util

    import torchaudio

    version = tuple(int(x) for x in re.findall(r"\d+", torchaudio.__version__)[:2])
    if version >= (2, 9) and importlib.util.find_spec("torchcodec") is None:
        vs_pip("torchcodec")


def xtts_base_files(names=("model.pth", "config.json", "vocab.json")):
    """Download the released XTTS-v2 files. Returns {name: local path}."""
    from huggingface_hub import hf_hub_download

    os.makedirs(XTTS_BASE, exist_ok=True)
    return {name: hf_hub_download(XTTS_REPO, name, local_dir=XTTS_BASE) for name in names}


def xtts_load(checkpoint, config_path, vocab_path):
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(config_path)
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_path=checkpoint, vocab_path=vocab_path,
                          use_deepspeed=False)
    return model.cuda().eval()


def xtts_speak(model, text, lang, ref_wavs, out_path, temperature=0.75, speed=1.0,
               repetition_penalty=10.0, top_p=0.85, split=True):
    import numpy as np
    import soundfile as sf
    import torch

    if not text.strip():
        raise RuntimeError("The text to speak is empty.")
    with torch.no_grad():
        latent, speaker = model.get_conditioning_latents(audio_path=list(ref_wavs))
        out = model.inference(text, lang, latent, speaker, temperature=temperature, speed=speed,
                              repetition_penalty=repetition_penalty, top_p=top_p,
                              enable_text_splitting=split)
    wav = out["wav"]
    wav = wav.detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav)
    sf.write(out_path, wav.reshape(-1), XTTS_SR, subtype="PCM_16")
    return out_path
