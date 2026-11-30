# ---------------------------------------------------------------------------
# Shared Kokoro-82M setup. Concatenated after common.py for Kokoro tasks.
# ---------------------------------------------------------------------------
KOKORO_VERSION = "0.9.4"
KOKORO_REPO = "hexgrad/Kokoro-82M"
KOKORO_SR = 24000
# Extra grapheme-to-phoneme packages; the other languages use espeak-ng.
KOKORO_EXTRAS = {"ja": "misaki[ja]", "zh": "misaki[zh]"}
# Short sentences used to compare voices (speaker similarity is text-independent).
KOKORO_PROBES = {
    "en-us": ["The quick brown fox jumps over the lazy dog.",
              "Could you tell me the way to the station, please?"],
    "en-gb": ["The quick brown fox jumps over the lazy dog.",
              "Could you tell me the way to the station, please?"],
    "es": ["Hola, hoy hace muy buen tiempo para pasear.",
           "\u00bfPodr\u00eda decirme c\u00f3mo llegar a la estaci\u00f3n?"],
    "fr-fr": ["Bonjour, il fait tr\u00e8s beau aujourd'hui.",
              "Pourriez-vous m'indiquer le chemin de la gare ?"],
    "hi": ["\u0928\u092e\u0938\u094d\u0924\u0947, \u0906\u091c \u092e\u094c\u0938\u092e \u092c\u0939\u0941\u0924 "
           "\u0905\u091a\u094d\u091b\u093e \u0939\u0948\u0964",
           "\u0915\u094d\u092f\u093e \u0906\u092a \u092e\u0941\u091d\u0947 \u0938\u094d\u091f\u0947\u0936\u0928 "
           "\u0915\u093e \u0930\u093e\u0938\u094d\u0924\u093e \u092c\u0924\u093e \u0938\u0915\u0924\u0947 \u0939\u0948\u0902?"],
    "it": ["Ciao, oggi \u00e8 una bellissima giornata.",
           "Mi sa dire come arrivare alla stazione?"],
    "pt-br": ["Ol\u00e1, hoje o dia est\u00e1 muito bonito.",
              "Voc\u00ea pode me dizer como chegar \u00e0 esta\u00e7\u00e3o?"],
    "ja": ["\u3053\u3093\u306b\u3061\u306f\u3002\u4eca\u65e5\u306f\u3068\u3066\u3082\u3044\u3044\u5929\u6c17\u3067\u3059\u306d\u3002",
           "\u99c5\u307e\u3067\u306e\u9053\u3092\u6559\u3048\u3066\u3044\u305f\u3060\u3051\u307e\u3059\u304b\u3002"],
    "zh": ["\u4f60\u597d\uff0c\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u4e00\u8d77\u53bb\u516c\u56ed\u6563\u6b65\u5427\u3002",
           "\u8bf7\u95ee\u53bb\u706b\u8f66\u7ad9\u600e\u4e48\u8d70\uff1f"],
}


def kokoro_setup(lang, extra_packages=()):
    vs_ensure_ffmpeg()
    if shutil.which("espeak-ng") is None:
        vs_run(["bash", "-c", "apt-get -qq update && apt-get -qq install -y espeak-ng"])
    packages = [f"kokoro=={KOKORO_VERSION}", "soundfile", *extra_packages]
    if lang in KOKORO_EXTRAS:
        packages.append(KOKORO_EXTRAS[lang])
    vs_pip(*packages)


def kokoro_pipeline(lang):
    from kokoro import KPipeline

    return KPipeline(lang_code=lang, repo_id=KOKORO_REPO, device="cuda")


def kokoro_say(pipe, text, voice, speed=1.0):
    """Speak `text` with a stock voice name, a .pt path or a CPU style tensor."""
    import numpy as np

    parts = []
    for _, _, audio in pipe(text, voice=voice, speed=speed):
        if audio is not None:
            parts.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
    if not parts:
        raise RuntimeError("Kokoro produced no audio. Check that the text is not empty.")
    return np.concatenate(parts)


def kokoro_write(path, audio):
    import soundfile as sf

    sf.write(path, audio, KOKORO_SR, subtype="PCM_16")
    return path
