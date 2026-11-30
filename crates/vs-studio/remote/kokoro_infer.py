# ---------------------------------------------------------------------------
# Kokoro text-to-speech with a fitted VoiceStudio voice or a stock voice.
# ---------------------------------------------------------------------------


def vs_main():
    lang = PARAMS["language"]
    with vs_step("setup"):
        kokoro_setup(lang)
    vs_gpu()

    voice = PARAMS["voice"]
    if INPUTS.get("voice"):
        import torch

        model_dir = vs_unzip(INPUTS["voice"], f"{WORK}/voice")
        # A plain tensor, so weights_only loading is enough.
        voice = torch.load(f"{model_dir}/voice.pt", map_location="cpu", weights_only=True).float()
        vs_log("Using the fitted voice")
    else:
        vs_log(f"Using the built-in voice {voice}")

    with vs_step("synthesize"):
        pipe = kokoro_pipeline(lang)
        audio = kokoro_say(pipe, PARAMS["text"], voice, PARAMS["speed"])
        out = kokoro_write(f"{OUT}/output.wav", audio)
        vs_artifact(out, "output.wav", kind="audio", primary=True)
