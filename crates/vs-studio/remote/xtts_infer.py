# ---------------------------------------------------------------------------
# XTTS-v2 text-to-speech: a fine-tuned VoiceStudio voice, or zero-shot cloning
# from a reference clip with the released model.
# ---------------------------------------------------------------------------


def vs_main():
    lang = PARAMS["language"]
    with vs_step("setup"):
        xtts_setup(lang, extra_packages=("spacy",))
    vs_gpu()

    ref_audio = INPUTS.get("ref_audio")
    if INPUTS.get("voice"):
        model_dir = vs_unzip(INPUTS["voice"], f"{WORK}/voice")
        files = {"model.pth": f"{model_dir}/model.pth", "config.json": f"{model_dir}/config.json",
                 "vocab.json": f"{model_dir}/vocab.json"}
        ref_audio = ref_audio or f"{model_dir}/ref.wav"
    elif ref_audio:
        files = xtts_base_files()
    else:
        raise RuntimeError("Provide a reference clip or a trained XTTS-v2 voice.")

    if INPUTS.get("ref_audio"):
        clip = f"{WORK}/ref_22k.wav"
        # XTTS conditions on at most 30 s of reference audio.
        vs_run(["ffmpeg", "-y", "-loglevel", "error", "-i", ref_audio, "-t", "30", "-ac", "1",
                "-ar", "22050", clip])
        ref_audio = clip

    with vs_step("synthesize"):
        model = xtts_load(files["model.pth"], files["config.json"], files["vocab.json"])
        out = xtts_speak(model, PARAMS["text"], lang, [ref_audio], f"{OUT}/output.wav",
                         temperature=PARAMS["temperature"], speed=PARAMS["speed"],
                         repetition_penalty=PARAMS["repetition_penalty"], top_p=PARAMS["top_p"],
                         split=PARAMS["split_sentences"])
        vs_artifact(out, "output.wav", kind="audio", primary=True)
