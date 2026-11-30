# ---------------------------------------------------------------------------
# Seed-VC voice conversion: make a source recording sound like the target
# (a reference clip, or a fine-tuned VoiceStudio voice).
# ---------------------------------------------------------------------------


def seedvc_voice_settings(manifest, mode):
    """(f0_condition, mode) for a job: a trained voice keeps its own model."""
    if manifest:
        trained = manifest.get("mode", mode)
        return bool(manifest.get("f0_condition", SEEDVC_MODELS[trained][1])), trained
    return SEEDVC_MODELS[mode][1], mode


def vs_main():
    with vs_step("setup"):
        seedvc_setup()
    vs_gpu()

    ref = INPUTS.get("ref_audio")
    manifest, checkpoint = None, []
    if INPUTS.get("voice"):
        model_dir = vs_unzip(INPUTS["voice"], f"{WORK}/voice")
        with open(f"{model_dir}/voicestudio.json", encoding="utf-8") as f:
            manifest = json.load(f)
        checkpoint = ["--checkpoint", f"{model_dir}/model.pth", "--config", f"{model_dir}/config.yml"]
        ref = ref or f"{model_dir}/ref.wav"
    if not ref:
        raise RuntimeError("Provide a reference clip or a trained Seed-VC voice.")
    f0, mode = seedvc_voice_settings(manifest, PARAMS["mode"])
    vs_log(f"Model: {mode}")

    source = INPUTS["source"]
    with vs_step("isolate_vocals") as on:
        if on:
            source = vs_isolate_vocals(source)

    with vs_step("convert"):
        sr = 44100 if f0 else 22050
        src_wav = vs_to_wav(source, f"{WORK}/source.wav", sr, loudnorm=False)
        # Seed-VC uses at most 25 s of the reference.
        ref_wav = f"{WORK}/reference.wav"
        vs_run(["ffmpeg", "-y", "-loglevel", "error", "-i", ref, "-t", "25", "-ac", "1",
                "-ar", str(sr), ref_wav])
        out_dir = f"{WORK}/seedvc_out"
        shutil.rmtree(out_dir, ignore_errors=True)
        vs_run([sys.executable, "inference.py", "--source", src_wav, "--target", ref_wav,
                "--output", out_dir, "--diffusion-steps", PARAMS["diffusion_steps"],
                "--length-adjust", PARAMS["length_adjust"],
                "--inference-cfg-rate", PARAMS["cfg_rate"],
                "--f0-condition", seedvc_flag(f0),
                "--auto-f0-adjust", seedvc_flag(PARAMS["auto_f0_adjust"]),
                "--semi-tone-shift", PARAMS["pitch"] if f0 else 0,
                "--fp16", seedvc_flag(PARAMS["fp16"]), *checkpoint], cwd=SEEDVC_DIR)
        produced = sorted(glob.glob(f"{out_dir}/vc_*.wav"), key=os.path.getmtime)
        if not produced:
            raise RuntimeError("Seed-VC wrote no output file.")
        out = f"{OUT}/converted.wav"
        shutil.move(produced[-1], out)
        vs_artifact(out, "converted.wav", kind="audio", primary=True)
