# ---------------------------------------------------------------------------
# RVC voice model training with Applio.
# ---------------------------------------------------------------------------
VOICE = CONFIG["voice_slug"]


def _final_weights(exp_dir):
    cands = [p for p in glob.glob(f"{exp_dir}/*.pth")
             if not os.path.basename(p).startswith(("G_", "D_"))]
    if not cands:
        raise RuntimeError(f"Training produced no voice weights in {exp_dir}")

    def epoch_of(p):
        m = re.search(r"_(\d+)e_", os.path.basename(p))
        return int(m.group(1)) if m else -1

    return max(cands, key=lambda p: (epoch_of(p), os.path.getmtime(p)))


def _transcribe_dataset(clips, full_wav):
    """Whisper transcripts of the training audio, saved for review (RVC itself needs none)."""
    model = vs_whisper(PARAMS["whisper_model"])
    rows = []
    if clips:
        texts, _ = vs_transcribe_clips(model, [p for p, _ in clips], vs_language())
        rows = [(os.path.basename(p), 0.0, d, t) for (p, d), t in zip(clips, texts)]
    else:
        segments, info = model.transcribe(full_wav, language=vs_language(), vad_filter=True,
                                          beam_size=5)
        vs_log(f"Detected language: {info.language}")
        for seg in segments:
            rows.append((os.path.basename(full_wav), round(seg.start, 2), round(seg.end, 2),
                         seg.text.strip()))
            if info.duration:
                vs_progress("transcribe", seg.end / info.duration)
    del model
    vs_free_gpu()
    path = f"{OUT}/transcripts.csv"
    with open(path, "w", encoding="utf-8") as f:
        f.write("file|start|end|text\n")
        for name, start, end, text in rows:
            f.write(f"{name}|{start}|{end}|{text.replace('|', ' ')}\n")
    vs_artifact(path, "transcripts.csv", kind="file")


def _quality_report(full_wav, weights, index):
    """Convert an excerpt of the training audio with the new model and score it."""
    src = f"{WORK}/quality_source.wav"
    vs_run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "30", "-i", full_wav, "-t", "12",
            "-ac", "1", "-ar", "44100", src])
    if os.path.getsize(src) < 44100:  # shorter than 30 s: use the start instead
        vs_run(["ffmpeg", "-y", "-loglevel", "error", "-i", full_wav, "-t", "12", "-ac", "1",
                "-ar", "44100", src])
    out = f"{OUT}/quality_converted.wav"
    args = ["infer", "--input-path", src, "--output-path", out, "--pth-path", weights,
            "--pitch", 0, "--f0-method", PARAMS["f0_method"], "--export-format", "WAV"]
    if os.path.exists(index):
        args += ["--index-path", index, "--index-rate", 0.3]
    else:
        args += ["--index-path", "", "--index-rate", 0]
    rvc_core(*args)
    vs_artifact(out, "quality_converted.wav", kind="audio")
    refs = sorted(glob.glob(f"{APPLIO_LOGS}/{VOICE}/sliced_audios/*.wav")) or [full_wav]
    vs_quality_report(out, refs, reference_audio=src, language=vs_language())


def vs_main():
    with vs_step("setup"):
        rvc_setup()
    vs_gpu()
    sr = PARAMS["sample_rate"]
    cores = str(max(1, (os.cpu_count() or 2)))

    audio = INPUTS["audio"]
    with vs_step("isolate_vocals") as on:
        if on:
            audio = vs_isolate_vocals(audio)

    with vs_step("denoise") as on:
        if on:
            audio = vs_denoise(audio, f"{WORK}/denoised.wav", int(sr), PARAMS["denoise_strength"])

    dataset = f"{WORK}/rvc_dataset"
    full_wav = f"{WORK}/rvc_full.wav"
    with vs_step("prepare_dataset"):
        shutil.rmtree(dataset, ignore_errors=True)
        os.makedirs(dataset, exist_ok=True)
        vs_to_wav(audio, full_wav, int(sr), loudnorm=PARAMS["loudnorm"])
        shutil.copy2(full_wav, f"{dataset}/{VOICE}.wav")

    clips = None
    with vs_step("slice_silence") as on:
        if on:
            os.remove(f"{dataset}/{VOICE}.wav")
            clips = vs_slice_on_silence(full_wav, dataset, VOICE, PARAMS["silence_threshold_db"],
                                        PARAMS["min_silence_seconds"], PARAMS["min_clip_seconds"],
                                        PARAMS["max_clip_seconds"])

    with vs_step("transcribe") as on:
        if on:
            _transcribe_dataset(clips, full_wav)

    with vs_step("preprocess"):
        rvc_core("preprocess", "--model-name", VOICE, "--dataset-path", dataset,
                 "--sample-rate", sr, "--cpu-cores", cores, "--cut-preprocess", "Automatic")

    with vs_step("extract"):
        rvc_core("extract", "--model-name", VOICE, "--f0-method", PARAMS["f0_method"],
                 "--cpu-cores", cores, "--gpu", "0", "--sample-rate", sr,
                 "--embedder-model", "contentvec")

    with vs_step("train"):
        rvc_core("train", "--model-name", VOICE, "--save-every-epoch", PARAMS["save_every_epoch"],
                 "--total-epoch", PARAMS["epochs"], "--sample-rate", sr,
                 "--batch-size", PARAMS["batch_size"], "--gpu", "0", "--vocoder", "HiFi-GAN",
                 "--index-algorithm", "Auto", "--save-only-latest",
                 step="train", progress_re=r"epoch=(\d+)", total=PARAMS["epochs"])

    exp = f"{APPLIO_LOGS}/{VOICE}"
    index = f"{exp}/{VOICE}.index"
    with vs_step("package"):
        weights = _final_weights(exp)
        files = [(weights, "model.pth")]
        if os.path.exists(index):
            files.append((index, "model.index"))
        else:
            vs_log("No .index file was produced; the model still works with index rate 0.")
        manifest = {"framework": "rvc", "voice": VOICE, "engine": "Applio",
                    "applio_version": PARAMS["applio_version"], "sample_rate": int(sr),
                    "epochs": PARAMS["epochs"], "weights": os.path.basename(weights)}
        with open(f"{OUT}/voicestudio.json", "w") as f:
            json.dump(manifest, f, indent=2)
        files.append((f"{OUT}/voicestudio.json", "voicestudio.json"))
        zip_path = vs_zip(f"{OUT}/{VOICE}_rvc.zip", files)
        vs_artifact(zip_path, kind="model", primary=True)

    # After packaging, so a failed check never costs the trained model.
    with vs_best_effort("quality_report") as on:
        if on:
            _quality_report(full_wav, weights, index)
