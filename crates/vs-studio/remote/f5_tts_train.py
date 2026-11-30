# ---------------------------------------------------------------------------
# F5-TTS fine-tuning pipeline (adapted from NoteBook/F5_TTS_G4_Voice_Cloning.ipynb)
# ---------------------------------------------------------------------------
F5_DIR = "/content/F5-TTS"
VOICE = CONFIG["voice_slug"]
DATASET_DIR = f"{WORK}/dataset"
WAV_DIR = f"{DATASET_DIR}/wavs"
METADATA = f"{DATASET_DIR}/metadata.csv"


def _auto_hparams(gpu):
    """Scale batch sizes to the GPU's VRAM (values from the reference notebook)."""
    v = gpu["vram_gb"]
    if v > 70:
        return {"whisper_batch": 64, "batch_frames": 49152, "max_samples": 128}
    if v >= 35:
        return {"whisper_batch": 32, "batch_frames": 24576, "max_samples": 64}
    if v >= 20:
        return {"whisper_batch": 16, "batch_frames": 12000, "max_samples": 32}
    return {"whisper_batch": 8, "batch_frames": 4800, "max_samples": 16}  # T4 16 GB


def _setup():
    vs_ensure_ffmpeg()
    vs_git_clone("https://github.com/SWivid/F5-TTS.git", F5_DIR, PARAMS["f5_version"])
    # Keep Colab's preinstalled CUDA PyTorch build: install deps without letting
    # pip pull a different torch.
    vs_pip("nvidia-cublas-cu12", "nvidia-cudnn-cu12", "torchdiffeq", "faster-whisper", "pydub",
           "accelerate", "datasets<3.2.0", "ema-pytorch", "hydra-core", "jieba", "librosa",
           "matplotlib", "pypinyin", "safetensors", "soundfile", "tomli", "tqdm", "transformers",
           "unidecode", "vocos", "wandb", "x-transformers", "cached-path")
    vs_pip("--no-deps", "rjieba", "bitsandbytes", "transformers_stream_generator")
    vs_pip("--no-deps", "-e", F5_DIR)
    trainer = f"{F5_DIR}/src/f5_tts/model/trainer.py"
    src = open(trainer).read().replace("num_workers=16", "num_workers=8")
    open(trainer, "w").write(src)


def _write_metadata(rows):
    if len(rows) < 10:
        raise RuntimeError(f"Only {len(rows)} usable clips found. Provide more (or cleaner) speech audio.")
    with open(METADATA, "w", encoding="utf-8") as f:
        f.write("audio_file|text\n")
        for p, t, _ in rows:
            f.write(f"{p}|{t.replace('|', ' ')}\n")
    minutes = sum(r[2] for r in rows) / 60
    vs_log(f"Wrote {len(rows)} clips ({minutes:.1f} min of speech)")


def _slice_on_silence(clean_wav):
    """Optional: cut clips at silences instead of at Whisper segment boundaries."""
    shutil.rmtree(DATASET_DIR, ignore_errors=True)
    return vs_slice_on_silence(clean_wav, WAV_DIR, VOICE, PARAMS["silence_threshold_db"],
                               PARAMS["min_silence_seconds"], PARAMS["min_clip_seconds"],
                               PARAMS["max_clip_seconds"])


def _transcribe_clips(clips):
    """Whisper transcript for each clip cut on silence."""
    model = vs_whisper(PARAMS["whisper_model"])
    texts, language = vs_transcribe_clips(model, [p for p, _ in clips], vs_language())
    rows = [(p, t, d) for (p, d), t in zip(clips, texts) if t]
    _write_metadata(rows)
    del model
    vs_free_gpu()
    return rows, language


def _transcribe_and_slice(clean_wav, gpu, hp):
    """Whisper large-v3-turbo + Silero VAD -> 2-15 s utterances with transcripts."""
    import librosa
    import soundfile as sf
    from faster_whisper import BatchedInferencePipeline

    shutil.rmtree(DATASET_DIR, ignore_errors=True)
    os.makedirs(WAV_DIR, exist_ok=True)
    audio16, _ = librosa.load(clean_wav, sr=16000, mono=True)
    full, sr = sf.read(clean_wav, dtype="int16")
    total = len(audio16) / 16000.0

    model = vs_whisper(PARAMS["whisper_model"])
    pipe = BatchedInferencePipeline(model=model)
    segments, info = pipe.transcribe(audio16, batch_size=hp["whisper_batch"], language=vs_language(),
                                     vad_filter=True, beam_size=5)
    vs_log(f"Detected language: {info.language}")

    min_len, max_len = PARAMS["min_clip_seconds"], PARAMS["max_clip_seconds"]
    clips, cur = [], None
    for seg in segments:
        vs_progress("transcribe", seg.end / total if total else 0)
        text = seg.text.strip()
        if not text:
            continue
        if cur and (seg.end - cur["start"] <= max_len) and (cur["end"] - cur["start"] < min_len or
                                                             seg.start - cur["end"] < 0.3):
            cur["end"], cur["text"] = seg.end, cur["text"] + " " + text
        else:
            if cur:
                clips.append(cur)
            cur = {"start": seg.start, "end": seg.end, "text": text}
    if cur:
        clips.append(cur)

    rows = []
    for i, c in enumerate(clips):
        dur = c["end"] - c["start"]
        if dur < min_len or dur > max_len:
            continue
        a = int(max(0, c["start"] - 0.05) * sr)
        b = int(min(total, c["end"] + 0.1) * sr)
        path = f"{WAV_DIR}/{VOICE}_{i:05d}.wav"
        sf.write(path, full[a:b], sr, subtype="PCM_16")
        rows.append((os.path.abspath(path), c["text"], dur))
    _write_metadata(rows)
    del model, pipe
    vs_free_gpu()
    return rows, info.language


def _pick_reference(rows):
    best = min(rows, key=lambda r: abs(r[2] - 8.0))
    return best[0], best[1]


def _latest_ckpt():
    ck_dir = f"{F5_DIR}/ckpts/{VOICE}"
    last = f"{ck_dir}/model_last.pt"
    if os.path.exists(last):
        return last
    numbered = glob.glob(f"{ck_dir}/model_*.pt")
    if not numbered:
        raise RuntimeError(f"No checkpoints were written to {ck_dir}")
    return max(numbered, key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0))


def _export_weights(ckpt, dst, half):
    """Keep only the EMA weights (what inference loads); drops optimizer state."""
    import torch

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    ema = state.get("ema_model_state_dict", state)
    if half:
        ema = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in ema.items()}
    torch.save({"ema_model_state_dict": ema}, dst)
    return dst


def _render_sample(model_pt, vocab, ref_wav, ref_text, name):
    vs_run(["f5-tts_infer-cli", "--model", "F5TTS_v1_Base", "--ckpt_file", model_pt,
            "--vocab_file", vocab, "--ref_audio", ref_wav, "--ref_text", ref_text,
            "--gen_text", PARAMS["sample_text"], "--output_dir", OUT,
            "--output_file", name, "--nfe_step", "32"], cwd=F5_DIR)
    return f"{OUT}/{name}"


def vs_main():
    with vs_step("setup") as on:
        if on:
            _setup()
    gpu = vs_gpu()
    hp = _auto_hparams(gpu)
    if PARAMS["batch_frames"] > 0:
        hp["batch_frames"] = PARAMS["batch_frames"]
    if PARAMS["max_samples"] > 0:
        hp["max_samples"] = PARAMS["max_samples"]

    audio = INPUTS["audio"]
    with vs_step("isolate_vocals") as on:
        if on:
            audio = vs_isolate_vocals(audio)

    with vs_step("denoise") as on:
        if on:
            audio = vs_denoise(audio, f"{WORK}/denoised.wav", 24000, PARAMS["denoise_strength"])

    clean = f"{WORK}/clean_24k.wav"
    with vs_step("normalize") as on:
        vs_to_wav(audio, clean, 24000, loudnorm=True)

    clips = None
    with vs_step("slice_silence") as on:
        if on:
            clips = _slice_on_silence(clean)

    with vs_step("transcribe"):
        if clips is None:
            rows, language = _transcribe_and_slice(clean, gpu, hp)
        else:
            rows, language = _transcribe_clips(clips)

    data_dir = f"{F5_DIR}/data/{VOICE}_pinyin"
    with vs_step("prepare"):
        shutil.rmtree(data_dir, ignore_errors=True)
        vs_run([sys.executable, f"{F5_DIR}/src/f5_tts/train/datasets/prepare_csv_wavs.py",
                METADATA, data_dir], cwd=F5_DIR)

    with vs_step("train"):
        precision = "bf16" if gpu["bf16"] else "fp16"
        epochs = PARAMS["epochs"]
        vs_run([
            "accelerate", "launch", f"--mixed_precision={precision}", "--num_processes=1",
            "--num_machines=1", "--dynamo_backend=no",
            "src/f5_tts/train/finetune_cli.py",
            "--exp_name", "F5TTS_v1_Base", "--dataset_name", VOICE, "--tokenizer", "pinyin",
            "--finetune", "--learning_rate", str(PARAMS["learning_rate"]),
            "--batch_size_per_gpu", str(hp["batch_frames"]), "--batch_size_type", "frame",
            "--max_samples", str(hp["max_samples"]), "--grad_accumulation_steps", "1",
            "--max_grad_norm", "1.0", "--epochs", str(epochs),
            "--num_warmup_updates", str(PARAMS["warmup_updates"]),
            "--save_per_updates", str(PARAMS["save_per_updates"]),
            "--last_per_updates", str(PARAMS["save_per_updates"]),
            "--keep_last_n_checkpoints", "2",
        ], cwd=F5_DIR, step="train", progress_re=r"Epoch (\d+)/(\d+)")

    ref_wav, ref_text = _pick_reference(rows)
    ckpt = _latest_ckpt()
    model_pt = f"{OUT}/model.pt"
    _export_weights(ckpt, model_pt, PARAMS["export_fp16"])
    vocab = f"{data_dir}/vocab.txt"

    with vs_step("sample") as on:
        if on:
            _render_sample(model_pt, vocab, ref_wav, ref_text, "sample.wav")
            vs_artifact(f"{OUT}/sample.wav", "sample.wav", kind="audio")

    with vs_step("package"):
        shutil.copy2(ref_wav, f"{OUT}/ref.wav")
        with open(f"{OUT}/ref.txt", "w", encoding="utf-8") as f:
            f.write(ref_text)
        manifest = {"framework": "f5_tts", "voice": VOICE, "base_model": "F5TTS_v1_Base",
                    "tokenizer": "pinyin", "checkpoint": os.path.basename(ckpt),
                    "clips": len(rows), "epochs": PARAMS["epochs"], "gpu": gpu}
        with open(f"{OUT}/voicestudio.json", "w") as f:
            json.dump(manifest, f, indent=2)
        zip_path = vs_zip(f"{OUT}/{VOICE}_f5tts.zip", [
            (model_pt, "model.pt"), (vocab, "vocab.txt"), (f"{OUT}/ref.wav", "ref.wav"),
            (f"{OUT}/ref.txt", "ref.txt"), (f"{OUT}/voicestudio.json", "voicestudio.json"),
        ])
        vs_artifact(zip_path, kind="model", primary=True)

    # After packaging, so a failed check never costs the trained model.
    with vs_best_effort("quality_report") as on:
        if on:
            sample = f"{OUT}/sample.wav"
            if not os.path.exists(sample):
                sample = _render_sample(model_pt, vocab, ref_wav, ref_text, "quality_sample.wav")
                vs_artifact(sample, "quality_sample.wav", kind="audio")
            vs_quality_report(sample, [r[0] for r in rows if r[0] != ref_wav],
                              reference_text=PARAMS["sample_text"], language=language)
