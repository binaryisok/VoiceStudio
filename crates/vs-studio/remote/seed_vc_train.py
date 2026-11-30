# ---------------------------------------------------------------------------
# Seed-VC fine-tuning on one speaker (train.py from Plachtaa/seed-vc).
# ---------------------------------------------------------------------------
VOICE = CONFIG["voice_slug"]
DATASET_DIR = f"{WORK}/seedvc_dataset"
MIN_CLIP_SECONDS = 1.5  # Seed-VC's loader skips clips under 1 s


def seedvc_keep_clips(durations, min_seconds=MIN_CLIP_SECONDS):
    """durations: {path: seconds}. Paths long enough to train on, in order."""
    return sorted(path for path, seconds in durations.items() if seconds >= min_seconds)


def seedvc_pick_reference(durations, ideal=10.0):
    return min(sorted(durations), key=lambda path: abs(durations[path] - ideal))


def vs_main():
    import soundfile as sf

    with vs_step("setup"):
        seedvc_setup()
    vs_gpu()
    preset, f0 = SEEDVC_MODELS[PARAMS["mode"]]

    audio = INPUTS["audio"]
    with vs_step("isolate_vocals") as on:
        if on:
            audio = vs_isolate_vocals(audio)

    with vs_step("prepare_dataset"):
        shutil.rmtree(DATASET_DIR, ignore_errors=True)
        os.makedirs(DATASET_DIR, exist_ok=True)
        full = vs_to_wav(audio, f"{WORK}/seedvc_full.wav", 44100, loudnorm=True)
        vs_run(["ffmpeg", "-y", "-loglevel", "error", "-i", full, "-f", "segment",
                "-segment_time", str(PARAMS["clip_seconds"]), "-c:a", "pcm_s16le",
                f"{DATASET_DIR}/clip_%05d.wav"])
        durations = {p: sf.info(p).duration for p in glob.glob(f"{DATASET_DIR}/clip_*.wav")}
        keep = set(seedvc_keep_clips(durations))
        for path in durations:
            if path not in keep:
                os.remove(path)
        durations = {p: d for p, d in durations.items() if p in keep}
        if not durations:
            raise RuntimeError("The training audio is too short. Provide at least a few seconds of audio.")
        vs_log(f"{len(durations)} clips, {sum(durations.values()) / 60:.1f} min of audio")
        ref = seedvc_pick_reference(durations)
        shutil.copy2(ref, f"{OUT}/ref.wav")

    run_dir = f"{SEEDVC_DIR}/runs/{VOICE}"
    with vs_step("train"):
        shutil.rmtree(run_dir, ignore_errors=True)
        vs_run([sys.executable, "train.py", "--config", preset, "--dataset-dir", DATASET_DIR,
                "--run-name", VOICE, "--batch-size", PARAMS["batch_size"],
                "--max-steps", PARAMS["max_steps"], "--max-epochs", 100000,
                "--save-every", PARAMS["save_every"], "--num-workers", 0],
               cwd=SEEDVC_DIR, step="train", progress_re=r"step (\d+), loss",
               total=PARAMS["max_steps"])

    with vs_step("package"):
        weights = f"{run_dir}/ft_model.pth"
        config = f"{run_dir}/{os.path.basename(preset)}"
        if not os.path.exists(weights):
            raise RuntimeError(f"Training wrote no final model in {run_dir}")
        manifest = {"framework": "seed_vc", "voice": VOICE, "mode": PARAMS["mode"],
                    "f0_condition": f0, "seedvc_version": PARAMS["seedvc_version"],
                    "steps": PARAMS["max_steps"], "clips": len(durations)}
        with open(f"{OUT}/voicestudio.json", "w") as f:
            json.dump(manifest, f, indent=2)
        zip_path = vs_zip(f"{OUT}/{VOICE}_seedvc.zip", [
            (weights, "model.pth"), (config, "config.yml"), (f"{OUT}/ref.wav", "ref.wav"),
            (f"{OUT}/voicestudio.json", "voicestudio.json"),
        ])
        vs_artifact(zip_path, kind="model", primary=True)
