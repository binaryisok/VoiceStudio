# ---------------------------------------------------------------------------
# XTTS-v2 fine-tuning (GPT part), following coqui-tts' xtts_ft_demo recipe.
# The trainer runs in a child process that reads its settings from a JSON
# file, so no user text is ever pasted into code.
# ---------------------------------------------------------------------------
VOICE = CONFIG["voice_slug"]
DATASET_DIR = f"{WORK}/xtts_dataset"
WAV_DIR = f"{DATASET_DIR}/wavs"
TRAIN_DIR = f"{WORK}/xtts_run"
XTTS_DATA_SR = 22050

XTTS_TRAINER = r'''
import json
import sys

from trainer import Trainer, TrainerArgs
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.configs.xtts_config import XttsAudioConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig

with open(sys.argv[1], encoding="utf-8") as f:
    a = json.load(f)
dataset = BaseDatasetConfig(formatter="coqui", dataset_name="voicestudio", path=a["dataset_dir"],
                            meta_file_train="metadata_train.csv", meta_file_val="metadata_eval.csv",
                            language=a["language"])
model_args = GPTArgs(
    max_conditioning_length=132300, min_conditioning_length=66150, debug_loading_failures=False,
    max_wav_length=255995, max_text_length=200, mel_norm_file=a["mel_stats"],
    dvae_checkpoint=a["dvae"], xtts_checkpoint=a["checkpoint"], tokenizer_file=a["vocab"],
    gpt_num_audio_tokens=1026, gpt_start_audio_token=1024, gpt_stop_audio_token=1025,
    gpt_use_masking_gt_prompt_approach=True, gpt_use_perceiver_resampler=True,
)
config = GPTTrainerConfig(
    epochs=a["epochs"], output_path=a["output_dir"], model_args=model_args,
    run_name="voicestudio_xtts", project_name="voicestudio", dashboard_logger="tensorboard",
    audio=XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000),
    datasets=[dataset], batch_size=a["batch_size"], batch_group_size=48,
    eval_batch_size=a["batch_size"], num_loader_workers=2, eval_split_max_size=256,
    print_step=25, plot_step=100, log_model_step=100, save_step=100000, save_n_checkpoints=1,
    save_checkpoints=True, print_eval=False, optimizer="AdamW", optimizer_wd_only_on_weights=True,
    optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
    lr=a["learning_rate"], lr_scheduler="MultiStepLR",
    lr_scheduler_params={"milestones": [900000, 2700000, 5400000], "gamma": 0.5, "last_epoch": -1},
    test_sentences=[],
)
model = GPTTrainer(config)
train_samples, eval_samples = load_tts_samples(config, eval_split=True,
                                               eval_split_max_size=config.eval_split_max_size,
                                               eval_split_size=config.eval_split_size)
trainer = Trainer(TrainerArgs(restore_path=None, skip_train_epoch=False, start_with_eval=False,
                              grad_accum_steps=a["grad_accum"]),
                  config, output_path=a["output_dir"], model=model,
                  train_samples=train_samples, eval_samples=eval_samples)
trainer.fit()
'''


def xtts_group_segments(segments, min_len, max_len, gap=0.3):
    """Merge Whisper segments [(start, end, text)] into clips of min_len..max_len seconds."""
    clips, cur = [], None
    for start, end, text in segments:
        text = " ".join(str(text).split())
        if not text:
            continue
        if cur and end - cur["start"] <= max_len and (
                cur["end"] - cur["start"] < min_len or start - cur["end"] < gap):
            cur["end"], cur["text"] = end, cur["text"] + " " + text
        else:
            if cur:
                clips.append(cur)
            cur = {"start": start, "end": end, "text": text}
    if cur:
        clips.append(cur)
    return [c for c in clips if min_len <= c["end"] - c["start"] <= max_len]


def xtts_metadata_row(audio_file, text, speaker):
    """One coqui-format row; the separator and line breaks cannot appear in fields."""
    clean = [" ".join(str(v).replace("|", " ").split()) for v in (audio_file, text, speaker)]
    return "|".join(clean) + "\n"


def xtts_split(rows, every=10):
    """Hold out every `every`-th clip (at least one) for evaluation."""
    if len(rows) < 2:
        raise RuntimeError("Need at least 2 clips to fine-tune XTTS-v2.")
    held = [r for i, r in enumerate(rows) if i % every == every - 1] or [rows[-1]]
    return [r for r in rows if r not in held], held


def _preload_cuda_libs():
    # ctranslate2 (faster-whisper) needs the CUDA 12 cuBLAS / cuDNN shared libs.
    import ctypes

    for lib in ["libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"]:
        hits = glob.glob(f"/usr/local/lib/python3.*/dist-packages/nvidia/*/lib/{lib}")
        if hits:
            ctypes.CDLL(hits[0], mode=ctypes.RTLD_GLOBAL)


def _transcribe(clean_wav, lang):
    import gc

    import soundfile as sf
    import torch
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    _preload_cuda_libs()
    shutil.rmtree(DATASET_DIR, ignore_errors=True)
    os.makedirs(WAV_DIR, exist_ok=True)
    full, sr = sf.read(clean_wav, dtype="int16")
    total = len(full) / float(sr)
    model = WhisperModel(PARAMS["whisper_model"], device="cuda", compute_type="float16")
    pipe = BatchedInferencePipeline(model=model)
    segments, _ = pipe.transcribe(clean_wav, batch_size=8, vad_filter=True, beam_size=5,
                                  language=XTTS_WHISPER_LANG.get(lang, lang))
    found = []
    for seg in segments:
        vs_progress("transcribe", seg.end / total if total else 0)
        found.append((seg.start, seg.end, seg.text))
    clips = xtts_group_segments(found, PARAMS["min_clip_seconds"], PARAMS["max_clip_seconds"])
    rows = []
    for i, c in enumerate(clips):
        a = int(max(0.0, c["start"] - 0.05) * sr)
        b = int(min(total, c["end"] + 0.1) * sr)
        name = f"wavs/{VOICE}_{i:05d}.wav"
        sf.write(f"{DATASET_DIR}/{name}", full[a:b], sr, subtype="PCM_16")
        rows.append((name, c["text"], c["end"] - c["start"]))
    del model, pipe
    gc.collect()
    torch.cuda.empty_cache()
    if len(rows) < 10:
        raise RuntimeError(f"Only {len(rows)} usable clips found. Provide more (or cleaner) speech audio.")
    train, held = xtts_split(rows)
    for file_name, part in (("metadata_train.csv", train), ("metadata_eval.csv", held)):
        with open(f"{DATASET_DIR}/{file_name}", "w", encoding="utf-8") as f:
            f.write("audio_file|text|speaker_name\n")
            for name, text, _ in part:
                f.write(xtts_metadata_row(name, text, VOICE))
    vs_log(f"Wrote {len(rows)} clips ({sum(r[2] for r in rows) / 60:.1f} min of speech)")
    return rows


def _best_checkpoint():
    found = glob.glob(f"{TRAIN_DIR}/**/best_model.pth", recursive=True)
    if not found:
        found = glob.glob(f"{TRAIN_DIR}/**/checkpoint_*.pth", recursive=True)
    if not found:
        raise RuntimeError(f"Training wrote no checkpoint under {TRAIN_DIR}")
    return max(found, key=os.path.getmtime)


def _export_weights(ckpt, dst):
    """Keep the model weights in fp16; drops the optimizer and the DVAE (inference skips it)."""
    import torch

    state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    skip = ("dvae.", "xtts.dvae.", "torch_mel_spectrogram", "xtts.torch_mel_spectrogram")
    weights = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()
               if torch.is_tensor(v) and not k.startswith(skip)}
    torch.save({"model": weights, "config": {}}, dst)
    return dst


def vs_main():
    lang = PARAMS["language"]
    with vs_step("setup"):
        xtts_setup(lang, extra_packages=("nvidia-cublas-cu12", "nvidia-cudnn-cu12", "faster-whisper",
                                         "tensorboard"))
    vs_gpu()

    audio = INPUTS["audio"]
    with vs_step("isolate_vocals") as on:
        if on:
            audio = vs_isolate_vocals(audio)

    clean = f"{WORK}/clean_22k.wav"
    with vs_step("normalize"):
        vs_to_wav(audio, clean, XTTS_DATA_SR, loudnorm=True)

    with vs_step("transcribe"):
        rows = _transcribe(clean, lang)

    base = xtts_base_files(("model.pth", "config.json", "vocab.json", "dvae.pth", "mel_stats.pth"))
    with vs_step("train"):
        shutil.rmtree(TRAIN_DIR, ignore_errors=True)
        os.makedirs(TRAIN_DIR, exist_ok=True)
        args = {"dataset_dir": DATASET_DIR, "output_dir": TRAIN_DIR, "language": lang,
                "epochs": PARAMS["epochs"], "batch_size": PARAMS["batch_size"],
                "grad_accum": PARAMS["grad_accum"], "learning_rate": PARAMS["learning_rate"],
                "checkpoint": base["model.pth"], "vocab": base["vocab.json"],
                "dvae": base["dvae.pth"], "mel_stats": base["mel_stats.pth"]}
        args_path = f"{WORK}/xtts_train_args.json"
        with open(args_path, "w", encoding="utf-8") as f:
            json.dump(args, f)
        program = f"{WORK}/xtts_trainer.py"
        with open(program, "w", encoding="utf-8") as f:
            f.write(XTTS_TRAINER)
        vs_run([sys.executable, program, args_path], cwd=WORK, step="train",
               progress_re=r"EPOCH: (\d+)/", total=PARAMS["epochs"])

    ckpt = _best_checkpoint()
    model_pth = _export_weights(ckpt, f"{OUT}/model.pth")
    ref = min(rows, key=lambda r: abs(r[2] - 8.0))
    shutil.copy2(f"{DATASET_DIR}/{ref[0]}", f"{OUT}/ref.wav")

    with vs_step("sample") as on:
        if on:
            model = xtts_load(model_pth, base["config.json"], base["vocab.json"])
            xtts_speak(model, PARAMS["sample_text"], lang, [f"{OUT}/ref.wav"], f"{OUT}/sample.wav")
            vs_artifact(f"{OUT}/sample.wav", "sample.wav", kind="audio")

    with vs_step("package"):
        manifest = {"framework": "xtts_v2", "voice": VOICE, "coqui_tts_version": COQUI_TTS_VERSION,
                    "language": lang, "checkpoint": os.path.basename(ckpt), "clips": len(rows),
                    "epochs": PARAMS["epochs"]}
        with open(f"{OUT}/voicestudio.json", "w") as f:
            json.dump(manifest, f, indent=2)
        zip_path = vs_zip(f"{OUT}/{VOICE}_xtts.zip", [
            (model_pth, "model.pth"), (base["config.json"], "config.json"),
            (base["vocab.json"], "vocab.json"), (f"{OUT}/ref.wav", "ref.wav"),
            (f"{OUT}/voicestudio.json", "voicestudio.json"),
        ])
        vs_artifact(zip_path, kind="model", primary=True)
