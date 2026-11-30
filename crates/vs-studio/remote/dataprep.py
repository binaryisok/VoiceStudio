# ---------------------------------------------------------------------------
# Optional dataset preparation and quality checks for training tasks: denoise,
# slicing on silence, Whisper (faster-whisper) transcription and the
# post-training quality report (speaker similarity + word error rate).
# Concatenated after common.py. Heavy dependencies are installed and imported
# only by the steps that need them.
# ---------------------------------------------------------------------------
import unicodedata

SPEAKER_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
MAX_REFERENCE_CLIPS = 8
_REPORT_TEXT_CHARS = 2000


class vs_best_effort(vs_step):
    """Like vs_step, but a failure is reported and swallowed so the job carries on.

    For optional checks that run after the model is built: a failed quality
    report must not throw away hours of training.
    """

    def __exit__(self, exc_type, exc, tb):
        super().__exit__(exc_type, exc, tb)
        if exc_type is not None and issubclass(exc_type, Exception):
            vs_log(f"WARNING: optional step '{self.id}' failed: {exc}. Continuing.")
            return True
        return False


# --- denoise ---------------------------------------------------------------

def vs_denoise(src, dst, sr, strength=0.8):
    """Spectral-gating noise reduction (noisereduce, non-stationary mode)."""
    vs_pip("noisereduce")
    import noisereduce as nr
    import soundfile as sf

    tmp = f"{WORK}/denoise_in.wav"
    vs_to_wav(src, tmp, sr, loudnorm=False)
    audio, rate = sf.read(tmp, dtype="float32")
    vs_log(f"Denoising {len(audio) / rate / 60:.1f} min of audio (strength {strength})")
    clean = nr.reduce_noise(y=audio, sr=rate, stationary=False, prop_decrease=float(strength),
                            n_jobs=-1, use_tqdm=False)
    sf.write(dst, clean, rate, subtype="PCM_16")
    return dst


# --- slicing on silence ----------------------------------------------------

def vs_silence_segments(levels_db, hop_s, threshold_db=-40.0, min_silence_s=0.3,
                        min_clip_s=2.0, max_clip_s=15.0, pad_s=0.1):
    """Split a frame-level loudness curve (dBFS per hop) into (start_s, end_s) clips.

    Frames at or above `threshold_db` are speech. Pauses shorter than
    `min_silence_s` do not split. Short neighbouring regions are merged while
    the clip stays within `max_clip_s`; longer regions are cut at their
    quietest frame. Clips are padded by `pad_s` and those shorter than
    `min_clip_s` are dropped.
    """
    n = len(levels_db)
    if n == 0 or hop_s <= 0:
        return []
    gap = max(1, int(round(min_silence_s / hop_s)))
    max_frames = max(1, int(max_clip_s / hop_s))
    min_frames = int(min_clip_s / hop_s)

    # 1. Voiced regions, bridging pauses shorter than `gap` frames.
    regions, start, last_loud = [], None, None
    for i, level in enumerate(levels_db):
        if level >= threshold_db:
            if start is None:
                start = i
            elif i - last_loud > gap:
                regions.append([start, last_loud + 1])
                start = i
            last_loud = i
    if start is not None:
        regions.append([start, last_loud + 1])

    # 2. Cut regions that are too long at their quietest frame.
    def split(a, b):
        out = []
        while b - a > max_frames:
            # Quietest frame in the second half of the window; ties go to the
            # latest frame so steady speech gives clips close to `max_clip_s`.
            lo = a + max(1, min_frames, max_frames // 2)
            hi = a + max_frames
            if lo >= hi:
                cut = hi
            else:
                cut = min(range(lo, hi + 1), key=lambda k: (levels_db[k], -k))
            out.append([a, cut])
            a = cut
        out.append([a, b])
        return out

    pieces = [p for a, b in regions for p in split(a, b)]

    # 3. Merge short neighbours while the result fits in `max_clip_s`.
    merged = []
    for a, b in pieces:
        if merged:
            ca, cb = merged[-1]
            if cb - ca < min_frames and b - ca <= max_frames:
                merged[-1][1] = b
                continue
        merged.append([a, b])

    # 4. Pad, clamp, and drop clips that are still too short.
    total = n * hop_s
    clips = []
    for a, b in merged:
        s = max(0.0, a * hop_s - pad_s)
        e = min(total, b * hop_s + pad_s)
        if e - s >= min_clip_s:
            clips.append((round(s, 3), round(e, 3)))
    return clips


def vs_slice_on_silence(src, out_dir, prefix, threshold_db=-40.0, min_silence_s=0.3,
                        min_clip_s=2.0, max_clip_s=15.0, step_id="slice_silence"):
    """Cut a WAV file into clips at silences. Returns [(path, seconds), ...]."""
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(src, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    hop = max(1, int(sr * 0.01))
    frames = len(audio) // hop
    if frames == 0:
        raise RuntimeError("The audio is empty after preparation.")
    rms = np.sqrt(np.mean(audio[: frames * hop].reshape(frames, hop) ** 2, axis=1) + 1e-12)
    levels = (20.0 * np.log10(rms)).tolist()
    spans = vs_silence_segments(levels, hop / sr, threshold_db, min_silence_s, min_clip_s,
                                max_clip_s)
    if not spans:
        raise RuntimeError(f"No speech found above {threshold_db} dBFS. Lower the silence threshold.")
    os.makedirs(out_dir, exist_ok=True)
    clips = []
    for i, (s, e) in enumerate(spans):
        path = f"{out_dir}/{prefix}_{i:05d}.wav"
        sf.write(path, audio[int(s * sr):int(e * sr)], sr, subtype="PCM_16")
        clips.append((os.path.abspath(path), round(e - s, 3)))
        vs_progress(step_id, (i + 1) / len(spans))
    minutes = sum(d for _, d in clips) / 60
    vs_log(f"Sliced on silence: {len(clips)} clips ({minutes:.1f} min) from {frames * hop / sr / 60:.1f} min")
    return clips


# --- Whisper ---------------------------------------------------------------

def vs_preload_cuda_libs():
    # ctranslate2 (faster-whisper) needs the CUDA 12 cuBLAS / cuDNN shared libs.
    import ctypes

    for lib in ["libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"]:
        hits = glob.glob(f"/usr/local/lib/python3.*/dist-packages/nvidia/*/lib/{lib}")
        if hits:
            ctypes.CDLL(hits[0], mode=ctypes.RTLD_GLOBAL)


def vs_whisper(model_name=None):
    """A faster-whisper model on the GPU (installed on first use)."""
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        vs_pip("faster-whisper", "nvidia-cublas-cu12", "nvidia-cudnn-cu12")
    vs_preload_cuda_libs()
    from faster_whisper import WhisperModel

    name = model_name or PARAMS.get("whisper_model") or "large-v3-turbo"
    return WhisperModel(name, device="cuda", compute_type="float16")


def vs_language():
    lang = PARAMS.get("language") or "auto"
    return None if lang == "auto" else lang


def vs_transcribe(model, path, language=None):
    """Whole-file transcript and the language Whisper used."""
    segments, info = model.transcribe(path, language=language, beam_size=5, vad_filter=True)
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return text, info.language


def vs_transcribe_clips(model, paths, language=None, step_id="transcribe"):
    """Transcribe each clip. Returns ([text, ...], language). The language
    detected on the first clip is reused for the rest."""
    texts = []
    for i, path in enumerate(paths):
        text, detected = vs_transcribe(model, path, language)
        if language is None and text:
            language = detected
            vs_log(f"Detected language: {language}")
        texts.append(text)
        vs_progress(step_id, (i + 1) / len(paths))
    return texts, language


def vs_free_gpu():
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


# --- quality metrics -------------------------------------------------------

def _is_cjk(ch):
    o = ord(ch)
    return (0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF
            or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF)


def vs_normalize_text(text):
    """Lower-case, NFKC, punctuation removed, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if ch == "'" or cat[0] in ("L", "N", "M"):
            out.append(ch)
        else:
            out.append(" ")
    words = [w.strip("'") for w in "".join(out).split()]
    return " ".join(w for w in words if w)


def vs_tokens(text):
    """Word tokens, or characters for scripts written without spaces (CJK).
    Returns (tokens, unit) with unit "word" or "character"."""
    norm = vs_normalize_text(text)
    if any(_is_cjk(ch) for ch in norm):
        return [ch for ch in norm if not ch.isspace()], "character"
    return norm.split(), "word"


def vs_edit_distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def vs_error_rate(reference, hypothesis):
    """WER (or CER for CJK) of `hypothesis` against `reference`.
    Returns (rate, unit); rate is None when the reference is empty."""
    ref, unit = vs_tokens(reference)
    if unit == "word":
        hyp = vs_normalize_text(hypothesis).split()
    else:
        hyp = [ch for ch in vs_normalize_text(hypothesis) if not ch.isspace()]
    if not ref:
        return None, unit
    return vs_edit_distance(ref, hyp) / len(ref), unit


def vs_cosine(a, b):
    a, b = [float(x) for x in a], [float(x) for x in b]
    if len(a) != len(b):
        raise ValueError("Embeddings have different sizes.")
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def vs_mean_embedding(embeddings):
    """Average of unit-normalised embeddings (the speaker centroid)."""
    if not embeddings:
        raise ValueError("No reference embeddings.")
    size = len(embeddings[0])
    total = [0.0] * size
    for emb in embeddings:
        norm = sum(float(x) * float(x) for x in emb) ** 0.5 or 1.0
        for k in range(size):
            total[k] += float(emb[k]) / norm
    return [x / len(embeddings) for x in total]


def vs_spread(items, limit):
    """Up to `limit` items evenly spread over the list."""
    items = list(items)
    if len(items) <= limit:
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


def vs_quality_summary(similarity=None, reference_text=None, transcript=None, clips=0,
                       errors=None, asr_model=None):
    """The report shown in the app (camelCase keys, as the job JSON uses)."""
    report = {"speakerModel": SPEAKER_MODEL, "asrModel": asr_model, "referenceClips": int(clips),
              "speakerSimilarity": None, "errorRate": None, "errorUnit": None,
              "referenceText": None, "transcript": None, "errors": list(errors or [])}
    if similarity is not None:
        report["speakerSimilarity"] = round(max(-1.0, min(1.0, float(similarity))), 4)
    if reference_text is not None and transcript is not None:
        rate, unit = vs_error_rate(reference_text, transcript)
        report["errorRate"] = None if rate is None else round(rate, 4)
        report["errorUnit"] = unit
        report["referenceText"] = reference_text[:_REPORT_TEXT_CHARS]
        report["transcript"] = transcript[:_REPORT_TEXT_CHARS]
    return report


def vs_publish_quality(report, path=None):
    """Save the report as an artifact and send it to the app."""
    path = path or f"{OUT}/quality_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    vs_artifact(path, "quality_report.json", kind="report")
    vs_emit("quality", report=report)
    sim, rate = report.get("speakerSimilarity"), report.get("errorRate")
    vs_log(f"Quality: speaker similarity {sim}, {report.get('errorUnit') or 'word'} error rate {rate}")
    return report


def _speaker_embeddings(paths):
    vs_pip("speechbrain>=1.0")
    import librosa
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = EncoderClassifier.from_hparams(source=SPEAKER_MODEL, savedir=f"{WORK}/spkrec",
                                         run_opts={"device": device})
    out = []
    for path in paths:
        wav, _ = librosa.load(path, sr=16000, mono=True)
        with torch.no_grad():
            emb = enc.encode_batch(torch.tensor(wav, device=device).unsqueeze(0))
        out.append(emb.squeeze().float().cpu().tolist())
    del enc
    vs_free_gpu()
    return out


def vs_quality_report(generated, references, reference_text=None, reference_audio=None,
                      language=None, step_id="quality_report"):
    """Score `generated` audio: speaker similarity against the training clips
    (`references`) and the error rate of its Whisper transcript against
    `reference_text` (or the transcript of `reference_audio`). Each metric is
    computed independently, so one failing does not hide the other."""
    errors, similarity, transcript = [], None, None
    refs = vs_spread([p for p in references if os.path.exists(p)], MAX_REFERENCE_CLIPS)
    try:
        if not refs:
            raise RuntimeError("no reference clips")
        embs = _speaker_embeddings([generated, *refs])
        similarity = vs_cosine(embs[0], vs_mean_embedding(embs[1:]))
    except Exception as e:
        errors.append(f"Speaker similarity failed: {e}")
        vs_log(f"WARNING: speaker similarity failed: {e}")
    vs_progress(step_id, 0.5)
    asr_model = PARAMS.get("whisper_model") or "large-v3-turbo"
    try:
        model = vs_whisper(asr_model)
        if reference_text is None and reference_audio:
            reference_text, language = vs_transcribe(model, reference_audio, language)
        transcript, _ = vs_transcribe(model, generated, language)
        del model
        vs_free_gpu()
    except Exception as e:
        errors.append(f"Transcription failed: {e}")
        vs_log(f"WARNING: transcription for the quality report failed: {e}")
    vs_progress(step_id, 1.0)
    report = vs_quality_summary(similarity, reference_text, transcript, len(refs), errors,
                                asr_model)
    return vs_publish_quality(report)
