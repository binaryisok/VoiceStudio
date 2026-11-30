# ---------------------------------------------------------------------------
# Kokoro voice fitting. Kokoro has no public training code; a voice is a
# [510, 1, 256] style tensor. Start from a blend of the stock voices that
# sound closest to the recording (Resemblyzer speaker embeddings), then run a
# random walk that keeps only changes that raise the speaker similarity.
# ---------------------------------------------------------------------------
VOICE = CONFIG["voice_slug"]


def kokoro_rank(scores, k):
    """Names of the `k` best-scoring voices, best first (ties by name)."""
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [name for name, _ in ordered[:max(1, int(k))]]


def kokoro_progress_every(iterations):
    """Emit about 200 progress markers whatever the iteration count."""
    return max(1, int(iterations) // 200)


def _stock_voices():
    from huggingface_hub import list_repo_files

    names = [os.path.basename(p)[:-3] for p in list_repo_files(KOKORO_REPO)
             if p.startswith("voices/") and p.endswith(".pt")]
    if not names:
        raise RuntimeError("Could not list Kokoro's stock voices.")
    return sorted(names)


class _Scorer:
    """Cosine similarity between the target speaker and Kokoro's speech."""

    def __init__(self, target_wav, pipe, probes):
        import librosa
        from resemblyzer import VoiceEncoder, preprocess_wav

        self._librosa = librosa
        self._prep = preprocess_wav
        self.encoder = VoiceEncoder(device="cuda")
        # Resample here: Resemblyzer calls librosa.resample with positional
        # arguments, which librosa >= 0.10 rejects. 16 kHz input skips that.
        target, _ = librosa.load(target_wav, sr=16000, mono=True)
        self.target = self.encoder.embed_utterance(preprocess_wav(target, source_sr=16000))
        self.pipe = pipe
        self.probes = probes

    def embed(self, audio):
        wav = self._librosa.resample(audio, orig_sr=KOKORO_SR, target_sr=16000)
        return self.encoder.embed_utterance(self._prep(wav, source_sr=16000))

    def __call__(self, voice):
        total = 0.0
        for text in self.probes:
            emb = self.embed(kokoro_say(self.pipe, text, voice))
            total += float((emb * self.target).sum())  # both are L2-normalized
        return total / len(self.probes)


def vs_main():
    import torch

    lang = PARAMS["language"]
    with vs_step("setup"):
        kokoro_setup(lang, extra_packages=("webrtcvad-wheels", "librosa"))
        vs_pip("--no-deps", "resemblyzer")
    vs_gpu()

    audio = INPUTS["audio"]
    with vs_step("isolate_vocals") as on:
        if on:
            audio = vs_isolate_vocals(audio)

    target = f"{WORK}/target_24k.wav"
    with vs_step("normalize"):
        vs_to_wav(audio, target, KOKORO_SR, loudnorm=True)

    pipe = kokoro_pipeline(lang)
    score = _Scorer(target, pipe, KOKORO_PROBES[lang])

    with vs_step("rank"):
        names = _stock_voices()
        packs, scores = {}, {}
        for i, name in enumerate(names):
            packs[name] = pipe.load_voice(name).detach().float().cpu()
            scores[name] = score(packs[name])
            vs_progress("rank", (i + 1) / len(names))
        top = kokoro_rank(scores, PARAMS["blend_top"])
        vs_log("Closest stock voices: " + ", ".join(f"{n} ({scores[n]:.3f})" for n in top))
        best = torch.stack([packs[n] for n in top]).mean(dim=0)
        best_score = score(best)
        vs_log(f"Starting blend similarity: {best_score:.4f}")

    with vs_step("fit"):
        iterations = PARAMS["iterations"]
        every = kokoro_progress_every(iterations)
        spread = torch.stack(list(packs.values())).std(dim=0)
        gen = torch.Generator().manual_seed(PARAMS["seed"])
        accepted = 0
        for i in range(iterations):
            noise = torch.randn(best.shape, generator=gen) * spread * PARAMS["step_size"]
            candidate = best + noise
            value = score(candidate)
            if value > best_score:
                best, best_score, accepted = candidate, value, accepted + 1
                vs_log(f"iteration {i + 1}: similarity {best_score:.4f}")
            if (i + 1) % every == 0 or i + 1 == iterations:
                vs_progress("fit", (i + 1) / iterations)
        vs_log(f"Accepted {accepted}/{iterations} steps. Final similarity {best_score:.4f}")

    voice_pt = f"{OUT}/voice.pt"
    torch.save(best.contiguous().clone(), voice_pt)

    with vs_step("sample") as on:
        if on:
            sample = kokoro_say(pipe, PARAMS["sample_text"], best)
            vs_artifact(kokoro_write(f"{OUT}/sample.wav", sample), "sample.wav", kind="audio")

    with vs_step("package"):
        manifest = {"framework": "kokoro", "voice": VOICE, "kokoro_version": KOKORO_VERSION,
                    "language": lang, "base_voices": top, "similarity": round(best_score, 4),
                    "iterations": PARAMS["iterations"]}
        with open(f"{OUT}/voicestudio.json", "w") as f:
            json.dump(manifest, f, indent=2)
        zip_path = vs_zip(f"{OUT}/{VOICE}_kokoro.zip", [
            (voice_pt, "voice.pt"), (f"{OUT}/voicestudio.json", "voicestudio.json"),
        ])
        vs_artifact(zip_path, kind="model", primary=True)
