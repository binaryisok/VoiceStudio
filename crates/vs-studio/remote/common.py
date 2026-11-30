# ---------------------------------------------------------------------------
# VoiceStudio remote runtime helpers (prepended to every generated job script).
# `CONFIG` is injected above this block by the backend.
#
# Progress is reported to the desktop app with single-line markers:
#   @@VS {"type": "step", "id": "train", "status": "running"}
# ---------------------------------------------------------------------------
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

PARAMS = CONFIG["params"]
INPUTS = CONFIG["inputs"]  # key -> remote path on the VM (or None)
STEPS = CONFIG["steps"]  # ids of the steps that should run, in order
WORK = "/content/vs_work"
OUT = "/content/vs_output"
os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)


def vs_emit(kind, /, **data):
    # Positional-only, so events may carry their own `kind` field (artifacts do).
    data["type"] = kind
    print("@@VS " + json.dumps(data), flush=True)


def vs_log(msg):
    print(f"[voicestudio] {msg}", flush=True)


class vs_step:
    """Context manager marking a pipeline step. Returns False if the step is disabled."""

    def __init__(self, step_id):
        self.id = step_id
        self.enabled = step_id in STEPS

    def __enter__(self):
        if self.enabled:
            self.t0 = time.time()
            vs_emit("step", id=self.id, status="running")
        return self.enabled

    def __exit__(self, exc_type, exc, tb):
        if not self.enabled:
            return False
        status = "failed" if exc_type else "done"
        vs_emit("step", id=self.id, status=status, seconds=round(time.time() - self.t0, 1))
        return False


def vs_progress(step_id, value):
    vs_emit("progress", id=step_id, value=max(0.0, min(1.0, float(value))))


_TQDM_RE = re.compile(r"\d+%\|")


def vs_run(cmd, cwd=None, env=None, step=None, progress_re=None, total=None, check=True, fail_re=None):
    """Run a command, streaming its output to the app.

    progress_re: regex whose group(1) is the current count (and optional group(2)
    the total) used to emit progress for `step`.
    fail_re: regex that marks the run as failed even if the exit code is 0
    (some tools print an error and exit 0).
    """
    vs_log("$ " + " ".join(str(c) for c in cmd))
    full_env = dict(os.environ)
    full_env["PYTHONUNBUFFERED"] = "1"
    if env:
        full_env.update(env)
    p = subprocess.Popen(
        [str(c) for c in cmd], cwd=cwd, env=full_env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace",
    )
    last_bar, last_pct, failed_line = 0.0, -1.0, None
    prog = re.compile(progress_re) if progress_re else None
    fail = re.compile(fail_re) if fail_re else None
    for line in p.stdout:  # universal newlines also split tqdm's \r updates
        line = line.rstrip()
        if not line:
            continue
        if prog and step:
            m = None
            for m in prog.finditer(line):
                pass
            if m:
                cur = float(m.group(1))
                tot = float(m.group(2)) if (m.lastindex or 0) >= 2 else float(total or 0)
                if tot > 0:
                    pct = cur / tot
                    if abs(pct - last_pct) >= 0.005:
                        vs_progress(step, pct)
                        last_pct = pct
        if fail and failed_line is None and fail.search(line):
            failed_line = line
        # Throttle progress-bar spam: at most one bar line every 5 s.
        if _TQDM_RE.search(line):
            now = time.time()
            if now - last_bar < 5:
                continue
            last_bar = now
        print(line, flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {cmd[0]}")
    if check and failed_line:
        raise RuntimeError(f"Command reported a failure: {failed_line}")
    return rc


def vs_pip(*args):
    vs_run([sys.executable, "-m", "pip", "install", "-q", *args])


def vs_gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU detected on this Colab runtime. Pick a GPU type in VoiceStudio.")
    props = torch.cuda.get_device_properties(0)
    info = {
        "name": torch.cuda.get_device_name(0),
        "vram_gb": round(props.total_memory / 1e9, 1),
        "bf16": bool(torch.cuda.is_bf16_supported()),
    }
    vs_emit("info", gpu=info)
    vs_log(f"GPU: {info['name']} | VRAM {info['vram_gb']} GB | BF16 {info['bf16']}")
    return info


def vs_ensure_ffmpeg():
    if shutil.which("ffmpeg") is None:
        vs_run(["bash", "-c", "apt-get -qq update && apt-get -qq install -y ffmpeg"])


def vs_to_wav(src, dst, sr, loudnorm=True):
    af = ["-af", "loudnorm=I=-16:TP=-1.0:LRA=11"] if loudnorm else []
    vs_run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", str(sr),
            "-sample_fmt", "s16", *af, dst])
    return dst


def vs_isolate_vocals(src, step_id="isolate_vocals", model="htdemucs", chunk_minutes=5):
    """Remove music / background noise with Demucs (chunked to avoid OOM on long audio)."""
    import gc

    vs_pip("demucs")
    chunks_dir = f"{WORK}/demucs_chunks"
    out_dir = f"{WORK}/demucs_out"
    shutil.rmtree(chunks_dir, ignore_errors=True)
    os.makedirs(chunks_dir, exist_ok=True)
    vs_run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-f", "segment",
            "-segment_time", str(chunk_minutes * 60), "-c:a", "pcm_s16le",
            f"{chunks_dir}/chunk_%03d.wav"])
    chunks = sorted(glob.glob(f"{chunks_dir}/chunk_*.wav"))
    vocals = []
    for i, ch in enumerate(chunks):
        vs_log(f"Demucs chunk {i + 1}/{len(chunks)}")
        vs_run(["demucs", "--two-stems=vocals", "-n", model, "--segment", "7", "-o", out_dir, ch])
        name = os.path.splitext(os.path.basename(ch))[0]
        vocals.append(f"{out_dir}/{model}/{name}/vocals.wav")
        vs_progress(step_id, (i + 1) / len(chunks))
        gc.collect()
    list_file = f"{WORK}/demucs_list.txt"
    with open(list_file, "w") as f:
        for v in vocals:
            f.write(f"file '{v}'\n")
    dst = f"{WORK}/vocals.wav"
    vs_run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", list_file,
            "-c", "copy", dst])
    return dst


def vs_artifact(path, name=None, kind="file", primary=False):
    """Register a file on the VM for VoiceStudio to download when the job ends."""
    if not os.path.exists(path):
        raise RuntimeError(f"Expected output missing: {path}")
    vs_emit("artifact", remote=path, name=name or os.path.basename(path), kind=kind,
            size=os.path.getsize(path), primary=primary)


def vs_zip(dst, files):
    """files: list of (path_on_vm, name_in_zip). Model weights are already compressed."""
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as z:
        for path, arc in files:
            z.write(path, arc)
    return dst


def vs_unzip(src, dst):
    with zipfile.ZipFile(src) as z:
        for member in z.namelist():
            target = os.path.realpath(os.path.join(dst, member))
            if not target.startswith(os.path.realpath(dst) + os.sep):
                raise RuntimeError(f"Unsafe path in model archive: {member}")
        z.extractall(dst)
    return dst


def vs_git_clone(url, dst, ref):
    if os.path.isdir(os.path.join(dst, ".git")):
        vs_log(f"{dst} already present, reusing it")
        return
    vs_run(["git", "clone", "--depth", "1", "--branch", ref, url, dst])
