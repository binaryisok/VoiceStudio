"""Check the Kokoro, XTTS-v2 and Seed-VC scripts locally (no GPU, no ML packages)."""

import io
from contextlib import redirect_stdout
from pathlib import Path

import pytest

REMOTE_DIR = Path(__file__).resolve().parent.parent

TASKS = {
    "kokoro_train": ["kokoro_common.py", "kokoro_train.py"],
    "kokoro_infer": ["kokoro_common.py", "kokoro_infer.py"],
    "xtts_train": ["xtts_common.py", "xtts_train.py"],
    "xtts_infer": ["xtts_common.py", "xtts_infer.py"],
    "seed_vc_train": ["seed_vc_common.py", "seed_vc_train.py"],
    "seed_vc_infer": ["seed_vc_common.py", "seed_vc_infer.py"],
}


def load(tmp_path, scripts, params=None):
    """Run common.py plus the task scripts the way the generated job does, minus vs_main()."""
    ns = {"CONFIG": {"params": params or {}, "inputs": {}, "steps": [], "voice_slug": "v"}}
    parts = [(REMOTE_DIR / name).read_text(encoding="utf-8") for name in ["common.py", *scripts]]
    src = "\n".join(parts)
    src = src.replace('"/content/vs_work"', repr(str(tmp_path / "w")))
    src = src.replace('"/content/vs_output"', repr(str(tmp_path / "o")))
    src = src.replace('"/content/seed-vc"', repr(str(tmp_path / "seed-vc")))
    exec(compile(src, "job.py", "exec"), ns)
    return ns


@pytest.mark.parametrize("task", sorted(TASKS))
def test_scripts_load_without_ml_packages(tmp_path, task):
    ns = load(tmp_path, TASKS[task])
    assert callable(ns["vs_main"])


def test_kokoro_ranking_and_probes(tmp_path):
    ns = load(tmp_path, TASKS["kokoro_train"])
    scores = {"af_bella": 0.7, "am_adam": 0.9, "af_sky": 0.9, "bf_emma": 0.1}
    assert ns["kokoro_rank"](scores, 3) == ["af_sky", "am_adam", "af_bella"]
    assert ns["kokoro_rank"](scores, 0) == ["af_sky"]
    assert ns["kokoro_progress_every"](10) == 1
    assert ns["kokoro_progress_every"](5000) == 25
    langs = {"en-us", "en-gb", "es", "fr-fr", "hi", "it", "pt-br", "ja", "zh"}
    assert set(ns["KOKORO_PROBES"]) == langs
    assert all(len(texts) >= 2 and all(t.strip() for t in texts)
               for texts in ns["KOKORO_PROBES"].values())


def test_xtts_segments_are_grouped_into_clips(tmp_path):
    ns = load(tmp_path, TASKS["xtts_train"])
    group = ns["xtts_group_segments"]
    segs = [(0.0, 0.4, "Hi"), (0.5, 3.0, " there,"), (3.1, 6.0, "friend."),
            (9.0, 21.0, "far too long"), (22.0, 22.3, "   "), (30.0, 34.0, "Bye.")]
    clips = group(segs, 1.0, 11.0)
    assert [c["text"] for c in clips] == ["Hi there, friend.", "Bye."]
    assert clips[0]["start"] == 0.0 and clips[0]["end"] == 6.0


def test_xtts_metadata_cannot_break_columns_or_rows(tmp_path):
    ns = load(tmp_path, TASKS["xtts_train"])
    row = ns["xtts_metadata_row"]("wavs/a.wav", "one|two\nthree\r\nfour", "v")
    assert row == "wavs/a.wav|one two three four|v\n"
    train, held = ns["xtts_split"](list(range(25)))
    assert held == [9, 19] and len(train) == 23
    assert ns["xtts_split"]([1, 2]) == ([1], [2])
    with pytest.raises(RuntimeError):
        ns["xtts_split"]([1])


def test_xtts_trainer_program_is_valid_python(tmp_path):
    ns = load(tmp_path, TASKS["xtts_train"])
    compile(ns["XTTS_TRAINER"], "xtts_trainer.py", "exec")
    assert "sys.argv[1]" in ns["XTTS_TRAINER"]


def test_seedvc_dataset_helpers(tmp_path):
    ns = load(tmp_path, TASKS["seed_vc_train"])
    durations = {"c3.wav": 10.0, "c1.wav": 9.0, "c2.wav": 0.8, "c4.wav": 10.0}
    assert ns["seedvc_keep_clips"](durations) == ["c1.wav", "c3.wav", "c4.wav"]
    assert ns["seedvc_pick_reference"](durations) == "c3.wav"


def test_seedvc_voice_settings(tmp_path):
    ns = load(tmp_path, TASKS["seed_vc_infer"])
    settings = ns["seedvc_voice_settings"]
    assert settings(None, "speech") == (False, "speech")
    assert settings(None, "singing") == (True, "singing")
    # A trained voice keeps the model it was trained with.
    assert settings({"mode": "singing", "f0_condition": True}, "speech") == (True, "singing")
    assert ns["seedvc_flag"](True) == "True" and ns["seedvc_flag"](False) == "False"


def test_seedvc_clone_passes_refs_as_single_arguments(tmp_path):
    ns = load(tmp_path, TASKS["seed_vc_train"])
    calls = []
    ns["vs_run"] = lambda cmd, **kw: calls.append(list(cmd))
    sha = "51383efd921027683c89e5348211d93ff12ac2a8"
    with redirect_stdout(io.StringIO()):
        ns["seedvc_clone"](sha)
    assert ["git", "-C", str(tmp_path / "seed-vc"), "fetch", "--depth", "1", "origin", sha] in calls
    assert calls[-1][-1] == "FETCH_HEAD"

    calls.clear()
    (tmp_path / "seed-vc").rename(tmp_path / "old")
    with redirect_stdout(io.StringIO()):
        ns["seedvc_clone"]("main")
    assert calls == [["git", "clone", "--depth", "1", "--branch", "main",
                      "https://github.com/Plachtaa/seed-vc.git", str(tmp_path / "seed-vc")]]
