"""Check the dataset-prep and quality helpers in dataprep.py locally (no GPU,
no numpy): the pure parts are exercised directly, the model calls are stubbed."""

import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path

import pytest

REMOTE_DIR = Path(__file__).resolve().parent.parent


def load(tmp_path, steps=("a",), params=None):
    ns = {"CONFIG": {"params": dict(params or {}), "inputs": {}, "steps": list(steps)}}
    src = "\n".join((REMOTE_DIR / name).read_text(encoding="utf-8") for name in ("common.py", "dataprep.py"))
    src = src.replace('"/content/vs_work"', repr(str(tmp_path / "w")))
    src = src.replace('"/content/vs_output"', repr(str(tmp_path / "o")))
    exec(compile(src, "dataprep.py", "exec"), ns)
    return ns


def markers(out):
    return [json.loads(line[5:]) for line in out.splitlines() if line.startswith("@@VS ")]


def curve(*parts, hop=0.01):
    """Loudness curve from (seconds, dB) runs."""
    out = []
    for seconds, db in parts:
        out += [db] * int(round(seconds / hop))
    return out


def test_slices_at_pauses_and_drops_short_bits(tmp_path):
    seg = load(tmp_path)["vs_silence_segments"]
    levels = curve((1, -80), (3, -20), (0.5, -80), (4, -20), (1, -80), (0.5, -20), (1, -80))
    clips = seg(levels, 0.01, threshold_db=-40, min_silence_s=0.3, min_clip_s=2, max_clip_s=15, pad_s=0.1)
    assert clips == [(0.9, 4.1), (4.4, 8.6)]  # the 0.5 s blip at the end is dropped


def test_short_pauses_do_not_split(tmp_path):
    seg = load(tmp_path)["vs_silence_segments"]
    levels = curve((2, -20), (0.1, -80), (2, -20))
    assert seg(levels, 0.01, min_silence_s=0.3, pad_s=0) == [(0.0, 4.1)]


def test_short_neighbours_are_merged_within_max(tmp_path):
    seg = load(tmp_path)["vs_silence_segments"]
    levels = curve((1, -20), (0.5, -80), (1.2, -20), (0.5, -80), (6, -20))
    clips = seg(levels, 0.01, min_clip_s=2, max_clip_s=15, pad_s=0)
    # 1 s is too short alone, so it absorbs the next region; 2.7 s is long enough to close.
    assert clips == [(0.0, 2.7), (3.2, 9.2)]


def test_long_speech_is_cut_at_the_quietest_frame(tmp_path):
    seg = load(tmp_path)["vs_silence_segments"]
    levels = curve((6, -20), (0.05, -35), (6, -20))
    clips = seg(levels, 0.01, min_clip_s=2, max_clip_s=8, pad_s=0)
    assert clips[0][0] == 0.0 and 6.0 <= clips[0][1] <= 6.05  # inside the dip
    assert all(e - s <= 8 for s, e in clips)
    assert math.isclose(clips[-1][1], 12.05)


def test_steady_speech_gives_clips_near_the_maximum(tmp_path):
    seg = load(tmp_path)["vs_silence_segments"]
    clips = seg(curve((20, -20)), 0.01, min_clip_s=2, max_clip_s=15, pad_s=0)
    assert clips == [(0.0, 15.0), (15.0, 20.0)]


def test_no_speech_gives_no_clips(tmp_path):
    seg = load(tmp_path)["vs_silence_segments"]
    assert seg([], 0.01) == []
    assert seg(curve((5, -90)), 0.01) == []


def test_error_rate_words_and_characters(tmp_path):
    ns = load(tmp_path)
    rate = ns["vs_error_rate"]
    assert rate("Hello, world!", "hello world") == (0.0, "word")
    assert rate("the cat sat", "the cat sat down") == (pytest.approx(1 / 3), "word")
    assert rate("one two three four", "one three four") == (0.25, "word")
    assert rate("Don't stop", "dont stop")[0] == 0.5
    assert rate("", "anything") == (None, "word")
    # CJK has no spaces between words: score characters instead.
    assert rate("你好世界", "你好世") == (0.25, "character")
    assert ns["vs_normalize_text"]("  ＨＥＬＬＯ — 'quoted' café ") == "hello quoted café"


def test_cosine_and_centroid(tmp_path):
    ns = load(tmp_path)
    cos, mean = ns["vs_cosine"], ns["vs_mean_embedding"]
    assert cos([1, 0], [2, 0]) == pytest.approx(1.0)
    assert cos([1, 0], [0, 3]) == pytest.approx(0.0)
    assert cos([0, 0], [1, 1]) == 0.0
    with pytest.raises(ValueError):
        cos([1], [1, 2])
    # Every reference counts equally, whatever its magnitude.
    assert mean([[10, 0], [0, 1]]) == pytest.approx([0.5, 0.5])
    assert ns["vs_spread"](list(range(20)), 4) == [0, 5, 10, 15]
    assert ns["vs_spread"]([1, 2], 8) == [1, 2]


def test_quality_summary_shape(tmp_path):
    ns = load(tmp_path)
    report = ns["vs_quality_summary"](1.5, "a b c d", "a b c", clips=3, asr_model="small")
    assert report["speakerSimilarity"] == 1.0
    assert report["errorRate"] == 0.25 and report["errorUnit"] == "word"
    assert report["referenceClips"] == 3 and report["asrModel"] == "small"
    assert report["errors"] == []
    empty = ns["vs_quality_summary"](errors=["Speaker similarity failed: x"])
    assert empty["speakerSimilarity"] is None and empty["errorRate"] is None
    assert empty["errors"] == ["Speaker similarity failed: x"]


def test_quality_report_publishes_marker_and_artifact(tmp_path):
    ns = load(tmp_path, steps=["quality_report"], params={"whisper_model": "small"})
    gen, ref = tmp_path / "gen.wav", tmp_path / "ref.wav"
    gen.write_bytes(b"g")
    ref.write_bytes(b"r")

    class FakeWhisper:
        def __init__(self, name):
            self.name = name

    ns["_speaker_embeddings"] = lambda paths: [[1.0, 0.0]] + [[1.0, 1.0]] * (len(paths) - 1)
    ns["vs_whisper"] = FakeWhisper
    ns["vs_transcribe"] = lambda model, path, language=None: ("hello there world", "en")
    buf = io.StringIO()
    with redirect_stdout(buf):
        ns["vs_quality_report"](str(gen), [str(ref), str(tmp_path / "missing.wav")],
                                reference_text="Hello there, big world")
    ms = markers(buf.getvalue())
    quality = [m for m in ms if m["type"] == "quality"][0]["report"]
    assert quality["speakerSimilarity"] == pytest.approx(0.7071, abs=1e-4)
    assert quality["errorRate"] == 0.25
    assert quality["referenceClips"] == 1
    assert quality["asrModel"] == "small"
    art = [m for m in ms if m["type"] == "artifact"][0]
    assert art["name"] == "quality_report.json" and art["kind"] == "report"
    saved = json.loads(Path(art["remote"]).read_text(encoding="utf-8"))
    assert saved == quality


def test_quality_report_keeps_going_when_a_metric_fails(tmp_path):
    ns = load(tmp_path, steps=["quality_report"])
    gen = tmp_path / "gen.wav"
    gen.write_bytes(b"g")

    def broken(paths):
        raise ImportError("no speechbrain")

    ns["_speaker_embeddings"] = broken
    ns["vs_whisper"] = lambda name: object()
    calls = []

    def transcribe(model, path, language=None):
        calls.append(path)
        return ("source words" if path == "src.wav" else "source word", "en")

    ns["vs_transcribe"] = transcribe
    buf = io.StringIO()
    with redirect_stdout(buf):
        report = ns["vs_quality_report"](str(gen), [str(gen)], reference_audio="src.wav")
    assert calls == ["src.wav", str(gen)]
    assert report["speakerSimilarity"] is None
    assert report["errorRate"] == 0.5
    assert report["errors"] == ["Speaker similarity failed: no speechbrain"]


def test_best_effort_step_marks_failure_but_continues(tmp_path):
    ns = load(tmp_path, steps=["quality_report"])
    buf = io.StringIO()
    with redirect_stdout(buf):
        with ns["vs_best_effort"]("quality_report") as on:
            assert on is True
            raise RuntimeError("model download failed")
        with ns["vs_best_effort"]("skipped") as on:
            assert on is False
        with pytest.raises(KeyboardInterrupt):
            with ns["vs_best_effort"]("quality_report"):
                raise KeyboardInterrupt
    out = buf.getvalue()
    statuses = [(m["id"], m["status"]) for m in markers(out)]
    assert statuses[:2] == [("quality_report", "running"), ("quality_report", "failed")]
    assert "WARNING: optional step 'quality_report' failed: model download failed" in out


def test_language_param(tmp_path):
    assert load(tmp_path, params={"language": "auto"})["vs_language"]() is None
    assert load(tmp_path, params={"language": "de"})["vs_language"]() == "de"
    assert load(tmp_path)["vs_language"]() is None


def test_artifact_marker_carries_its_kind(tmp_path):
    ns = load(tmp_path)
    f = tmp_path / "model.zip"
    f.write_bytes(b"1234")
    buf = io.StringIO()
    with redirect_stdout(buf):
        ns["vs_artifact"](str(f), kind="model", primary=True)
    (m,) = markers(buf.getvalue())
    assert (m["type"], m["kind"], m["size"], m["primary"]) == ("artifact", "model", 4, True)
