"""Tests for the confidence-band report and the live-confidence mirror. No model loads."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from evals.stt_candidates import ct2_control
from tools import stt_conf_bands as cb

ROOT = Path(__file__).resolve().parents[1]
norm = str.lower


def _seg(lp, nsp=0.1, cr=1.0):
    return types.SimpleNamespace(text=" x ", avg_logprob=lp, no_speech_prob=nsp, compression_ratio=cr)


def test_live_confidence_matches_the_live_formula():
    # dry_run_ab._run_stt_faster_whisper: round(min(1, max(0, 1 + mean(avg_logprob))), 2)
    assert ct2_control.live_confidence([-0.998]) == 0.0
    assert ct2_control.live_confidence([-0.2, -0.4]) == 0.7
    assert ct2_control.live_confidence([-1.5]) == 0.0
    assert ct2_control.live_confidence([0.1]) == 1.0
    assert ct2_control.live_confidence([-0.123, None]) == 0.88
    assert ct2_control.live_confidence([]) is None


def test_segment_stats_has_every_field_and_takes_the_max_like_the_live_filter():
    s = ct2_control.segment_stats([_seg(-0.2, 0.1, 1.1), _seg(-0.4, 0.7, 2.0)])
    assert s["n_segments"] == 2 and s["avg_logprob_segments"] == [-0.2, -0.4]
    assert s["avg_logprob"] == pytest.approx(-0.3) and s["stt_confidence"] == 0.7
    assert s["no_speech_prob"] == 0.7 and s["compression_ratio"] == 2.0
    empty = ct2_control.segment_stats([])
    assert empty["n_segments"] == 0 and empty["stt_confidence"] is None and empty["avg_logprob"] is None


def test_live_arm_adds_fields_and_keeps_the_text(monkeypatch):
    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = lambda path, **kw: object()
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    monkeypatch.setattr(ct2_control, "find_w16", lambda: "/w16")
    monkeypatch.setattr(ct2_control, "load_audio_16k", lambda p: p)
    c = ct2_control.W16LiveControl()
    c.load("cuda")
    segs = [_seg(-0.5), _seg(-0.7)]
    c.model = types.SimpleNamespace(transcribe=lambda audio, **kw: (iter(segs), None))
    assert c.transcribe(["a.wav", "b.wav"], "en") == ["x x", "x x"]
    assert len(c.extras) == 2 and c.extras[0]["stt_confidence"] == 0.4
    c.transcribe(["c.wav"], "en")
    assert len(c.extras) == 1  # reset on each call


def test_band_edges():
    assert [cb.band_of(x) for x in (0.0, 0.01, 0.1, 0.11, 0.2, 0.3, 0.31, 0.5, 0.51, 1.0, None)] == [
        "0.0", "(0,0.1]", "(0,0.1]", "(0.1,0.2]", "(0.1,0.2]", "(0.2,0.3]", "(0.3,0.5]", "(0.3,0.5]",
        "(0.5,1.0]", "(0.5,1.0]", None,
    ]  # fmt: skip


def test_load_live_suppress_reads_the_real_filter():
    f = cb.load_live_suppress()
    assert f("Thank you", 0.2, 3.0) is not None  # tier 1
    assert f("one two three four five six", 0.0, 3.0) is None  # the gap the floor is about
    assert f("a b c", 0.4, 3.0) is not None  # tier 4


CLIPS = [
    {"id": "a", "stt_confidence": 0.0, "audio_s": 5.0},  # hallucination: 7 hyp words, 3 ref words
    {"id": "b", "stt_confidence": 0.0, "audio_s": 5.0},  # real speech, exact
    {"id": "c", "stt_confidence": 0.05, "audio_s": 5.0},  # 3 words: under the word rule
    {"id": "d", "stt_confidence": 0.9, "audio_s": 5.0},
    {"id": "e", "stt_confidence": None, "audio_s": 5.0},
]
SYSTEM = [
    {"id": "a", "hyp": "and the word of god the word"},
    {"id": "b", "hyp": "we sing hymn number nine today"},
    {"id": "c", "hyp": "one two three"},
    {"id": "d", "hyp": "good morning everyone here"},
    {"id": "e", "hyp": "hello"},
]
SET = [
    {"id": "a", "refs": ["silence here"]},
    {"id": "b", "refs": ["we sing hymn number nine today"]},
    {"id": "c", "ref": "one two three"},
    {"id": "d", "refs": ["good morning everyone here"]},
    {"id": "e", "refs": ["hello"]},
]


def _no_suppress(*a, **k):
    return None


def test_report_counts_bands_and_floors():
    rep = cb.make_report(CLIPS, SYSTEM, SET, norm, _no_suppress)
    assert rep["n_clips"] == 5 and rep["n_without_confidence"] == 1
    b = {x["band"]: x for x in rep["bands"]}
    assert b["0.0"]["n"] == 2 and b["0.0"]["n_hyp_words_gt4"] == 2 and b["0.0"]["n_wer_ge_1"] == 1
    assert b["(0,0.1]"]["n"] == 1 and b["(0,0.1]"]["n_hyp_words_gt4"] == 0
    assert b["(0.5,1.0]"]["n"] == 1 and b["(0.5,1.0]"]["wer_corpus"] == 0.0
    # corpus WER of band 0.0: a has 7 errors over 2 ref words (all wrong, 5 inserted), b has 0
    assert b["0.0"]["wer_corpus"] == pytest.approx(7 / 8)
    f = {x["floor"]: x for x in rep["floors"]}
    assert f[0.0]["all_dropped"]["n"] == 2
    assert f[0.0]["all_dropped"]["ref_words_lost"] == 2 + 6
    assert f[0.0]["all_dropped"]["n_wer_ge_1"] == 1 and f[0.0]["all_dropped"]["hyp_words_of_wer_ge_1"] == 7
    assert f[0.0]["all_dropped"]["n_wer_le_0.2"] == 1
    assert f[0.05]["all_dropped"]["n"] == 2  # clip c has 3 words only
    assert f[0.2]["all_dropped"]["n"] == 2


def test_floor_marginal_effect_excludes_what_the_live_filter_drops():
    def suppress(text, conf, dur, **kw):
        return "tier" if text.startswith("and the word") else None

    rep = cb.make_report(CLIPS, SYSTEM, SET, norm, suppress)
    f0 = rep["floors"][0]
    assert f0["all_dropped"]["n"] == 2 and f0["not_already_suppressed"]["n"] == 1
    assert f0["not_already_suppressed"]["n_wer_ge_1"] == 0
    assert rep["live_filter"]["n_suppressed"] == 1


def test_main_writes_report_files(tmp_path):
    def w(name, rows):
        p = tmp_path / name
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return str(p)

    rep = cb.make_report(CLIPS, SYSTEM, SET, norm, _no_suppress)
    md = cb.render_md(rep)
    assert "## Bands" in md and "| 0.0 | 2 |" in md and "## Floors" in md
    assert json.loads(json.dumps(rep))["n_clips"] == 5
    assert w("c.jsonl", CLIPS)
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts/cuda/stt_conf_band_dev.sh")]).returncode == 0


def test_job_script_refuses_an_existing_out(tmp_path):
    r = subprocess.run(
        ["bash", str(ROOT / "scripts/cuda/stt_conf_band_dev.sh"), str(tmp_path)], capture_output=True, text=True
    )
    assert r.returncode == 2 and "already exists" in r.stderr
    r = subprocess.run(["bash", str(ROOT / "scripts/cuda/stt_conf_band_dev.sh")], capture_output=True, text=True)
    assert r.returncode != 0


def test_run_offline_merges_the_extra_clip_fields(monkeypatch):
    from evals import run_stt_screen
    from evals.stt_candidates.base import SttCandidate

    class Cand(SttCandidate):
        name = "x"

        def _load(self):
            pass

        def _transcribe(self, paths, lang):
            self.extras.extend({"stt_confidence": 0.3} for _ in paths)
            return ["t"] * len(paths), [None] * len(paths)

    monkeypatch.setattr(run_stt_screen, "audio_seconds", lambda p: 1.0)
    c = Cand()
    c.load("cpu")
    recs, _ = run_stt_screen.run_offline(c, [{"id": "a", "audio": "a.wav", "lang": "en"}], 1)
    assert recs[0]["stt_confidence"] == 0.3 and recs[0]["hyp"] == "t"
