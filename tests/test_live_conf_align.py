"""Tests for live_conf_align: sample-to-source mapping, Deepgram word selection, bands and floors. Synthetic data only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from tools import live_conf_align as la

SOURCES = [
    {"path": "a/Talk_One_AAAAAAAAAAA.wav", "offset_s": 0.0, "duration_s": 10.0, "used_s": 10.0},
    {"path": "a/Talk_Two_BBBBBBBBBBB.wav", "offset_s": 11.0, "duration_s": 20.0, "used_s": 5.0},
]


def test_locate_maps_across_two_sources_with_a_gap():
    srcs = la.parse_sources({"sources": SOURCES})
    assert srcs[0].vid == "AAAAAAAAAAA" and srcs[1].vid == "BBBBBBBBBBB"
    assert la.locate(2.0, 4.0, srcs) == (0, 2.0, 4.0, None)
    idx, lo, hi, flag = la.locate(12.0, 14.5, srcs)
    assert (idx, lo, hi, flag) == (1, 1.0, 3.5, None)


@pytest.mark.parametrize(("t0", "t1", "flag"), [(9.0, 10.5, "boundary"), (10.2, 10.8, "gap"), (14.0, 17.0, "boundary")])
def test_locate_flags_boundary_and_gap(t0, t1, flag):
    srcs = la.parse_sources({"sources": SOURCES})
    assert la.locate(t0, t1, srcs)[3] == flag


def test_ref_text_uses_word_midpoints():
    words = [
        {"word": "a", "punctuated_word": "A,", "start": 0.0, "end": 1.0},  # mid 0.5 outside
        {"word": "b", "start": 1.8, "end": 2.4},  # mid 2.1 inside
        {"word": "c", "start": 3.0, "end": 3.8},  # mid 3.4 inside
        {"word": "d", "start": 3.9, "end": 4.9},  # mid 4.4 outside
    ]
    assert la.ref_text(words, 2.0, 4.0) == "b c"
    assert la.ref_text(words, 2.0, 4.0, pad=0.5) == "b c d"
    assert la.ref_text(words, 0.0, 1.0) == "A,"


def _write_run(tmp_path: Path, rows: list[dict]) -> Path:
    out = tmp_path / "run"
    (out / "metrics").mkdir(parents=True)
    with open(out / "metrics" / "ab_metrics_s.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["chunk_id", "english", "stt_confidence", "sample_start", "sample_end", "sample_rate"])
        w.writeheader()
        w.writerows(rows)
    return out


def test_report_bands_floors_exclusions_and_empty_refs(tmp_path):
    dg = {
        "AAAAAAAAAAA": [
            {"word": w, "start": 0.5 + i * 0.5, "end": 0.9 + i * 0.5}
            for i, w in enumerate(["one", "two", "three", "four", "five", "six"])
        ],
        "BBBBBBBBBBB": [],
    }
    r = lambda i, t, c, s, e: {
        "chunk_id": i,
        "english": t,
        "stt_confidence": c,
        "sample_start": s * 48000,
        "sample_end": e * 48000,
        "sample_rate": 48000,
    }
    out = _write_run(
        tmp_path,
        [
            r(1, "One two three four five six", 0.9, 0, 4),  # good, WER 0
            r(2, "won too tree for", 0.0, 0, 3),  # conf 0, 4 words: never floor-dropped (needs > 4)
            r(3, "one two free four five six", 0.05, 0, 4),  # 1 error of 6, floor-dropped
            r(4, "music music music music music", 0.0, 12, 14),  # empty reference
            r(5, "x y", 0.5, 9, 12),  # boundary
            r(6, "x y", 0.5, 10.2, 10.8),  # gap
        ],
    )
    rep = la.make_report(out, {"sources": SOURCES}, dg, pad=0.0, norm=str.lower)
    assert rep["n_finals"] == 6 and rep["excluded"] == {"boundary": 1, "gap": 1} and rep["n_empty_ref"] == 1
    bands = {b["band"]: b for b in rep["bands"]}
    assert bands["(0.5,1.0]"]["n"] == 1 and bands["(0.5,1.0]"]["wer_corpus"] == 0.0
    assert bands["0.0"]["n"] == 2 and bands["(0,0.1]"]["n"] == 1
    assert bands["(0,0.1]"]["wer_corpus"] == pytest.approx(1 / 6)
    floors = {f["floor"]: f["all_dropped"]["n"] for f in rep["floors"]}
    assert floors == {0.0: 1, 0.05: 2, 0.1: 2, 0.2: 2}  # final 4 (5 words, conf 0) and final 3
    dropped = {d["chunk_id"]: d for d in rep["dropped"]}
    assert set(dropped) == {"3", "4"} and dropped["3"]["floor"] == 0.05 and dropped["4"]["ref"] == ""
    assert "one two free" in dropped["3"]["hyp"] and dropped["3"]["wer"] == pytest.approx(1 / 6)


def test_cli_writes_json(tmp_path, monkeypatch):
    monkeypatch.setattr("evals.metrics_stt.get_normalizer", lambda lang="en": str.lower)
    out = _write_run(
        tmp_path,
        [
            {
                "chunk_id": 1,
                "english": "one",
                "stt_confidence": 0.9,
                "sample_start": 0,
                "sample_end": 48000,
                "sample_rate": 48000,
            }
        ],
    )
    side = tmp_path / "s.wav.json"
    side.write_text(json.dumps({"sources": SOURCES}))
    dgdir = tmp_path / "dg"
    dgdir.mkdir()
    (dgdir / "Talk_One_AAAAAAAAAAA.deepgram.json").write_text(
        json.dumps({"words": [{"word": "one", "start": 0.2, "end": 0.6}]})
    )
    (dgdir / "Talk_Two_BBBBBBBBBBB.deepgram.json").write_text(json.dumps({"words": []}))
    js = tmp_path / "o.json"
    assert la.main([str(out), "--sidecar", str(side), "--deepgram-dir", str(dgdir), "--json", str(js)]) == 0
    assert json.loads(js.read_text())["n_finals"] == 1
