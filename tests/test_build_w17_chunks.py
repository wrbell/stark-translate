"""Tests for training/build_w17_chunks.py (Deepgram words to W17 chunks.json)."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from training.build_w17_chunks import build_chunks, chunk_words, main


def _words(n: int, step: float = 0.5, gap_at: dict[int, float] | None = None) -> list[dict]:
    out, t = [], 1.0
    for i in range(n):
        t += (gap_at or {}).get(i, 0.0)
        out.append({"word": f"word{i}", "start": round(t, 3), "end": round(t + 0.4, 3), "confidence": 0.9})
        t += step
    return out


def test_chunks_break_at_pause_after_target_and_cover_all_words():
    words = _words(40, gap_at={20: 1.0})
    chunks = chunk_words(words, target=8.0, max_len=25.0, pause=0.6)
    assert sum(c["en"].count("word") for c in chunks) == 40
    assert chunks[0]["end"] <= chunks[0]["start"] + 25.0
    assert chunks[0]["en"].endswith("word19")  # break at the 1.0 s pause
    assert all(c["start"] < c["end"] for c in chunks)


def test_chunks_never_exceed_max_len():
    chunks = chunk_words(_words(200), target=8.0, max_len=12.0, pause=0.6)
    assert chunks and all(c["end"] - c["start"] <= 12.0 for c in chunks)


def test_build_chunks_sets_source_and_drops_short_text():
    chunks = build_chunks("Title_(1_1_26)_abcdefghijk", _words(30), min_chars=20)
    assert {c["source"] for c in chunks} == {"Title_(1_1_26)_abcdefghijk"}
    assert build_chunks("Title_abcdefghijk", _words(1), min_chars=20) == []


def test_main_refuses_registry_eval_sermons(tmp_path, monkeypatch):
    dg = tmp_path / "dg"
    dg.mkdir()
    for stem in ("Train_One_AAAAAAAAAAA", "Eval_Two_BBBBBBBBBBB"):
        (dg / f"{stem}.deepgram.json").write_text(json.dumps({"words": _words(60)}))
    (dg / "_deepgram_summary.json").write_text("{}")
    monkeypatch.setattr(
        "training.build_w17_chunks.guarded_ids", lambda ids: {i: "test" for i in ids if i == "BBBBBBBBBBB"}
    )
    out = tmp_path / "out" / "chunks.json"
    stats = main(["--deepgram-dir", str(dg), "--output", str(out), "--no-holdout-filter"])
    rows = json.loads(out.read_text())
    assert {r["source"] for r in rows} == {"Train_One_AAAAAAAAAAA"}
    assert stats["sermons"] == 1 and stats["refused"] == {"BBBBBBBBBBB": "test"}
    assert set(rows[0]) >= {"en", "start", "end", "source"}


def test_drop_unsafe_removes_holdout_text(tmp_path):
    from training.build_w17_chunks import drop_unsafe

    hold = tmp_path / "hold.jsonl"
    hold.write_text(json.dumps({"en": "Bearing shame and scoffing rude"}) + "\n")
    rows = [
        {"en": "bearing shame and scoffing rude.", "start": 0, "end": 5, "source": "A_AAAAAAAAAAA"},
        {"en": "a different sentence entirely here", "start": 5, "end": 9, "source": "A_AAAAAAAAAAA"},
    ]
    kept, dropped = drop_unsafe(rows, [hold])
    assert [r["start"] for r in kept] == [5] and dropped == {"Holdout text overlap (en)": 1}


def test_build_chunks_clamps_to_audio_duration():
    words = _words(30)  # words run past 10 s
    rows = build_chunks("T_abcdefghijk", words, duration=10.0)
    assert max(r["end"] for r in rows) <= 10.0
    assert all(r["start"] < 10.0 for r in rows)
