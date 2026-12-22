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
    chunks = chunk_words(words, target=8.0, max_len=25.0)
    assert sum(c["en"].count("word") for c in chunks) == 40
    assert chunks[0]["end"] <= chunks[0]["start"] + 25.0
    assert chunks[0]["en"].endswith("word19")  # break at the 1.0 s pause
    assert all(c["start"] < c["end"] for c in chunks)


def test_chunks_never_exceed_max_len():
    chunks = chunk_words(_words(200), target=8.0, max_len=12.0)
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


def test_guarded_ids_refuses_real_registry_sermons():
    from training.build_w17_chunks import guarded_ids

    got = guarded_ids(["1aJijdTR9zI", "2GGmatglTao", "zzzzzzzzzzz"])
    assert got == {"1aJijdTR9zI": "test", "2GGmatglTao": "dev"}


def test_chunk_edges_are_padded_within_half_the_gap():
    words = _words(40, gap_at={20: 1.0})
    chunks = chunk_words(words, target=8.0, max_len=25.0, duration=100.0)
    first, second = chunks[0], chunks[1]
    assert first["start"] == round(words[0]["start"] - 0.25, 3)  # start gap is large: full 0.25 s
    last_end, next_start = words[19]["end"], words[20]["start"]
    assert first["end"] == round(last_end + 0.25, 3)
    assert second["start"] == round(next_start - 0.25, 3)
    assert first["end"] <= second["start"]


def test_padding_uses_half_of_a_small_gap_and_clamps_to_audio():
    words = [
        {"word": "a" * 30, "start": 0.05, "end": 1.0},
        {"word": "b" * 30, "start": 1.1, "end": 2.0},
    ]
    row = chunk_words(words, target=1.5, max_len=25.0, duration=2.1)
    assert len(row) == 1 and row[0]["start"] == 0.025 and row[0]["end"] == 2.1
    rows = chunk_words(words, target=0.5, max_len=1.0, duration=2.1)
    assert rows[0]["end"] == 1.05 and rows[1]["start"] == 1.05


def test_break_is_at_largest_gap_between_target_and_max_len():
    words = _words(60)
    # small pause (0.7 s) just after target, large pause (2 s) later but before max_len
    for w in words[16:]:
        w["start"] += 0.7
        w["end"] += 0.7
    for w in words[24:]:
        w["start"] += 1.3
        w["end"] += 1.3
    chunks = chunk_words(words, target=8.0, max_len=25.0, duration=500.0)
    assert chunks[0]["en"].endswith("word23")


def test_a_long_silence_before_target_never_makes_a_chunk_longer_than_max_len():
    # a 40 s gap (music, a hymn without words) after word 3: the chunk must not span it
    words = _words(30, gap_at={4: 40.0})
    chunks = chunk_words(words, target=8.0, max_len=25.0)
    assert sum(c["en"].count("word") for c in chunks) == 30
    assert all(c["end"] - c["start"] <= 25.0 for c in chunks)


def test_a_long_silence_ends_the_chunk_even_inside_max_len():
    words = _words(30, gap_at={4: 10.0})  # 10 s without words before the target is reached
    chunks = chunk_words(words, target=8.0, max_len=25.0)
    assert chunks[0]["en"].endswith("word3")
