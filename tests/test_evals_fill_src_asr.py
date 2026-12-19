"""Tests for evals.fill_src_asr: pure span, padding and row-rewrite helpers. No model, no audio."""

from __future__ import annotations

import json

import pytest

from evals import fill_src_asr as f

DG = {
    "duration": 10.0,
    "words": [
        {"word": w, "start": i * 1.0, "end": i * 1.0 + 0.5}
        for i, w in enumerate(["a", "b", "c", "d", "e", "c", "d", "f"])
    ],
}


def test_find_span_and_cursor():
    toks = [w["word"] for w in DG["words"]]
    assert f.find_span(toks, ["c", "d"]) == (2, 4)
    assert f.find_span(toks, ["c", "d"], 3) == (5, 7)
    assert f.find_span(toks, ["c", "d"], 6) == (2, 4)  # falls back to a search from 0
    assert f.find_span(toks, ["x"]) is None
    assert f.find_span(toks, []) is None


def test_pad_span_clips():
    assert f.pad_span(0.1, 9.9, 0.3, 10.0) == (0.0, 10.0)
    assert f.pad_span(2.0, 3.0, 0.3, None) == (1.7, 3.3)


def test_row_spans_and_missing():
    rows = [{"id": "v-0002", "src": "c d"}, {"id": "v-0001", "src": "a b"}, {"id": "v-0009", "src": "zzz"}]
    spans = f.row_spans(rows, DG, margin=0.25)
    assert spans == {"v-0001": (0.0, 1.75), "v-0002": (1.75, 3.75)}


def test_row_spans_stop_at_neighbour_words():
    """The margin never reaches into the previous or next Deepgram word (Carbon 0657 F1: bleed into 203/848 rows)."""
    dg = {
        "duration": 3.0,
        "words": [
            {"word": "a", "start": 0.0, "end": 0.5},
            {"word": "b", "start": 0.6, "end": 1.0},
            {"word": "c", "start": 1.05, "end": 1.5},
        ],
    }
    spans = f.row_spans([{"id": "v-0001", "src": "b"}], dg, margin=0.3)
    assert spans == {"v-0001": (0.5, 1.05)}
    spans = f.row_spans([{"id": "v-0001", "src": "a"}, {"id": "v-0002", "src": "c"}], dg, margin=0.3)
    assert spans == {"v-0001": (0.0, 0.6), "v-0002": (1.0, 1.8)}


def test_rewrite_row_keeps_gold_src():
    row = {"id": "v-1", "src": "gold", "refs": ["r"], "src_asr": None}
    new = f.rewrite_row(row, "asr")
    assert new == {"id": "v-1", "src": "gold", "src_asr": "asr", "refs": ["r"]}
    assert "src_gold" not in new
    assert row["src_asr"] is None


def test_row_max_gaps():
    dg = {
        "words": [
            {"word": w, "start": s, "end": e} for w, s, e in [("a", 0, 1), ("b", 1.2, 2), ("c", 9, 10), ("d", 10, 11)]
        ]
    }
    rows = [{"id": "v-1", "src": "a b"}, {"id": "v-2", "src": "b c d"}]
    gaps = f.row_max_gaps(rows, dg)
    assert gaps["v-1"] == pytest.approx(0.2)
    assert gaps["v-2"] == pytest.approx(7.0)


def test_max_gap_constant_is_fixed():
    assert f.MAX_GAP_S == 3.0


def test_refuses_test_set(tmp_path):
    p = tmp_path / "test.jsonl"
    p.write_text(json.dumps({"id": "x", "group": "g", "src": "a"}) + "\n")
    with pytest.raises(SystemExit, match="test set"):
        f.main(["--set", str(p), "--out", str(tmp_path / "o.jsonl")])
