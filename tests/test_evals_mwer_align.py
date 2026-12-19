"""Tests for evals.mwer_align (DESIGN section 5 cascade aligner)."""

from __future__ import annotations

import itertools
import time

from evals.mwer_align import align_rows, normalize, resegment


def _lev(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j - 1] + (x != y), prev[j] + 1, cur[j - 1] + 1))
        prev = cur
    return prev[-1]


def _cost(pieces: list[list[str]], refs: list[list[str]]) -> int:
    return sum(_lev(p, r) for p, r in zip(pieces, refs, strict=True))


def _brute(hyp: list[str], refs: list[list[str]]) -> int:
    best = None
    for cuts in itertools.combinations_with_replacement(range(len(hyp) + 1), len(refs) - 1):
        b = [0, *cuts, len(hyp)]
        c = _cost([hyp[b[k] : b[k + 1]] for k in range(len(refs))], refs)
        best = c if best is None else min(best, c)
    return best


def _check(hyp, refs):
    out = resegment(hyp, refs)
    assert len(out) == len(refs)
    assert [w for p in out for w in p] == hyp
    return out


def test_identity():
    refs = [["a", "b"], ["c"], ["d", "e", "f"]]
    assert _check([w for r in refs for w in r], refs) == refs


def test_matches_brute_force():
    refs = [["the", "cat", "sat"], ["on", "the", "mat"], ["now"]]
    cases = [
        "the cat on the mat now",  # words missing at a boundary
        "the cat sat down on the big mat now now",  # extra words
        "a b c d e",
        "the sat on mat",
    ]
    for text in cases:
        hyp = text.split()
        assert _cost(_check(hyp, refs), refs) == _brute(hyp, refs), text


def test_empty_hyp_and_empty_refs():
    refs = [["a"], [], ["b", "c"]]
    assert _check([], refs) == [[], [], []]
    assert _check(["a", "b", "c"], refs) == [["a"], [], ["b", "c"]]
    assert _check([], [[]]) == [[]]


def test_normalize():
    assert normalize("Hello, World! It's \"fine\" 'quoted'.") == [
        "hello",
        "world",
        "it's",
        "fine",
        "quoted",
    ]


def test_align_rows_round_trip():
    rows = [
        {"id": 1, "src": "Hello there.", "t": "x"},
        {"id": 2, "src": "How are you?", "t": "y"},
    ]
    out = align_rows("Hello, there. How are you?", rows)
    assert out[0]["src_asr"] == "Hello, there."
    assert out[1]["src_asr"] == "How are you?"
    assert [{k: v for k, v in r.items() if k != "src_asr"} for r in out] == rows


def test_performance_1500():
    ref = [f"w{i % 97}" for i in range(1500)]
    hyp = [w if i % 7 else "zz" for i, w in enumerate(ref)]
    refs = [ref[i : i + 30] for i in range(0, 1500, 30)]
    t0 = time.time()
    out = _check(hyp, refs)
    assert time.time() - t0 < 20
    assert _cost(out, refs) <= 1500 // 7 + 1
