"""Tests for evals.e2e_cascade with a fake candidate and fake transcripts. No model, no audio."""

from __future__ import annotations

import json

import pytest

from evals import e2e_cascade as e

SEGS = ["alpha beta gamma", "delta epsilon", "zeta eta theta iota"]


class FakeCand:
    def __init__(self, text):
        self.text, self.calls = text, []

    def load(self, device):
        self.device = device

    def describe(self):
        return {"name": "fake"}

    def transcribe(self, paths, lang):
        self.calls.append(list(paths))
        return [self.text] + [""] * (len(paths) - 1)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "sermon_segments", lambda vid: SEGS)
    monkeypatch.setattr(e, "audio_for", lambda vid: ("/x.wav", 65.0))
    monkeypatch.setattr(e, "cut_clip", lambda a, t0, t1, d: None)
    monkeypatch.setattr(e.test_ledger, "enforce", lambda *a, **k: [])
    rows = [{"id": "vid-0001", "src": SEGS[1], "refs": ["x"]}, {"id": "vid-0002", "src": SEGS[2]}]
    s = tmp_path / "dev.jsonl"
    s.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return tmp_path, s, monkeypatch


def run(env, text, extra=()):
    tmp, s, mp = env
    cand = FakeCand(text)
    mp.setattr(e, "get_candidate", lambda n: cand)
    out = tmp / "o.jsonl"
    rc = e.main(["--set", str(s), "--candidate", "fake", "--out", str(out), "--tmpdir", str(tmp), *extra])
    return rc, out, cand


def test_window_spans():
    assert e.window_spans(65.0, 30.0) == [(0.0, 30.0), (30.0, 60.0), (60.0, 65.0)]
    assert e.window_spans(30.0, 30.0) == [(0.0, 30.0)]
    assert e.window_spans(0.0) == []


def test_alignment_uses_all_segments_and_keeps_fields(env):
    # "alpha beta gamma" belongs to the unsampled segment 0. Aligning only rows 1-2 would push it into row 1.
    rc, out, cand = run(env, "alpha beta gamma delta epsilon zeta eta theta iota")
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rc == 0
    assert [r["src_asr"] for r in rows] == ["delta epsilon", "zeta eta theta iota"]
    assert rows[0]["refs"] == ["x"] and rows[0]["src"] == SEGS[1]
    assert len(cand.calls[0]) == 3  # one batch of three windows


def test_mismatch_refuses_sermon(env):
    tmp, s, mp = env
    mp.setattr(e, "sermon_segments", lambda vid: ["other", "words", "here"])
    rc, out, _ = run(env, "anything")
    man = json.loads(out.with_suffix(".manifest.json").read_text())
    assert rc == 0 and out.read_text() == ""
    assert man["n_in"] == 2 and man["n_out"] == 0
    assert man["refused"][0]["vid"] == "vid" and "mismatch" in man["refused"][0]["reason"]


def test_manifest_keys_and_wer(env):
    _, out, _ = run(env, "alpha beta gamma delta epsilon zeta eta theta")  # 1 deletion of 9 ref words
    man = json.loads(out.with_suffix(".manifest.json").read_text())
    for k in (
        "set",
        "candidate",
        "describe",
        "win_s",
        "segmentation",
        "n_in",
        "n_out",
        "sha256",
        "per_sermon",
        "refused",
    ):
        assert k in man
    assert man["segmentation"] == "mwer (evals.mwer_align) over all sermon segments"
    ps = man["per_sermon"]["vid"]
    assert set(ps) == {"n_words_ref", "n_words_hyp", "wer", "seconds"}
    assert ps["n_words_ref"] == 9 and ps["n_words_hyp"] == 8 and ps["wer"] == pytest.approx(1 / 9)


def test_longform_wer_hand_checked():
    # ref "a b c d", hyp "a x c": one substitution, one deletion -> 2/4
    assert e.longform_wer("A, b c d.", "a x c") == (0.5, 4, 3)


def test_existing_out_refused(env):
    tmp, s, mp = env
    (tmp / "o.jsonl").write_text("x")
    with pytest.raises(SystemExit, match="exists"):
        run(env, "t")
