"""Tests for evals.direct_st with a fake candidate and fake transcripts. No model, no audio, no GPU."""

from __future__ import annotations

import itertools
import json

import pytest

from evals import direct_st as d
from evals import schema

ROWS = [
    {"id": "v1-0000", "stratum": "x", "src": "a b", "refs": ["A B"], "lang_pair": "en-es", "group": "v1"},
    {"id": "v1-0001", "stratum": "x", "src": "c d", "refs": ["C D"], "lang_pair": "en-es", "group": "v1"},
    {"id": "v1-0002", "stratum": "x", "src": "e f", "refs": ["E F"], "lang_pair": "en-es", "group": "v1"},
]
SPANS = {"v1-0000": (0.0, 1.0), "v1-0001": (2.0, 3.5), "v1-0002": (4.0, 4.5)}


class FakeCand:
    def __init__(self):
        self.calls = []

    def load(self, device):
        self.device = device

    def describe(self):
        return {"name": "fake-ast", "target_lang": "es"}

    def transcribe(self, paths, lang):
        self.calls.append((list(paths), lang))
        return [f"es:{p.rsplit('/', 1)[-1]}" for p in paths]


class FakeVram:
    peak_gb = 4.25

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def env(monkeypatch, tmp_path):
    full = tmp_path / "dev_v2.jsonl"
    paired = tmp_path / "dev_v2_cascade2.jsonl"
    write_jsonl(full, ROWS)
    write_jsonl(paired, [ROWS[0], ROWS[2]])  # the paired set drops row 1
    clock = itertools.count(0, 0.25)
    cand = FakeCand()
    monkeypatch.setattr(d, "get_candidate", lambda name: cand)
    monkeypatch.setattr(d, "find_transcript", lambda vid: tmp_path / f"{vid}.deepgram.json")
    (tmp_path / "v1.deepgram.json").write_text(json.dumps({"audio_path": "/x.wav", "words": []}))
    monkeypatch.setattr(d, "row_spans", lambda rows, dg, margin=0.3: SPANS)
    monkeypatch.setattr(d, "row_max_gaps", lambda rows, dg: {r["id"]: 0.0 for r in rows})
    monkeypatch.setattr(d, "cut_clip", lambda audio, t0, t1, dest: None)
    monkeypatch.setattr(d, "VramSampler", FakeVram)
    monkeypatch.setattr(d, "seen_corpora", lambda vid: ["whisper_sttdata_198k"])
    monkeypatch.setattr(d.test_ledger, "enforce", lambda *a, **k: [])
    monkeypatch.setattr(d.time, "perf_counter", lambda: next(clock))
    return tmp_path, full, paired, cand


def run(tmp_path, full, paired, *extra):
    argv = ["--set", str(full), "--ids-from", str(paired), "--out", str(tmp_path / "root"), "--arm", "canary_ast",
            "--tmpdir", str(tmp_path), *extra]  # fmt: skip
    return d.main(argv)


def test_arm_covers_exactly_the_paired_ids_and_pairs_with_the_set(env):
    tmp, full, paired, cand = env
    assert run(tmp, full, paired) == 0
    out = tmp / "root" / "canary_ast" / "sermon_en_es.jsonl"
    hyps = schema.load_outputs(out)
    assert sorted(hyps) == ["v1-0000", "v1-0002"]
    schema.pair(schema.load_dataset(paired), hyps, "canary_ast")  # no missing ids
    assert [c[1] for c in cand.calls] == ["en", "en"]
    assert all(len(c[0]) == 1 for c in cand.calls)  # one clip per call: a per-clip latency


def test_latency_per_clip_and_meta(env):
    tmp, full, paired, _ = env
    run(tmp, full, paired)
    arm = tmp / "root" / "canary_ast"
    rows = [json.loads(x) for x in (arm / "sermon_en_es.jsonl").read_text().splitlines()]
    assert [r["latency_ms"] for r in rows] == [250.0, 250.0]
    meta = json.loads((arm / "meta.json").read_text())
    st = meta["sets"]["sermon_en_es"]
    assert st["n"] == 2 and st["errors"] == 0 and st["latency_ms_p50"] == 250.0 and st["vram_peak_gb"] == 4.25
    assert meta["label"] == "canary_ast" and meta["task"] == "direct-st"
    assert meta["segmentation"].startswith("oracle")
    assert meta["control_stt_seen"] == {"v1": ["whisper_sttdata_198k"]}


def test_existing_out_refused(env):
    tmp, full, paired, _ = env
    (tmp / "root").mkdir()
    with pytest.raises(SystemExit, match="refusing"):
        run(tmp, full, paired)


def test_paired_id_without_span_or_with_gap_fails_loudly(env, monkeypatch):
    tmp, full, paired, _ = env
    monkeypatch.setattr(d, "row_spans", lambda rows, dg, margin=0.3: {"v1-0000": (0.0, 1.0)})
    with pytest.raises(SystemExit, match="v1-0002"):
        run(tmp, full, paired)
    monkeypatch.setattr(d, "row_spans", lambda rows, dg, margin=0.3: SPANS)
    monkeypatch.setattr(d, "row_max_gaps", lambda rows, dg: {r["id"]: 9.0 for r in rows})
    with pytest.raises(SystemExit, match="gap"):
        run(tmp, full, paired)


def test_paired_id_not_in_full_set_refused(env):
    tmp, full, paired, _ = env
    write_jsonl(paired, [{**ROWS[0], "id": "v1-0009"}])
    with pytest.raises(SystemExit, match="v1-0009"):
        run(tmp, full, paired)
