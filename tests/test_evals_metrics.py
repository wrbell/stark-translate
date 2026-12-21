"""Tests for the eval v2 metrics, schema and runner. No model is loaded."""

import json

import pytest

from evals import metrics_mt, metrics_stream, metrics_stt, run, schema
from evals.tiers import TIERS


def test_wer_edit_distance_and_raw_vs_normalized():
    assert metrics_stt.edit_distance(["a", "b", "c"], ["a", "x", "c", "d"]) == 2
    refs, hyps = ["Hello, World."], ["hello world"]
    assert metrics_stt.wer(refs, hyps) == 1.0  # raw: case and punctuation count
    norm = lambda s: "".join(c for c in s.lower() if c.isalnum() or c == " ")
    assert metrics_stt.wer(refs, hyps, norm) == 0.0


def test_get_normalizer_fails_loudly(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("whisper_normalizer"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError, match="no fallback"):
        metrics_stt.get_normalizer("en")


def test_per_group_wer_and_term_recall():
    r = metrics_stt.per_group_wer(["s1", "s1", "s2"], ["a b", "c d", "e f"], ["a b", "c x", "e f"])
    assert r == {"s1": 0.25, "s2": 0.0}
    t = metrics_stt.term_recall(
        ["the Atonement and propitiation", "no terms here"],
        ["the atonement and", "nothing"],
        ["atonement", "propitiation", "grace"],
    )
    assert t["recall"] == 0.5 and t["expected"] == 2 and "grace" not in t["per_term"]


def test_metricx_input_format_and_direction():
    assert metrics_mt.metricx_input("s", "h", None) == "source: s candidate: h"
    assert metrics_mt.metricx_input("s", "h", "r") == "source: s candidate: h reference: r"
    assert metrics_mt.build_scorer("metricx-xl-qe").higher_is_better is False
    assert metrics_mt.build_scorer("metricx-large-ref").normalize([1.0, 3.0]) == [-1.0, -3.0]
    with pytest.raises(KeyError):
        metrics_mt.build_scorer("nope")


def test_comet_multi_ref_takes_mean_by_default():
    sc = metrics_mt.CometScorer("comet22", "x", qe=False)
    sc._predict = lambda data: [float(len(d["ref"])) for d in data]  # fake model
    assert sc.score(["s1", "s2"], ["h1", "h2"], [["a", "abc"], ["zz"]]) == [2.0, 2.0]
    assert sc.last_ref_scores == [[1.0, 3.0], [2.0]]
    best = metrics_mt.CometScorer("comet22", "x", qe=False, ref_agg="best")
    best._predict = sc._predict
    assert best.score(["s1", "s2"], ["h1", "h2"], [["a", "abc"], ["zz"]]) == [3.0, 2.0]


def test_hypothesis_equal_to_one_reference_gets_the_mean_not_the_max():
    # a fake model: 1.0 when the hypothesis equals the reference, else 0.0
    sim = lambda data: [1.0 if d["mt"] == d["ref"] else 0.0 for d in data]
    sc = metrics_mt.CometScorer("comet22", "x", qe=False)
    sc._predict = sim
    assert sc.score(["s"], ["gemini ref"], [["gemini ref", "codex ref"]]) == [0.5]
    mx = metrics_mt.MetricXScorer("x", "large", qe=False)
    mx._predict = lambda texts: [0.0 if t.endswith("reference: A") else 10.0 for t in texts]  # lower is better
    assert mx.score(["s"], ["A"], [["A", "B"]]) == [5.0]  # mean, not the min 0.0
    assert metrics_mt.MetricXScorer("x", "large", qe=False, ref_agg="best")._agg([[0.0, 10.0]]) == [0.0]


def test_aggregate_refs_direction():
    agg = metrics_mt.aggregate_refs
    assert agg([[1.0, 3.0]], "mean", True) == [2.0]
    assert agg([[1.0, 3.0]], "best", True) == [3.0]
    assert agg([[1.0, 3.0]], "best", False) == [1.0]  # MetricX: the lowest is best
    with pytest.raises(ValueError):
        agg([[1.0]], "median", True)


def test_pinned_revisions_cover_every_metric_model():
    lock = metrics_mt.load_metric_lock()
    ids = {
        metrics_mt.build_scorer(n).model_id
        for n in ("comet22", "xcomet-xl", "cometkiwi", "metricx-large-ref", "metricx-xl-qe")
    }
    ids |= set(metrics_mt.MT5_TOKENIZERS.values())
    assert ids <= set(lock)
    assert all(len(lock[i]) == 40 for i in ids)
    assert metrics_mt.pinned_revision("google/mt5-xl") == lock["google/mt5-xl"]
    with pytest.raises(KeyError, match="not pinned"):
        metrics_mt.pinned_revision("nobody/unknown")

    qe = metrics_mt.CometScorer("cometkiwi", "x", qe=True)
    qe._predict = lambda data: [float(len(d["mt"])) for d in data]
    assert qe.score(["s"], ["hyp"], [[]]) == [3.0]


def test_stream_metrics():
    ev = [
        {"event": "speech_start", "utterance_id": 1, "t_ms": 0},
        {"event": "partial", "utterance_id": 1, "t_ms": 400, "text": "the lord"},
        {"event": "partial", "utterance_id": 1, "t_ms": 800, "text": "the lord is"},
        {"event": "partial", "utterance_id": 1, "t_ms": 1200, "text": "the word is"},
        {"event": "speech_end", "utterance_id": 1, "t_ms": 1500},
        {"event": "final", "utterance_id": 1, "t_ms": 2300, "text": "the word is"},
    ]
    m = metrics_stream.stream_metrics(ev)
    assert m["time_to_first_partial_ms"]["p50"] == 400
    assert m["final_latency_ms"]["p50"] == 800
    # shown = 8 + 11 chars; revised = 0 + 7 ("lord is" vs "word is" after the shared prefix "the ")
    assert m["partial_stability"] == pytest.approx(1 - 7 / 19)
    assert m["flicker_per_s"] == pytest.approx(1 / 0.8)
    alt = metrics_stream.stream_metrics([{"type": "final", "chunk_id": 1, "ts": 1.0, "speech_end_to_final_ms": 700}])
    assert alt["final_latency_ms"]["p99"] == 700


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_schema_validation(tmp_path):
    good = {"id": "a", "stratum": "s", "src": "x", "refs": ["y"], "lang_pair": "en-es"}
    _write(tmp_path / "d.jsonl", [good])
    assert schema.load_dataset(tmp_path / "d.jsonl")[0].refs == ("y",)
    for bad in ({**good, "refs": []}, {**good, "lang_pair": "fr-en"}, {k: v for k, v in good.items() if k != "id"}):
        _write(tmp_path / "b.jsonl", [bad])
        with pytest.raises(schema.SchemaError):
            schema.load_dataset(tmp_path / "b.jsonl")
    _write(tmp_path / "b.jsonl", [good, good])
    with pytest.raises(schema.SchemaError, match="duplicate"):
        schema.load_dataset(tmp_path / "b.jsonl")
    segs = schema.load_dataset(tmp_path / "d.jsonl")
    with pytest.raises(schema.SchemaError, match="no output"):
        schema.pair(segs, {})


class FakeScorer(metrics_mt.Scorer):
    def __init__(self, name, fn, hib=True):
        self.name, self.fn, self.higher_is_better = name, fn, hib

    def score(self, src, hyp, refs):
        return [self.fn(h) for h in hyp]


def _mt_fixture(n=40):
    segs = [
        schema.Segment(f"i{i}", "bible" if i % 2 else "sermon", "src", ("ref",), "en-es", group=f"g{i % 4}")
        for i in range(n)
    ]
    return segs, {s.id: "good" for s in segs}, {s.id: "bad" for s in segs}


def test_runner_gate_pass_and_fail():
    segs, good, bad = _mt_fixture()
    cfg = {**TIERS["smoke"], "mt_metrics": ["xcomet-xl", "metricx-xl-ref"], "resamples": 300}
    scorers = {
        "xcomet-xl": FakeScorer("xcomet-xl", lambda h: 1.0 if h == "good" else 0.0),
        "metricx-xl-ref": FakeScorer(
            "metricx-xl-ref", lambda h: 2.0 if h == "bad" else 1.0, hib=False
        ),  # lower is better
    }
    ok = run.run_eval("mt", "smoke", segs, good, bad, scorers=scorers, tier_cfg=cfg)
    assert ok["gate"]["verdict"] == "pass"
    assert ok["metrics"]["metricx-xl-ref"]["overall"]["delta"] > 0  # direction normalized
    assert set(ok["metrics"]["xcomet-xl"]["strata"]) == {"bible", "sermon"}
    worse = run.run_eval("mt", "smoke", segs, bad, good, scorers=scorers, tier_cfg=cfg)
    assert worse["gate"]["verdict"] == "fail"
    assert "# Eval v2 report" in run.render_md(ok)


def test_gate_term_judge_and_incomplete(tmp_path):
    segs, good, bad = _mt_fixture(20)
    scorers = {  # the metric claim needs MetricX and XCOMET both significant (#286)
        "xcomet-xl": FakeScorer("xcomet-xl", lambda h: 1.0 if h == "good" else 0.0),
        "metricx-xl-ref": FakeScorer("metricx-xl-ref", lambda h: 2.0 if h == "bad" else 1.0, hib=False),
    }
    cfg = {**TIERS["release"], "mt_metrics": ["xcomet-xl", "metricx-xl-ref"], "resamples": 200}
    r = run.run_eval("mt", "release", segs, good, bad, scorers=scorers, tier_cfg=cfg)
    assert r["gate"]["verdict"] == "incomplete" and r["gate"]["missing_inputs"] == ["term_suite", "judge"]
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"judges": {"hydrogen": {"pass": True}, "neon-high": {"pass": True}}}))
    r = run.run_eval(
        "mt",
        "release",
        segs,
        good,
        bad,
        scorers=scorers,
        tier_cfg=cfg,
        term_results={"names": {"ci_high": -0.1}},
        judge={"verdict": "pass"},
    )
    assert r["gate"]["verdict"] == "fail" and "names" in r["gate"]["reasons"][0]
    r = run.run_eval(
        "mt",
        "release",
        segs,
        good,
        bad,
        scorers=scorers,
        tier_cfg=cfg,
        term_results={
            "names": {"regression": False},
            "_meta": {
                "subset": "full",
                "n_items": 9,
                "expected_classes": ["names"],
                "excluded_splits": [],
                "items_sha256": "a" * 64,
                "system_sha256": "s" * 64,
                "control_sha256": "c" * 64,
                "lemmatizer": "spacy:es_core_news_md",
            },
        },
        term_items_sha="a" * 64,
        term_hyp_sha={"system_sha256": "s" * 64, "control_sha256": "c" * 64},
        judge=[
            {
                "verdict": "pass",
                "judges": ["hydrogen", "neon-high"],
                "mode": m,
                "inputs": HASHES,
                "n_segments": len(segs),
                "n_by_judge": {"hydrogen": len(segs), "neon-high": len(segs)},
                "report": {"n": len(segs), "judges": {k: s for k in ("hydrogen", "neon-high")}},
            }
            for m, s in (
                ("pairwise", {"win_rate": 0.6, "ci_low": 0.55, "lower_1s": 0.55}),
                ("mqm", {"delta": {"delta": 0.0, "upper": 0.0}}),
            )
        ],
        calibration_path=cal,
        ids=HASHES,  # the release tier needs input hashes on the verdict (Addendum 2026-12-20)
    )
    assert r["gate"]["verdict"] == "pass"


HASHES = {"candidate_sha256": "a" * 64, "control_sha256": "b" * 64, "set_sha256": "c" * 64}


def test_stt_runner_with_injected_normalizer():
    segs = [
        schema.Segment(f"i{i}", "sermon", "a.wav", ("the grace of god",), "en-es", group=f"s{i % 3}") for i in range(12)
    ]
    sysout = {s.id: "the grace of god" for s in segs}
    ctl = {s.id: "the grace of dog" for s in segs}
    cfg = {**TIERS["smoke"], "resamples": 200}
    r = run.run_eval("stt", "smoke", segs, sysout, ctl, normalizer=str.lower, tier_cfg=cfg)
    assert r["metrics"]["wer"]["overall"]["delta"] > 0  # lower WER is better, so positive
    assert r["gate"]["verdict"] == "pass"  # WER gain is a claim; the guardrail holds
