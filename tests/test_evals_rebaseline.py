"""Tests for evals/rebaseline.py with fake scorers and tiny files. No model loads."""

import json

import pytest

from evals import rebaseline


class FakeScorer:
    higher_is_better = True

    def __init__(self, bump=0.0):
        self.calls = 0

    def score(self, src, hyp, refs):
        self.calls += 1
        return [float(len(h)) for h in hyp]


def _segs(n=8):
    return [
        {
            "id": f"s{i}",
            "stratum": "plain",
            "src": f"src {i}",
            "refs": ["ref aa"],
            "lang_pair": "en-es",
            "group": f"g{i % 4}",
        }
        for i in range(n)
    ]


def _setup(tmp_path, monkeypatch):
    data = tmp_path / "data" / "mt_sermon_en_es"
    data.mkdir(parents=True)
    (data / "dev.jsonl").write_text("\n".join(json.dumps(s) for s in _segs()) + "\n")
    root = tmp_path / "runs"
    for arm, pad in (("ctl", "x"), ("sys", "xxx")):
        d = root / arm
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"label": arm}))
        (d / "sermon_en_es.jsonl").write_text(
            "\n".join(json.dumps({"id": f"s{i}", "hyp": pad * (i + 1)}) for i in range(8)) + "\n"
        )
    monkeypatch.setitem(rebaseline.SETS, "sermon_en_es", "mt_sermon_en_es")
    return root, tmp_path / "data"


def test_score_caches_and_report(tmp_path, monkeypatch):
    root, data = _setup(tmp_path, monkeypatch)
    built = []

    def build(name, device):
        built.append(name)
        return FakeScorer()

    rebaseline.score_arms(root, "ctl", build=build, eval_root=data, metrics=["chrf"])
    assert built == ["chrf"]  # one scorer load for all arms
    rebaseline.score_arms(root, "ctl", build=build, eval_root=data, metrics=["chrf"])
    assert built == ["chrf"]  # second pass finds the cache
    rep = rebaseline.build_report(root, "ctl", resamples=200, eval_root=data)
    s = rep["arms"]["sys"]["sets"]["sermon_en_es"]
    d = s["vs_control"]["chrf"]["overall"]
    assert d["delta"] == pytest.approx(2 * 4.5)  # sys is 2 chars longer per char index than ctl, mean index 4.5
    assert d["n_groups"] == 4
    assert rep["arms"]["ctl"]["sets"]["sermon_en_es"]["absolute"]["chrf"]["mean"] == pytest.approx(4.5)


def test_pilot_stats():
    p = rebaseline.pilot_stats(2.0, 100, 10, -0.2, 0.2)
    assert p["mde_iid"] == pytest.approx(2.8 * 2.0 / 10, rel=0.01)
    assert p["mde_clustered"] == pytest.approx(2.8 * 0.4 / 3.92, rel=0.01)


def test_term_accuracy_counts(tmp_path):
    items = [
        {
            "id": "t1",
            "term": "grace",
            "cls": "doctrine",
            "dir": "en-es",
            "src": "grace",
            "accepted": ["gracia"],
            "forbidden": [],
        },
        {
            "id": "t2",
            "term": "faith",
            "cls": "doctrine",
            "dir": "en-es",
            "src": "faith",
            "accepted": ["fe"],
            "forbidden": [],
        },
    ]
    f = tmp_path / "h.jsonl"
    f.write_text(
        json.dumps({"id": "t1", "hyp": "la gracia"}) + "\n" + json.dumps({"id": "t2", "hyp": "confianza"}) + "\n"
    )
    _, res, rep = rebaseline.term_accuracy(items, f)
    assert [r["pass"] for r in res] == [True, False]
    assert rep["overall"]["k"] == 1 and rep["overall"]["n"] == 2


class RefScorer(FakeScorer):
    def score(self, src, hyp, refs):
        self.last_ref_scores = [[float(len(h)), float(len(h)) + 2.0] for h in hyp]
        return [r[0] + 1.0 for r in self.last_ref_scores]


def test_per_reference_scores_are_saved_and_regated(tmp_path, monkeypatch):
    root, data = _setup(tmp_path, monkeypatch)
    rebaseline.score_arms(root, "ctl", build=lambda n, d: RefScorer(), eval_root=data, metrics=["chrf"])
    saved = json.loads((root / "scores" / "sys__sermon_en_es.json").read_text())["chrf"]
    assert saved["ref_scores"][2] == [9.0, 11.0]
    assert rebaseline.load_scores(root, "sys", "sermon_en_es")["chrf"][0][2] == 10.0
    best = rebaseline.reaggregate(saved, "best")
    assert best["values"][2] == 11.0 and rebaseline.reaggregate(saved, "mean")["values"][2] == 10.0


def test_old_score_files_still_load(tmp_path):
    (tmp_path / "scores").mkdir()
    old = {"chrf": {"values": [1.0, 2.0], "higher_is_better": True}}
    (tmp_path / "scores" / "a__sermon_en_es.json").write_text(json.dumps(old))
    assert rebaseline.load_scores(tmp_path, "a", "sermon_en_es") == {"chrf": ([1.0, 2.0], True)}
    assert rebaseline.reaggregate(old["chrf"], "mean") is None  # no per-reference data in an old file
