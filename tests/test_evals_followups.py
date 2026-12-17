"""Tests for evals.term_fixes and evals.mt_dev_v2. evals.llm is mocked; no model runs."""

from __future__ import annotations

import collections
import json

from evals import build_mt_sets as bm
from evals import decontam as dc
from evals import mt_dev_v2 as m
from evals import term_fixes as tf


def item(i, accepted, forbidden):
    return {"id": i, "term": "James", "accepted": accepted, "forbidden": forbidden, "sense": "x"}


def verdict(v, acc=(), forb=()):
    return {"verdict": v, "reason": "r", "fix_accepted": list(acc), "fix_forbidden": list(forb), "fix_sense": ""}


def test_fix_needs_both_judges():
    its = [item("a", ["Jacobo"], ["Santiago"]), item("b", ["Jacobo"], ["Santiago"])]
    j = {
        "h": {"a": verdict("item_error", ["Santiago"]), "b": verdict("model_error")},
        "t": {"a": verdict("item_error", ["Santiago"]), "b": verdict("item_error", ["Santiago"])},
    }
    new, log = tf.apply_fixes(its, j)
    assert [x["id"] for x in log] == ["a"]
    assert new[0]["accepted"] == ["Jacobo", "Santiago"] and new[0]["forbidden"] == []
    assert new[0]["v1_forbidden"] == ["Santiago"]
    assert new[1] == its[1]  # one judge said model_error: unchanged


def test_fix_keeps_forbidden_when_no_judge_removes_it():
    it = item("a", ["Jacobo"], ["Santiago", "Jacob"])
    v = [verdict("item_error", ["James"], ["Jacob"]), verdict("item_error", ["James"], ["Jacob"])]
    assert tf.consensus_fix(it, v) == {"accepted": ["Jacobo", "James"], "forbidden": ["Jacob"]}


def test_agreement_counts():
    j = {"h": {"a": verdict("item_error"), "b": verdict("model_error")},
         "t": {"a": verdict("item_error"), "b": verdict("item_error")}}  # fmt: skip
    r = tf.agreement(j, ["a", "b"])
    assert r["agree"] == 1 and r["rate"] == 0.5


def test_route_is_stable_and_balanced():
    ids = [f"S-{i:04d}" for i in range(2000)]
    assert m.route(ids[0]) == m.route(ids[0])
    c = collections.Counter(m.route(i)[0] for i in ids)
    both = sum(m.route(i)[1] for i in ids)
    assert abs(c["hydrogen"] - 1000) < 120 and abs(both - 400) < 80


def test_kappa():
    assert m.cohen_kappa([]) is None
    assert m.cohen_kappa([(True, True), (False, False)]) == 1.0


def test_adjudicate_split_and_second_opinion(monkeypatch):
    items = [{"id": f"S-{i:04d}", "en": "e", "a": "a", "b": "b"} for i in range(60)]
    calls = collections.Counter()

    def fake(model, chunk, build, schema, **kw):
        calls[model] += len(chunk)
        # hydrogen says different for every id ending in 0; terra always says same
        return [
            {"id": x["id"], "same": not (model == "hydrogen" and x["id"].endswith("0")), "reason": "r"} for x in chunk
        ]

    monkeypatch.setattr(m.llm, "batch_json", fake)
    kept, dropped, st = m.adjudicate(items)
    assert len(kept) + len(dropped) == 60 and not dropped  # terra rescues every hydrogen dispute
    assert st["overlap"]["n"] > 0 and st["overlap"]["hydrogen_diff_terra_same"] >= 0
    assert all(k["adjudication"] in ("agree", "split_kept") for k in kept)
    assert calls["hydrogen"] > 0 and calls["terra"] > 0


def test_adjudicate_drops_when_both_say_different(monkeypatch):
    items = [{"id": f"S-{i:04d}", "en": "e", "a": "a", "b": "b"} for i in range(10)]
    monkeypatch.setattr(
        m.llm,
        "batch_json",
        lambda model, chunk, *a, **k: [{"id": x["id"], "same": False, "reason": model} for x in chunk],
    )
    kept, dropped, st = m.adjudicate(items)
    assert not kept and len(dropped) == 10 and set(dropped[0]["reasons"]) == {"hydrogen", "terra"}


def test_pick_extra_prefers_few_sft_rows():
    pool = [{"id": f"X{i:02d}", "type": "gospel", "date": "2020-01-01", "speakers": "A"} for i in range(10)]
    rows = collections.Counter({p["id"]: (3 if i < 4 else 20) for i, p in enumerate(pool)})
    got = {s["id"] for s in m.pick_extra(pool, rows, 4)}
    assert got == {"X00", "X01", "X02", "X03"}
    assert len(m.pick_extra(pool, rows, 6)) == 6  # falls back to the next by row count


def test_mt_dev_extra_is_protected(tmp_path, monkeypatch):
    p = tmp_path / "mt_splits.json"
    p.write_text(json.dumps({"mt_test": [{"id": "T"}], "mt_dev": [{"id": "D"}], "mt_dev_extra": [{"id": "E"}]}))
    monkeypatch.setattr(dc, "MT_REGISTRY", p)
    assert dc.load_mt_ids()["mt_dev"] == {"D", "E"}
    assert bm.dc is dc


def test_leak_filter_drops_matching_rows():
    rows = [{"src": "the quick brown fox jumps over the lazy dog today", "sermon": "A"},
            {"src": "a completely different sentence about grace and mercy here", "sermon": "A"}]  # fmt: skip
    train = [{"en": "The quick brown fox jumps over the lazy dog today."}]
    clean, leaked = m.leak_filter(rows, train)
    assert [r["src"] for r in leaked] == [rows[0]["src"]] and clean == [rows[1]]
