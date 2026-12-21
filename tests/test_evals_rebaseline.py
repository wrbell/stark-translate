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


def _write_scores(root, arm, **metrics):
    d = root / "scores"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{arm}__sermon_en_es.json").write_text(
        json.dumps({m: {"values": v, "higher_is_better": m != "metricx-xl-ref"} for m, v in metrics.items()})
    )


def _bind(root, rescored, data):
    """Give hand-written score files the binding `score` would write, so the gate counts them."""
    from evals import schema

    segs = schema.load_dataset(data / "mt_sermon_en_es" / "dev.jsonl")
    for arm in ("ctl", "sys"):
        o = schema.load_outputs(root / arm / "sermon_en_es.jsonl")
        bind = rebaseline.score_binding(segs, [o[x.id] for x in segs])
        for r in (root, rescored):
            f = r / "scores" / f"{arm}__sermon_en_es.json"
            if f.exists():
                d = json.loads(f.read_text())
                f.write_text(json.dumps({m: v | {"binding": bind} for m, v in d.items()}))


def _regate(tmp_path, monkeypatch, extra, orig_metrics=("chrf", "metricx-xl-qe"), neural=("comet22", "xcomet-xl")):
    root, data = _setup(tmp_path, monkeypatch)
    rescored = tmp_path / "rescored"
    for arm, base in (("ctl", 0.5), ("sys", 0.6)):
        _write_scores(root, arm, **{m: [base + i / 100 for i in range(8)] for m in orig_metrics})
        _write_scores(rescored, arm, **{m: [base + i / 100 for i in range(8)] for m in neural})
    _bind(root, rescored, data)
    out = tmp_path / "gate.json"
    args = ["regate", "--root", str(root), "--control", "ctl", "--arm", "sys", "--out", str(out)]
    assert (
        rebaseline.main([*args, "--set-file", str(data / "mt_sermon_en_es" / "dev.jsonl"), *extra(root, rescored)]) == 0
    )
    return json.loads(out.read_text()), tmp_path


def test_regate_merges_roots_and_records_sources(tmp_path, monkeypatch):
    rep, _ = _regate(tmp_path, monkeypatch, lambda root, resc: ["--scores-root", str(root), "--scores-root", str(resc)])
    assert {"chrf", "metricx-xl-qe", "comet22", "xcomet-xl"} <= set(rep["metrics"])
    src = rep["score_sources"]["sys"]
    assert src["xcomet-xl"].endswith("rescored") and src["chrf"].endswith("runs")
    assert not any("xcomet" in m for m in rep["gate"]["missing_inputs"])
    assert any("term_suite" in m for m in rep["gate"]["missing_inputs"])


def test_regate_without_xcomet_is_incomplete(tmp_path, monkeypatch):
    rep, _ = _regate(
        tmp_path, monkeypatch, lambda r, resc: ["--scores-root", str(resc)], neural=("comet22",), orig_metrics=()
    )
    assert rep["gate"]["verdict"] == "incomplete" and any("xcomet" in m for m in rep["gate"]["missing_inputs"])


def test_regate_takes_terms_report(tmp_path, monkeypatch):
    tr = tmp_path / "terms.json"
    tr.write_text(
        json.dumps(
            {
                "terms": {
                    "gate": {
                        "doctrine": {"lower_bound_1s": 0.01, "n": 50, "improvement": True},
                        "_meta": {
                            "subset": "full",
                            "n_items": 50,
                            "expected_classes": ["doctrine"],
                            "excluded_splits": ["test"],
                            "items_sha256": "a" * 64,
                            "lemmatizer": "spacy:es_core_news_md",
                        },
                    }
                }
            }
        )
    )
    rep, _ = _regate(
        tmp_path,
        monkeypatch,
        lambda root, resc: ["--scores-root", str(root), "--scores-root", str(resc), "--terms-report", str(tr)],
    )
    assert any("term_suite" in m for m in rep["gate"]["missing_inputs"])  # unbound: no term files given


def _bound_terms(tmp_path, sys_text="x"):
    """A terms report plus the item and hypothesis files it was scored on (hashes match)."""
    import hashlib

    from evals import terms

    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"id": "t1", "class": "doctrine", "split": "dev"}) + "\n")
    sysf, ctlf = tmp_path / "t_sys.jsonl", tmp_path / "t_ctl.jsonl"
    sysf.write_text(sys_text)
    ctlf.write_text("y")
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    tr = tmp_path / "terms.json"
    tr.write_text(
        json.dumps(
            {
                "doctrine": {"lower_bound_1s": 0.01, "n": 50, "improvement": True},
                "_meta": {
                    "subset": "full",
                    "n_items": 50,
                    "expected_classes": ["doctrine"],
                    "excluded_splits": ["test"],
                    "items_sha256": terms.items_sha256(terms.load_items(items, "full", ["test"])),
                    "system_sha256": sha(sysf),
                    "control_sha256": sha(ctlf),
                    "lemmatizer": "spacy:es_core_news_md",
                },
            }
        )
    )
    return [
        "--terms-report",
        str(tr),
        "--terms-items",
        str(items),
        "--terms-system",
        str(sysf),
        "--terms-control",
        str(ctlf),
    ]


def _term_gap_of(rep):
    return [m for m in rep["gate"]["missing_inputs"] if "term_suite" in m]


def test_regate_terms_report_bound_to_its_files_counts(tmp_path, monkeypatch):
    args = _bound_terms(tmp_path)
    rep, _ = _regate(
        tmp_path, monkeypatch, lambda root, resc: ["--scores-root", str(root), "--scores-root", str(resc), *args]
    )
    assert not _term_gap_of(rep)


def test_regate_terms_report_without_its_files_is_incomplete(tmp_path, monkeypatch):
    args = _bound_terms(tmp_path)[:2]  # only --terms-report
    rep, _ = _regate(
        tmp_path, monkeypatch, lambda root, resc: ["--scores-root", str(root), "--scores-root", str(resc), *args]
    )
    assert _term_gap_of(rep)


def test_regate_terms_report_of_another_system_is_incomplete(tmp_path, monkeypatch):
    args = _bound_terms(tmp_path)
    (tmp_path / "t_sys.jsonl").write_text("another system")
    rep, _ = _regate(
        tmp_path, monkeypatch, lambda root, resc: ["--scores-root", str(root), "--scores-root", str(resc), *args]
    )
    assert _term_gap_of(rep) and "system_sha256" in _term_gap_of(rep)[0]


def test_dev_file_env_picks_another_dev_file(tmp_path, monkeypatch):
    root, data = _setup(tmp_path, monkeypatch)
    d = data / "mt_sermon_en_es"
    (d / "dev_v2.jsonl").write_text("\n".join(json.dumps(s) for s in _segs(4)) + "\n")
    assert rebaseline.data_path("sermon_en_es", data) == d / "dev.jsonl"
    monkeypatch.setenv("STARK_MT_DEV_FILES", "sermon_en_es=dev_v2.jsonl,scripture=dev.jsonl")
    assert rebaseline.data_path("sermon_en_es", data) == d / "dev_v2.jsonl"
    assert rebaseline.data_path("scripture", data).name == "dev.jsonl"
    monkeypatch.setenv("STARK_MT_DEV_FILES", "bogus")
    with pytest.raises(ValueError):
        rebaseline.data_path("sermon_en_es", data)


def _judge_slot(ids, **kw):
    return {"verdict": "pass", "judges": ["hydrogen", "neon-high"], "mode": "pairwise", "ids": ids, "report": {}} | kw


def test_judge_verdict_unwraps_full_report_and_checks_ids(tmp_path):
    segs = [type("S", (), {"id": f"s{i}"}) for i in range(4)]
    slot = _judge_slot(["s0", "s2"])
    for name, payload in (("bare", slot), ("full", {"tier": "screen", "judge": slot})):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(payload))
        assert rebaseline.load_judge_verdict(p, segs) == slot
    for name, payload in (
        ("other", _judge_slot(["s0", "zz"])),
        ("noids", {k: v for k, v in slot.items() if k != "ids"}),
    ):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(payload))
        got = rebaseline.load_judge_verdict(p, segs)
        assert got["verdict"] == "incomplete" and got["report"]["reasons"]
    (tmp_path / "null.json").write_text(json.dumps({"judge": None}))
    assert rebaseline.load_judge_verdict(tmp_path / "null.json", segs)["verdict"] == "incomplete"


def test_regate_rejects_judge_from_another_set(tmp_path, monkeypatch):
    jv = tmp_path / "j.json"
    jv.write_text(json.dumps({"judge": _judge_slot(["old1", "old2"])}))
    rep, _ = _regate(tmp_path, monkeypatch, lambda root, resc: ["--scores-root", str(root), "--judge-verdict", str(jv)])
    assert rep["gate"]["verdict"] == "incomplete"
    assert any("judge" in m and "re-run the judge" in m for m in rep["gate"]["missing_inputs"])


def test_judge_command_takes_set_file(tmp_path, monkeypatch):
    from evals import run

    seen = {}

    def fake_judges(cfg, segs, ps, pc, *a, **k):
        seen["n"] = len(segs)
        return {"verdict": "pass", "judges": ["hydrogen"], "mode": "pairwise", "report": {}}

    monkeypatch.setattr(run, "run_judges", fake_judges)
    root, data = _setup(tmp_path, monkeypatch)
    for arm, base in (("ctl", 0.5), ("sys", 0.6)):
        _write_scores(root, arm, chrf=[base + i / 100 for i in range(8)])
    out = tmp_path / "j.json"
    argv = ["judge", "--root", str(root), "--control", "ctl", "--arm", "sys", "--out", str(out)]
    assert rebaseline.main([*argv, "--set-file", str(data / "mt_sermon_en_es" / "dev.jsonl")]) == 0
    assert seen["n"] == 8


def test_judge_verdict_is_bound_to_its_pair_and_set_file(tmp_path, monkeypatch):
    from evals import run

    ids = [f"s{i}" for i in range(8)]
    monkeypatch.setattr(run, "run_judges", lambda *a, **k: _judge_slot(ids))
    root, data = _setup(tmp_path, monkeypatch)
    full = data / "mt_sermon_en_es" / "dev.jsonl"
    sub = data / "mt_sermon_en_es" / "dev_sub.jsonl"  # a subset file: its ids are all inside the full set
    sub.write_text("".join(full.read_text().splitlines(keepends=True)[:4]))
    for arm, base in (("ctl", 0.5), ("sys", 0.6)):
        _write_scores(root, arm, chrf=[base + i / 100 for i in range(8)])
    jv = tmp_path / "j.json"
    argv = ["--root", str(root), "--control", "ctl", "--arm", "sys"]
    assert rebaseline.main(["judge", *argv, "--set-file", str(full), "--out", str(jv)]) == 0
    outs = rebaseline.output_hashes(root, ("sys", "ctl"), "sermon_en_es")
    bind = lambda arm, ctl, f: rebaseline.judge_binding(arm, ctl, "sermon_en_es", f) | {"outputs_sha256": outs}
    assert json.loads(jv.read_text())["judge_binding"] == bind("sys", "ctl", full)
    segs = [type("S", (), {"id": i}) for i in ids]
    good = bind("sys", "ctl", full)
    assert rebaseline.load_judge_verdict(jv, segs, good)["verdict"] == "pass"
    for other in (
        bind("ctl", "sys", full),  # swapped pair
        bind("sys", "ctl", sub),  # judged on the subset file
        good | {"outputs_sha256": {**outs, "sys": "0" * 64}},  # the arm's outputs were regenerated
    ):
        got = rebaseline.load_judge_verdict(jv, segs, other)
        assert got["verdict"] == "incomplete" and "re-run the judge" in got["report"]["reasons"][0]
    bare = tmp_path / "bare.json"  # no binding at all
    bare.write_text(json.dumps(_judge_slot(ids)))
    assert rebaseline.load_judge_verdict(bare, segs, good)["verdict"] == "incomplete"


def test_judge_sample_is_fixed_and_run_judges_records_ids(monkeypatch):
    from evals import judge_pairwise, run, schema

    segs = [schema.Segment(f"s{i}", "plain", "a", ("b",), "en-es", None, f"g{i}") for i in range(10)]
    ps = schema.Pairing(segs, [f"h{i}" for i in range(10)])
    pc = schema.Pairing(segs, [f"c{i}" for i in range(10)])
    pick = lambda: [r[0].id for r in run._judge_sample(segs, ps, pc, 4)]
    assert pick() == pick() and len(pick()) == 4
    monkeypatch.setattr(judge_pairwise, "run_pairwise", lambda items, judges, complete=None: {"verdict": "pass"})
    slot = run.run_judges({"judge_mode": "pairwise", "judge_n": 4}, segs, ps, pc)
    assert slot["ids"] == pick()


def test_screen_tier_requires_judge_for_mt_only():
    from evals import run, tiers

    cfg = tiers.TIERS["screen"] | {"require_term_suite": False}
    mt = run.gate_verdict({}, cfg, None, None, task="mt")
    assert "judge" in mt["missing_inputs"] and mt["verdict"] == "incomplete"
    assert "judge" not in run.gate_verdict({}, cfg, None, None, task="stt")["missing_inputs"]


def test_load_term_results_refuses_a_stemmer_report(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"gate": {"name": {"n": 3}}, "lemmatizer": "es_stem"}))
    with pytest.raises(SystemExit, match="spaCy"):
        rebaseline.load_term_results(p)
    p.write_text(json.dumps({"gate": {"name": {"n": 3}}, "lemmatizer": "spacy:es_core_news_md"}))
    assert rebaseline.load_term_results(p) == {"name": {"n": 3}}


def test_list_arms_skips_void_folders(tmp_path):
    for name in ("arm_a", "arm_b_gloss.void_prompt_echo"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "meta.json").write_text("{}")
    assert rebaseline.list_arms(tmp_path) == ["arm_a"]


def test_regate_records_hw_tier_and_reads_meta(tmp_path, monkeypatch):
    def extra(root, rescored):
        for arm, gb in (("ctl", 14.0), ("sys", 9.0)):
            (root / arm / "meta.json").write_text(json.dumps({"vram_peak_gb": gb}))
        return ["--hw-tier", "standard", "--scores-root", str(root), "--scores-root", str(rescored)]

    rep, _ = _regate(tmp_path, monkeypatch, extra)
    assert rep["hw_tier"] == "standard"
    assert any(r["name"] == "peak_mem_mb" and r["pass"] for r in rep["gate"]["guardrails"])  # 9 GB <= 12 GB


def test_judge_n_sets_the_run_not_the_gate_need(tmp_path, monkeypatch):
    from evals import run

    seen = {}
    orig = run.run_eval

    def fake_judges(cfg, segs, ps, pc, *a, **k):
        seen["run_n"] = cfg["judge_n"]
        return {"verdict": "pass", "judges": ["hydrogen"], "mode": "pairwise", "report": {}}

    def spy(*a, **k):
        seen["gate_cfg"] = k["tier_cfg"]
        return orig(*a, **k)

    monkeypatch.setattr(run, "run_judges", fake_judges)
    monkeypatch.setattr(run, "run_eval", spy)
    root, data = _setup(tmp_path, monkeypatch)
    for arm, base in (("ctl", 0.5), ("sys", 0.6)):
        _write_scores(root, arm, chrf=[base + i / 100 for i in range(8)])
    argv = ["judge", "--root", str(root), "--control", "ctl", "--arm", "sys", "--out", str(tmp_path / "j.json")]
    assert rebaseline.main([*argv, "--judge-n", "20", "--set-file", str(data / "mt_sermon_en_es" / "dev.jsonl")]) == 0
    assert seen["run_n"] == 20  # the run judges 20 segments
    assert seen["gate_cfg"]["judge_n"] == 200  # the gate still needs the screen tier's 200


# --- cached scores are bound to the hypotheses they were computed on ---


def _scored_root(tmp_path, monkeypatch):
    root, data = _setup(tmp_path, monkeypatch)
    rebaseline.score_arms(root, "ctl", build=lambda n, d: FakeScorer(), eval_root=data, metrics=["chrf"])
    return root, data


def _regate_root(root, data, tmp_path, name="gate.json", extra=()):
    out = tmp_path / name
    args = ["regate", "--root", str(root), "--control", "ctl", "--arm", "sys", "--out", str(out)]
    assert rebaseline.main([*args, "--set-file", str(data / "mt_sermon_en_es" / "dev.jsonl"), *extra]) == 0
    return json.loads(out.read_text()), out


def test_written_scores_carry_a_binding(tmp_path, monkeypatch):
    root, _ = _scored_root(tmp_path, monkeypatch)
    entry = json.loads((root / "scores" / "sys__sermon_en_es.json").read_text())["chrf"]
    assert {"hyps_sha256", "ids_sha256", "inputs_sha256"} <= set(entry["binding"])
    assert rebaseline.load_scores(root, "sys", "sermon_en_es")["chrf"][1] is True  # readers unchanged


def test_regate_uses_scores_that_match_the_outputs(tmp_path, monkeypatch):
    root, data = _scored_root(tmp_path, monkeypatch)
    rep, _ = _regate_root(root, data, tmp_path)
    assert "chrf" in rep["metrics"]
    assert rep["score_binding"]["sys"]["chrf"] == "bound"
    assert not any("do not match" in m for m in rep["gate"]["missing_inputs"])


def test_regenerated_outputs_do_not_inherit_stale_scores(tmp_path, monkeypatch):
    root, data = _scored_root(tmp_path, monkeypatch)
    f = root / "sys" / "sermon_en_es.jsonl"
    f.write_text("\n".join(json.dumps({"id": f"s{i}", "hyp": "y" * (i + 5)}) for i in range(8)) + "\n")
    rep, out = _regate_root(root, data, tmp_path)
    assert "chrf" not in rep["metrics"]
    assert rep["score_binding"]["sys"]["chrf"] == "mismatch"
    assert any(
        "metric chrf (cached scores do not match the current outputs)" in m for m in rep["gate"]["missing_inputs"]
    )
    assert rep["gate"]["verdict"] == "incomplete"
    assert "cached scores do not match" in out.with_suffix(".md").read_text()


def test_changed_references_do_not_match(tmp_path, monkeypatch):
    root, data = _scored_root(tmp_path, monkeypatch)
    dev = data / "mt_sermon_en_es" / "dev.jsonl"
    rows = [json.loads(x) for x in dev.read_text().splitlines()]
    rows[0]["refs"] = ["another reference"]
    dev.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rep, _ = _regate_root(root, data, tmp_path)
    assert rep["score_binding"]["sys"]["chrf"] == "mismatch" and "chrf" not in rep["metrics"]


def test_legacy_scores_are_dropped_and_listed_as_missing(tmp_path, monkeypatch):
    root, data = _scored_root(tmp_path, monkeypatch)
    for arm in ("ctl", "sys"):
        f = root / "scores" / f"{arm}__sermon_en_es.json"
        d = json.loads(f.read_text())
        d["chrf"].pop("binding")
        f.write_text(json.dumps(d))
    rep, out = _regate_root(root, data, tmp_path)
    assert "chrf" not in rep["metrics"]
    assert rep["score_binding"]["sys"]["chrf"] == "unbound"
    assert rep["gate"]["verdict"] == "incomplete"
    assert any(
        "metric chrf (cached scores carry no binding; re-score to bind them)" in m
        for m in rep["gate"]["missing_inputs"]
    )
    assert "Unbound cached scores" in out.with_suffix(".md").read_text()


def test_binding_is_checked_per_metric_root(tmp_path, monkeypatch):
    root, data = _scored_root(tmp_path, monkeypatch)
    resc = tmp_path / "rescored"
    rebaseline.score_arms(root, "ctl", build=lambda n, d: FakeScorer(), eval_root=data, metrics=["comet22"])
    (resc / "scores").mkdir(parents=True)
    for arm in ("ctl", "sys"):  # comet22 moves to the second root; chrf stays in the first
        f = root / "scores" / f"{arm}__sermon_en_es.json"
        d = json.loads(f.read_text())
        (resc / "scores" / f.name).write_text(json.dumps({"comet22": d.pop("comet22")}))
        f.write_text(json.dumps(d))
    g = resc / "scores" / "sys__sermon_en_es.json"
    d = json.loads(g.read_text())
    d["comet22"]["binding"]["hyps_sha256"] = "0" * 64  # only this metric's own root is stale
    g.write_text(json.dumps(d))
    rep, _ = _regate_root(root, data, tmp_path, extra=["--scores-root", str(root), "--scores-root", str(resc)])
    assert rep["score_binding"]["sys"] == {"chrf": "bound", "comet22": "mismatch"}
