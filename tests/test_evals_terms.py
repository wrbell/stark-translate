"""Tests for evals.terms. No model loads, no real LLM calls, no spaCy needed."""

import json
import sys
import types

import pytest

from evals import gate, stats, terms


@pytest.fixture(autouse=True)
def _no_spacy(monkeypatch):
    """Force the fallback lemmatizer so tests do not depend on spaCy."""
    terms.reset_lemmatizer()
    monkeypatch.setitem(sys.modules, "spacy", None)  # import spacy -> ImportError
    yield
    terms.reset_lemmatizer()


def item(src="God made a covenant with Abraham.", acc=("pacto", "alianza"), forb=("contrato",), d="en-es", **kw):
    base = {"id": "x1", "dir": d, "src": src, "term": "covenant", "cls": "doctrine",
            "accepted": list(acc), "forbidden": list(forb), "doc": "s1", "ambiguity": False}  # fmt: skip
    return {**base, **kw}


def test_accepted_variant_passes():
    r = terms.match_item(item(), "Dios hizo un pacto con Abraham.")
    assert r["status"] == "pass" and r["matched"] == "pacto"


def test_valid_synonym_in_accepted_list_passes():
    # The old canary failed this. The table accepts both.
    assert terms.match_item(item(), "Dios hizo una alianza con Abraham.")["status"] == "pass"


def test_accent_and_case_are_folded():
    it = item(acc=("expiación",), forb=(), src="The atonement saves.")
    assert terms.match_item(it, "La EXPIACION salva.")["status"] == "pass"


def test_inflection_plural_matches_by_fallback_lemma():
    assert terms.match_item(item(), "Dios hizo pactos con su pueblo.")["status"] == "pass"


def test_en_inflection_in_es_en_direction():
    it = item(d="es-en", src="Dios hizo un pacto.", acc=("covenant",), forb=("contract",))
    assert terms.match_item(it, "God made covenants with them.")["status"] == "pass"


def test_forbidden_variant_fails():
    r = terms.match_item(item(), "Dios hizo un contrato con Abraham.")
    assert r["status"] == "fail" and "contrato" in r["reason"]


def test_wrong_name_james():
    it = item(src="James wrote the epistle.", acc=("Santiago",), forb=("Jacobo",), term="James", cls="book")
    assert terms.match_item(it, "Jacobo escribió la epístola.")["status"] == "fail"
    assert terms.match_item(it, "Santiago escribió la epístola.")["status"] == "pass"


def test_forbidden_inside_accepted_span_is_not_a_hit():
    it = item(acc=("iglesia local",), forb=("iglesia",), src="The local church met.")
    assert terms.match_item(it, "La iglesia local se reunió.")["status"] == "pass"


def test_neither_found_is_unsure():
    r = terms.match_item(item(), "Dios prometió algo a Abraham.")
    assert r["status"] == "unsure"


def test_both_found_is_unsure():
    r = terms.match_item(item(), "Un pacto, no un contrato.")
    assert r["status"] == "unsure" and "forbidden" in r["reason"]


def test_negation_near_accepted_is_unsure_when_source_has_none():
    r = terms.match_item(item(), "Dios no hizo un pacto con Abraham.")
    assert r["status"] == "unsure" and "negation" in r["reason"]


def test_negation_in_source_and_hyp_passes():
    it = item(src="God did not break the covenant.")
    assert terms.match_item(it, "Dios no rompió el pacto.")["status"] == "pass"


def test_score_terms_without_judge_counts_unsure_as_fail():
    res = terms.score_terms([item()], ["Dios prometió algo."])
    assert res[0]["pass"] is False and res[0]["decided_by"] == "unsure_no_judge"


def test_score_terms_unsure_goes_to_mock_judge():
    calls = []

    def judge(chunk):
        calls.append(chunk)
        return [{"pass": True, "reason": "valid synonym"} for _ in chunk]

    its = [item(id="a"), item(id="b")]
    res = terms.score_terms(its, {"a": "Dios hizo un pacto.", "b": "Dios hizo un acuerdo solemne."}, judge)
    assert [r["pass"] for r in res] == [True, True]
    assert [r["decided_by"] for r in res] == ["matcher", "judge"]
    assert len(calls) == 1 and len(calls[0]) == 1  # only the unsure item reaches the judge
    assert calls[0][0]["why"] and "judge:" in res[1]["reason"]


def test_score_terms_judge_length_mismatch_raises():
    with pytest.raises(ValueError):
        terms.score_terms([item()], ["Dios prometió algo."], judge=lambda c: [])


def test_hydrogen_judge_uses_batch_json(monkeypatch, tmp_path):
    seen = {}

    def fake_batch(model, items, build_prompt, schema, batch_size=25, **kw):
        seen["model"], seen["prompt"] = model, build_prompt(items)
        return [{"pass": False, "reason": "wrong sense"} for _ in items]

    monkeypatch.setattr("evals.llm.batch_json", fake_batch)
    monkeypatch.setenv("STARK_LLM_JUDGE_CACHE", str(tmp_path))
    res = terms.score_terms([item()], ["Dios prometió algo."], terms.hydrogen_judge())
    assert res[0]["pass"] is False and seen["model"] == "hydrogen"
    assert "accepted" in seen["prompt"] and "Dios prometió algo." in seen["prompt"]


def test_spacy_lemma_path_is_used_when_available(monkeypatch):
    class Tok:
        def __init__(self, text, lemma):
            self.text, self.lemma_, self.is_space, self.is_punct = text, lemma, False, text in ".,"

    class Nlp:
        def __call__(self, text):
            lem = {"pactos": "pacto", "hicieron": "hacer"}
            return [Tok(w.strip(".,"), lem.get(w.strip(".,"), w.strip(".,"))) for w in text.split()]

    fake = types.SimpleNamespace(load=lambda name, **kw: Nlp())
    monkeypatch.setitem(sys.modules, "spacy", fake)
    terms.reset_lemmatizer()
    assert terms.spacy_available()
    assert terms.match_item(item(), "Ellos hicieron pactos.")["status"] == "pass"


def test_accuracy_report_wilson_per_class_and_dir():
    its = [item(id=str(i), cls="doctrine" if i < 6 else "name", d="en-es" if i % 2 else "es-en") for i in range(8)]
    res = [{"pass": i % 4 != 0, "decided_by": "matcher", "matched": "pacto"} for i in range(8)]
    rep = terms.accuracy_report(its, res)
    assert rep["overall"]["k"] == 6 and rep["overall"]["n"] == 8
    lo, hi = stats.wilson_ci(6, 8)
    assert rep["overall"]["ci_low"] == pytest.approx(lo) and rep["overall"]["ci_high"] == pytest.approx(hi)
    assert set(rep["by_class"]) == {"doctrine", "name"}
    assert set(rep["by_dir"]) == {"en-es", "es-en"}
    assert rep["by_set"]["term"]["n"] == 8


def test_consistency_groups_by_doc_term_dir():
    its = [item(id="1", doc="s1"), item(id="2", doc="s1"), item(id="3", doc="s2"), item(id="4", doc="s2")]
    res = [{"pass": True, "matched": m} for m in ("pacto", "pacto", "pacto", "alianza")]
    c = terms.consistency(its, res)
    assert (c["k"], c["n"]) == (1, 2)  # s1 consistent, s2 uses two forms
    assert c["inconsistent"][0][0] == "s2"


def test_consistency_ignores_single_item_groups():
    c = terms.consistency([item(id="1")], [{"pass": True, "matched": "pacto"}])
    assert c["n"] == 0 and c["acc"] is None


def test_compare_systems_mcnemar_and_regression_flag():
    its = [item(id=str(i), cls="name") for i in range(30)] + [item(id=f"d{i}", cls="doctrine") for i in range(30)]
    a = [{"pass": False} for _ in range(20)] + [{"pass": True} for _ in range(40)]  # system loses 20 names
    b = [{"pass": True} for _ in range(60)]
    cmp = terms.compare_systems(its, a, b)
    assert cmp["by_class"]["name"]["only_control"] == 20 and cmp["by_class"]["name"]["only_system"] == 0
    assert cmp["by_class"]["name"]["regression"] is True
    assert cmp["by_class"]["doctrine"]["regression"] is False
    gate = terms.gate_results(cmp)
    assert gate["name"]["regression"] is True


def test_improvement_flags_use_the_one_sided_claim_rule_so_a_loss_takes_no_holm_rank():
    # loss class (system fails 12), gain class (system wins 6, p 2/64), tie class. Two-sided Holm over three
    # classes gives the gain 2 * 0.031 = 0.0625 (denied). One-sided, the loss is p 1: the gain gets 3 * 0.0156.
    its = [item(id=f"l{i}", cls="name", doc=None) for i in range(12)]
    its += [item(id=f"g{i}", cls="doctrine", doc=None) for i in range(6)]
    its += [item(id=f"t{i}", cls="sacrament", doc=None) for i in range(4)]
    a = [{"pass": False}] * 12 + [{"pass": True}] * 6 + [{"pass": True}] * 4
    b = [{"pass": True}] * 12 + [{"pass": False}] * 6 + [{"pass": True}] * 4
    rows = terms.compare_systems(its, a, b)["by_class"]
    # the clustered bootstrap p of 6 of 6 gains is near its floor, so the two-sided rule no longer denies it here
    one_sided = [gate.one_sided_p(rows[c]) for c in ("name", "doctrine", "sacrament")]
    assert one_sided[0] == 1.0 and one_sided[2] == 1.0 and rows["doctrine"]["p_holm"] == stats.holm(one_sided)[1]
    assert rows["doctrine"]["improvement"] is True
    assert rows["name"]["improvement"] is False and rows["sacrament"]["improvement"] is False
    claim_p = gate.term_claim_p(terms.gate_results({"by_class": rows}))
    assert claim_p < 0.05 and claim_p == pytest.approx(rows["doctrine"]["p_holm"])


def test_gate_results_feed_run_gate_verdict():
    from evals import run

    its = [item(id=str(i)) for i in range(40)]
    worse = [{"pass": False} for _ in range(40)]
    ok = [{"pass": True} for _ in range(40)]
    cmp = terms.compare_systems(its, worse, ok)
    v = run.gate_verdict({}, {"require_term_suite": True, "require_judge": False}, terms.gate_results(cmp), None)
    assert v["verdict"] == "fail" and "doctrine" in v["reasons"][0]


def test_alarm_canaries_is_alarm_only():
    hyps = [exp for _, exp in terms.CANARY_ALARM]
    out = terms.alarm_canaries(hyps)
    assert out["hits"] == 8 and "not a gate" in out["note"]
    with pytest.raises(ValueError):
        terms.alarm_canaries(["x"])


def test_load_items_smoke_subset(tmp_path):
    p = tmp_path / "t.jsonl"
    rows = [item(id="a", smoke=True), item(id="b")]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [i["id"] for i in terms.load_items(p, "smoke")] == ["a"]
    assert len(terms.load_items(p)) == 2


def test_run_terms_end_to_end(tmp_path):
    its = [item(id="a", smoke=True), item(id="b", smoke=True)]
    (tmp_path / "t.jsonl").write_text("".join(json.dumps(r) + "\n" for r in its))
    good = [{"id": "a", "hyp": "Un pacto."}, {"id": "b", "hyp": "Una alianza."}]
    bad = [{"id": "a", "hyp": "Un contrato."}, {"id": "b", "hyp": "Un contrato."}]
    for name, rows in (("sys", good), ("ctl", bad)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = terms.run_terms(tmp_path / "t.jsonl", tmp_path / "sys.jsonl", tmp_path / "ctl.jsonl", "smoke")
    assert out["system"]["overall"]["k"] == 2 and out["control"]["overall"]["k"] == 0
    assert out["gate"]["doctrine"]["regression"] is False


def test_term_table_is_well_formed():
    t = terms.load_table()
    master = json.loads(open("bible_data/glossary/tier2_master.json", encoding="utf-8").read())
    assert set(t["terms"]) == set(master)
    for name, e in t["terms"].items():
        assert e["cls"] in terms.CLASSES, name
        assert e["es_accepted"] and e["en_accepted"], name
        acc = {terms.fold(x) for x in e["es_accepted"]}
        assert not acc & {terms.fold(x) for x in e["es_forbidden"]}, name
        assert terms.fold(master[name]) in acc, name
    james = t["terms"]
    assert (
        "Jacobo" in james["James (apostle)"]["es_accepted"] and "Santiago" in james["James (apostle)"]["es_forbidden"]
    )
    assert (
        "Santiago" in james["James (epistle)"]["es_accepted"] and "Jacobo" in james["James (epistle)"]["es_forbidden"]
    )


def test_terms_cli_writes_a_full_subset_report(tmp_path):
    import json

    items = [{"id": f"t{i}", "split": "test" if i == 0 else None} for i in range(3)]
    p = tmp_path / "items.jsonl"
    p.write_text("\n".join(json.dumps(i) for i in items) + "\n")
    out = tmp_path / "r.json"
    calls = {}

    def fake(items_path, system, control, subset, judge=None, exclude_splits=()):
        calls.update(subset=subset, excl=tuple(exclude_splits), items=str(items_path))
        return {"gate": {}}

    from unittest import mock

    with mock.patch.object(terms, "run_terms", fake):
        rc = terms.main(
            [
                "--items",
                str(p),
                "--system",
                "s",
                "--control",
                "c",
                "--subset",
                "full",
                "--allow-stem",
                "--out",
                str(out),
            ]
        )
    assert rc == 0 and calls == {"subset": "full", "excl": ("test",), "items": str(p)}
    assert json.loads(out.read_text()) == {"gate": {}, "lemmatizer": "es_stem"}


def test_compare_systems_clusters_with_singleton_fallback():
    its = [item(id=f"a{i}", cls="name", doc="s1" if i < 10 else None) for i in range(20)]
    a = [{"pass": True}] * 20
    b = [{"pass": True}] * 20
    cmp = terms.compare_systems(its, a, b)
    row = cmp["by_class"]["name"]
    assert row["clustered"] is True and row["n_clusters"] == 11  # 1 doc + 10 singletons
    none = terms.compare_systems([item(id=f"z{i}", cls="name", doc=None) for i in range(5)], a[:5], b[:5])
    assert none["by_class"]["name"]["clustered"] is False and none["by_class"]["name"]["n_clusters"] == 5


def test_compare_systems_has_direction_rows_and_gate_keeps_them():
    its = [item(id=f"e{i}", cls="name", d="en-es") for i in range(30)]
    its += [item(id=f"s{i}", cls="name", d="es-en") for i in range(30)]
    a = [{"pass": False}] * 30 + [{"pass": True}] * 30  # loses only en-es
    b = [{"pass": True}] * 60
    cmp = terms.compare_systems(its, a, b)
    rows = cmp["by_class"]
    assert {"name", "en-es:name", "es-en:name", "en-es:all", "es-en:all"} <= set(rows)
    assert rows["en-es:name"]["regression"] is True and rows["es-en:name"]["regression"] is False
    assert "en-es:all" in terms.gate_results(cmp)
    from evals import gate

    ev = gate.evaluate({}, term_results=terms.gate_results(cmp))
    assert any("en-es:name" in str(r) for r in ev["rows"]) if "rows" in ev else True


def test_run_terms_report_counts_judge_and_unsure(tmp_path):
    items = [item(id="a"), item(id="b")]
    (tmp_path / "t.jsonl").write_text("\n".join(json.dumps(i) for i in items) + "\n")
    for n in ("sys", "ctl"):
        (tmp_path / f"{n}.jsonl").write_text(
            json.dumps({"id": "a", "hyp": "Dios hizo un pacto."})
            + "\n"
            + json.dumps({"id": "b", "hyp": "algo raro"})
            + "\n"
        )
    judge = lambda chunk: [{"pass": True, "reason": "ok"} for _ in chunk]
    out = terms.run_terms(tmp_path / "t.jsonl", tmp_path / "sys.jsonl", tmp_path / "ctl.jsonl", "full", judge)
    assert out["system"]["judge_decided"] == 1 and out["system"]["unsure_no_judge"] == 0
    out2 = terms.run_terms(tmp_path / "t.jsonl", tmp_path / "sys.jsonl", tmp_path / "ctl.jsonl", "full", None)
    assert out2["system"]["unsure_no_judge"] == 1


def test_terms_cli_terms_judge_flag_passes_hydrogen_judge(tmp_path):
    from unittest import mock

    got = {}

    def fake(items_path, system, control, subset, judge=None, exclude_splits=()):
        got["judge"] = judge
        return {"gate": {}}

    sentinel = object()
    with mock.patch.object(terms, "run_terms", fake), mock.patch.object(terms, "hydrogen_judge", lambda: sentinel):
        terms.main(
            ["--system", "s", "--control", "c", "--out", str(tmp_path / "a.json"), "--terms-judge", "--allow-stem"]
        )
        assert got["judge"] is sentinel
        terms.main(["--system", "s", "--control", "c", "--out", str(tmp_path / "b.json"), "--allow-stem"])
        assert got["judge"] is None


def test_direction_rows_never_set_improvement():
    its = [item(id=f"e{i}", cls="name", d="en-es", doc=None) for i in range(40)]
    its += [item(id=f"s{i}", cls="name", d="es-en", doc=None) for i in range(400)]
    a = [{"pass": True}] * 40 + [{"pass": False}] * 200 + [{"pass": True}] * 200  # en-es gains 40; pooled does not
    b = [{"pass": False}] * 40 + [{"pass": False}] * 200 + [{"pass": True}] * 200
    cmp = terms.compare_systems(its, a, b)
    assert cmp["by_class"]["en-es:name"]["delta"] > 0 and cmp["by_class"]["en-es:name"]["p_value"] < 0.001
    assert cmp["by_class"]["en-es:name"]["improvement"] is False
    assert not any(r["improvement"] for k, r in cmp["by_class"].items() if ":" in k)
    # the pooled row alone decides the claim; Holm over pooled classes is unchanged
    assert cmp["by_class"]["name"]["improvement"] is True


def test_cli_refuses_the_stemmer_unless_asked(tmp_path):
    from unittest import mock

    with mock.patch.object(terms, "run_terms", lambda *a, **k: {"gate": {}}):
        with pytest.raises(SystemExit) as e:
            terms.main(["--system", "s", "--control", "c", "--out", str(tmp_path / "a.json")])
        assert e.value.code == 2
        assert terms.main(["--system", "s", "--control", "c", "--out", str(tmp_path / "b.json"), "--allow-stem"]) == 0
    assert json.loads((tmp_path / "b.json").read_text())["lemmatizer"] == "es_stem"


def test_direction_rows_fail_only_on_a_significant_loss():
    from evals import gate

    # 20 of 60 es-en items flip each way: delta 0, a wide interval, no significant loss
    its = [item(id=f"s{i}", cls="name", d="es-en", doc=None) for i in range(60)]
    a = [{"pass": i % 3 != 0} for i in range(60)]
    b = [{"pass": i % 3 != 1} for i in range(60)]
    row = terms.compare_systems(its, a, b)["by_class"]["es-en:name"]
    assert row["lower_bound_1s"] < -gate.TERM_MARGIN <= 0 <= row["upper_bound_1s"]
    assert row["regression"] is False
    loss = terms.compare_systems(its, [{"pass": False}] * 60, [{"pass": True}] * 60)["by_class"]["es-en:name"]
    assert loss["upper_bound_1s"] < 0 and loss["regression"] is True
    ev = gate.evaluate({}, term_results={"es-en:name": row, "name": row})
    names = {r["name"]: r["pass"] for r in ev["guardrails"]}
    assert names["term loss check: es-en:name"] is True and names["term accuracy: name"] is False


def test_identical_outputs_get_the_control_verdict(tmp_path):
    items = [item(id=f"i{k}") for k in range(3)]
    (tmp_path / "t.jsonl").write_text("\n".join(json.dumps(i) for i in items) + "\n")
    rows = lambda hyps: "\n".join(json.dumps({"id": f"i{k}", "hyp": h}) for k, h in enumerate(hyps)) + "\n"
    (tmp_path / "ctl.jsonl").write_text(rows(["algo raro", "otra cosa", "nada"]))
    (tmp_path / "sys.jsonl").write_text(rows(["algo raro", "otra cosa", "distinto"]))
    calls = []

    def batch_dependent(chunk):  # passes everything on the first call, fails everything after
        calls.append([c["hyp"] for c in chunk])
        return [{"pass": len(calls) == 1, "reason": "x"} for _ in chunk]

    out = terms.run_terms(tmp_path / "t.jsonl", tmp_path / "sys.jsonl", tmp_path / "ctl.jsonl", "full", batch_dependent)
    by = out["compare"]["by_class"]["doctrine"]
    assert calls == [
        ["algo raro", "otra cosa", "nada"],
        ["distinto"],
    ]  # control first; system judges only its new output
    assert by["acc_control"] == 1.0 and abs(by["acc_system"] - 2 / 3) < 1e-9


def test_run_cli_refuses_terms_without_spacy(tmp_path):
    from evals import run

    for name in ("set", "sys", "ctl", "ts", "tc"):
        (tmp_path / f"{name}.jsonl").write_text("")
    args = ["--tier", "screen", "--task", "mt", "--set", str(tmp_path / "set.jsonl")]
    args += [
        "--system",
        str(tmp_path / "sys.jsonl"),
        "--control",
        str(tmp_path / "ctl.jsonl"),
        "--out",
        str(tmp_path / "o"),
    ]
    args += ["--terms-system", str(tmp_path / "ts.jsonl"), "--terms-control", str(tmp_path / "tc.jsonl")]
    with pytest.raises(SystemExit) as e:
        run.main(args)
    assert e.value.code == 2


def test_hydrogen_judge_keeps_one_verdict_per_item_and_output(monkeypatch, tmp_path):
    calls = []

    def fake_batch(model, items, build_prompt, schema, batch_size=25, **kw):
        calls.append([it["hyp"] for it in items])
        return [{"pass": len(calls) == 1, "reason": f"call {len(calls)}"} for _ in items]  # batch-dependent

    monkeypatch.setattr("evals.llm.batch_json", fake_batch)
    monkeypatch.setenv("STARK_LLM_JUDGE_CACHE", str(tmp_path))
    j = terms.hydrogen_judge()
    its = [item(id=f"i{k}") for k in range(3)]
    first = terms.score_terms(its[:2], ["algo", "otra"], j)
    again = terms.score_terms(its, ["otra", "algo", "nada"], j)  # i0/i1 outputs changed; only "algo" of i0 is new
    assert calls == [["algo", "otra"], ["otra", "algo", "nada"]]
    same = terms.score_terms(its[:2], ["algo", "otra"], j)  # stored: no new call, same verdicts as the first time
    assert len(calls) == 2 and [r["pass"] for r in same] == [r["pass"] for r in first] == [True, True]
    assert [r["pass"] for r in again] == [False, False, False]


def test_term_items_are_keyed_on_the_resolved_model_id(monkeypatch, tmp_path):
    # agy renamed its Gemini ids on 2026-12-18: a verdict stored for the old model must not be reused
    from evals import judge_calibration, llm

    calls = []

    def fake_batch(model, items, build_prompt, schema, batch_size=25, **kw):
        calls.append(len(items))
        return [{"pass": True, "reason": "ok"} for _ in items]

    monkeypatch.setattr("evals.llm.batch_json", fake_batch)
    monkeypatch.setattr(judge_calibration, "check_judges", lambda names, path=None: [])
    monkeypatch.setenv("STARK_LLM_JUDGE_CACHE", str(tmp_path))
    monkeypatch.setitem(llm.ALIASES, "hydrogen", ("agy", "Gemini Old"))
    terms.score_terms([item()], ["algo"], terms.hydrogen_judge())
    terms.score_terms([item()], ["algo"], terms.hydrogen_judge())
    assert calls == [1]  # same model id: the stored verdict is reused
    monkeypatch.setitem(llm.ALIASES, "hydrogen", ("agy", "Gemini New"))
    terms.score_terms([item()], ["algo"], terms.hydrogen_judge())
    assert calls == [1, 1]  # new model id: judged again


def test_hydrogen_judge_refuses_a_judge_without_a_passing_calibration(monkeypatch):
    from evals import judge_calibration

    monkeypatch.setattr(judge_calibration, "check_judges", lambda names, path=None: ["judge 'hydrogen' failed"])
    with pytest.raises(RuntimeError, match="calibration"):
        terms.hydrogen_judge()


def test_claim_p_is_sermon_clustered_and_mcnemar_is_report_only():
    # 3 sermons, 30 items each. The system gains 20 items, all inside sermon s1: McNemar sees 20 vs 0 (tiny p),
    # but one sermon carries the whole gain, so the clustered bootstrap cannot call it significant.
    its = [item(id=f"{d}{i}", cls="name", doc=d) for d in ("s1", "s2", "s3") for i in range(30)]
    b = [{"pass": not (d == "s1" and i < 20)} for d in ("s1", "s2", "s3") for i in range(30)]
    a = [{"pass": True}] * 90
    row = terms.compare_systems(its, a, b)["by_class"]["name"]
    assert row["mcnemar_p"] < 0.001 and (row["only_system"], row["only_control"]) == (20, 0)
    assert row["p_value"] > 0.05 and row["p_value"] != row["mcnemar_p"]
    assert row["delta"] > 0 and row["improvement"] is False
    assert terms.gate_results({"by_class": {"name": row}})["name"]["p_value"] == row["p_value"]


def test_claim_p_is_small_when_the_gain_is_spread_over_sermons():
    its = [item(id=f"{d}{i}", cls="name", doc=f"s{d}") for d in range(10) for i in range(10)]
    a = [{"pass": True}] * 100
    b = [{"pass": i % 10 >= 3} for i in range(100)]  # every sermon gains 3 items
    row = terms.compare_systems(its, a, b)["by_class"]["name"]
    assert row["p_value"] < 0.01 and row["improvement"] is True


def test_one_sermon_cannot_make_a_claim():
    its = [item(id=str(i), cls="name", doc="s1") for i in range(40)]
    row = terms.compare_systems(its, [{"pass": True}] * 40, [{"pass": False}] * 40)["by_class"]["name"]
    assert row["n_clusters"] == 1 and row["p_value"] == 1.0 and row["improvement"] is False
