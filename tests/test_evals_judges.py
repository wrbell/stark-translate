"""Tests for the eval v2 LLM judges. Every LLM call is a fake. No CLI, no model."""

import json

import pytest

from evals import judge_calibration as cal
from evals import judge_common as jc
from evals import judge_mqm as mqm
from evals import judge_pairwise as pw
from evals import llm, run, tiers


def rows_of(prompt):
    return [json.loads(x) for x in prompt.splitlines() if x.startswith("{") and '"id"' in x]


def err(sev, span="x"):
    return {"span": span, "category": "accuracy", "subcategory": "mistranslation", "severity": sev,
            "explanation": "e"}  # fmt: skip


# ---------------------------------------------------------------- call_batches
def test_missing_id_is_asked_again_without_cache():
    seen = []

    def complete(model, prompt, schema, cache=True):
        ids = [r["id"] for r in rows_of(prompt)]
        seen.append((ids, cache))
        if len(seen) == 1:  # first reply drops the last id and adds an unknown one
            return {"results": [{"id": i, "errors": []} for i in ids[:-1]] + [{"id": "zzz", "errors": []}]}
        return {"results": [{"id": i, "errors": []} for i in ids]}

    items = [{"id": f"s{i}", "src": "a", "hyp": "b"} for i in range(4)]
    got = jc.call_batches("hydrogen", items, mqm.build_prompt, mqm.SCHEMA, batch_size=10, complete=complete)
    assert set(got) == {"s0", "s1", "s2", "s3"}
    assert seen[1] == (["s3"], False)


def test_missing_id_after_retries_raises():
    def complete(model, prompt, schema, cache=True):
        return {"results": []}

    with pytest.raises(jc.MissingIdsError):
        jc.call_batches("neon", [{"id": "a", "src": "", "hyp": ""}], mqm.build_prompt, mqm.SCHEMA, complete=complete)


def test_judge_error_in_one_batch_is_retried():
    calls = []

    def complete(model, prompt, schema, cache=True):
        calls.append(1)
        if len(calls) == 1:
            raise llm.JudgeError("boom")
        return {"results": [{"id": r["id"], "errors": []} for r in rows_of(prompt)]}

    got = jc.call_batches("neon", [{"id": "a", "src": "", "hyp": ""}], mqm.build_prompt, mqm.SCHEMA, complete=complete)
    assert "a" in got and len(calls) == 2


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        jc.call_batches("neon", [{"id": "a"}, {"id": "a"}], mqm.build_prompt, mqm.SCHEMA, complete=lambda *a, **k: {})


# ---------------------------------------------------------------- MQM
def test_severity_scoring_per_100_words():
    r = mqm.MqmResult("a", [err("minor"), err("major"), err("critical")], words=50)
    assert r.penalty == 16 and r.score == pytest.approx(32.0) and r.has_major
    assert not mqm.MqmResult("b", [err("minor")], words=10).has_major
    rs = [r, mqm.MqmResult("c", [], words=50)]
    assert mqm.corpus_score(rs) == pytest.approx(16.0)
    assert mqm.critical_count(rs) == 1


def test_clean_errors_drops_unknown_severity_and_fixes_category():
    got = mqm._clean_errors({"errors": [{"severity": "bad"}, {"severity": "major", "category": "zzz", "span": "s"}]})
    assert len(got) == 1 and got[0]["category"] == "accuracy"


def fake_mqm(bad_ids, sev="major"):
    def complete(model, prompt, schema, cache=True):
        return {"results": [{"id": r["id"], "errors": [err(sev)] if r["id"] in bad_ids else []}
                            for r in rows_of(prompt)]}  # fmt: skip

    return complete


def test_agreement_stats():
    a = [mqm.MqmResult(str(i), [err("major")] * (i % 3), 10) for i in range(12)]
    ag = mqm.agreement(a, a)
    assert ag["kendall_tau_b"] == pytest.approx(1.0) and ag["spearman"] == pytest.approx(1.0)
    assert ag["kappa_major_critical"] == pytest.approx(1.0)
    flip = [mqm.MqmResult(str(i), [err("major")] * (2 - i % 3), 10) for i in range(12)]
    assert mqm.agreement(a, flip)["spearman"] < 0
    const = [mqm.MqmResult(str(i), [], 10) for i in range(5)]
    assert mqm.agreement(const, const)["spearman"] is None


def test_run_mqm_guardrail():
    items = [mqm.MqmItem(f"s{i}", "one two three four five", "h", group=f"g{i % 4}") for i in range(20)]
    ctl = [mqm.MqmItem(i.id, i.src, "c", group=i.group) for i in items]

    # judge sees "h" and "c" through ids only; make the system worse by id parity
    def complete(model, prompt, schema, cache=True):
        out = []
        for r in rows_of(prompt):
            bad = r["HYP (Spanish)"] == "h" and int(r["id"][1:]) % 2 == 0
            out.append({"id": r["id"], "errors": [err("major")] if bad else []})
        return {"results": out}

    rep = mqm.run_mqm(items, ctl, ("hydrogen", "neon"), complete=complete, resamples=200)
    assert rep["verdict"] == "fail" and rep["judges"]["hydrogen"]["delta"]["delta"] > 0.5
    same = mqm.run_mqm(ctl, ctl, ("hydrogen", "neon"), complete=complete, resamples=200)
    assert same["verdict"] == "pass" and same["judges"]["neon"]["delta"]["delta"] == 0


# ---------------------------------------------------------------- pairwise
def pw_items(n=20):
    return [pw.PairItem(f"s{i}", "src", f"sys{i}", f"ctl{i}", group=f"g{i % 5}") for i in range(n)]


def fake_pair(prefers, flip_all=False):
    """prefers: 'sys', 'ctl', 'tie' or 'first' (always A, pure position bias)."""

    def complete(model, prompt, schema, cache=True):
        out = []
        for r in rows_of(prompt):
            a = r["A (Spanish)"]
            v = {"sys": "A" if a.startswith("sys") else "B", "ctl": "A" if a.startswith("ctl") else "B",
                 "tie": "tie", "first": "A"}[prefers]  # fmt: skip
            out.append({"id": r["id"], "verdict": v})
        return {"results": out}

    return complete


def test_order_swap_rows_and_blinding():
    rows = pw.make_rows(pw_items(3))
    assert len(rows) == 6 and {r["id"] for r in rows} == {f"s{i}#{o}" for i in range(3) for o in (0, 1)}
    assert '"system"' not in pw.build_prompt(rows) and '"control"' not in pw.build_prompt(rows)
    r0 = next(r for r in rows if r["id"] == "s0#0")
    r1 = next(r for r in rows if r["id"] == "s0#1")
    assert (r0["a"], r0["b"]) == ("sys0", "ctl0") and (r1["a"], r1["b"]) == ("ctl0", "sys0")


def test_outcome_mapping():
    assert pw._outcome("A", 0) == 1 and pw._outcome("A", 1) == 0 and pw._outcome("tie", 0) == 0.5


def test_consistent_winner_and_position_bias_zero():
    items = pw_items()
    s = pw.summarize(items, pw.judge_items("hydrogen", items, complete=fake_pair("sys")), 300)
    assert s["win_rate"] == 1.0 and s["wins"] == 20 and s["position_bias"]["flip_rate"] == 0
    assert s["sign_test_p"] < 0.001 and pw.direction(s) == "better"


def test_pure_position_bias_gives_half_win_rate_and_full_flips():
    items = pw_items()
    s = pw.summarize(items, pw.judge_items("hydrogen", items, complete=fake_pair("first")), 300)
    assert s["win_rate"] == 0.5 and s["position_bias"]["flip_rate"] == 1.0
    assert s["position_bias"]["a_share"] == 1.0 and s["sign_test_p"] == 1.0 and pw.direction(s) == "none"


def test_guardrail_bound_is_one_sided_5_percent():
    # DESIGN: guardrails are one-sided at alpha 0.05, the 5th percentile; ci_low stays the two-sided 2.5th.
    items = pw_items()
    s = pw.summarize(items, pw.judge_items("hydrogen", items, complete=fake_pair("sys")), 300)
    assert s["lower_1s"] >= s["ci_low"]
    many = [pw.PairItem(f"m{i}", "src", f"sys{i}", f"ctl{i}") for i in range(60)]  # 60 groups: a fine grid
    mixed = {it.id: ((0, 0, ("B", "A")) if k % 3 == 0 else (1, 1, ("A", "B"))) for k, it in enumerate(many)}
    m = pw.summarize(many, mixed, 2000)
    assert m["ci_low"] < m["lower_1s"] < m["win_rate"]


def test_ties_split():
    items = pw_items()
    s = pw.summarize(items, pw.judge_items("neon", items, complete=fake_pair("tie")), 300)
    assert s["win_rate"] == 0.5 and s["position_bias"]["tie_share"] == 1.0 and s["tied_segments"] == 20


def test_bad_verdict_raises():
    def complete(model, prompt, schema, cache=True):
        return {"results": [{"id": r["id"], "verdict": "maybe"} for r in rows_of(prompt)]}

    with pytest.raises(jc.MissingIdsError):
        pw.judge_items("neon", pw_items(2), complete=complete)


def test_codex_reversal_and_sample():
    worse = {"ci_low": 0.1, "ci_high": 0.4}
    better = {"ci_low": 0.6, "ci_high": 0.9}
    wide = {"ci_low": 0.3, "ci_high": 0.7}
    assert pw.codex_reversal([better, better], worse)
    assert not pw.codex_reversal([better, wide], worse)
    assert not pw.codex_reversal([better, better], wide) and not pw.codex_reversal([better], None)
    items = pw_items(400)
    sample = pw.codex_sample(items, 0.2)
    assert 40 < len(sample) < 120 and sample == pw.codex_sample(items, 0.2)


def test_run_pairwise_gate_fields():
    rep = pw.run_pairwise(
        pw_items(), ("hydrogen", "neon"), codex_fraction=1.0, complete=fake_pair("sys"), resamples=200
    )
    assert rep["verdict"] == "pass" and rep["promotion"] and not rep["codex_reversal"]
    bad = pw.run_pairwise(pw_items(), ("hydrogen", "neon"), codex_fraction=0, complete=fake_pair("ctl"), resamples=200)
    assert bad["verdict"] == "fail" and not bad["promotion"]


def test_run_pairwise_guardrail_reads_the_one_sided_bound(monkeypatch):
    # 2.5th percentile below the margin, 5th percentile above it: DESIGN's one-sided alpha 0.05 passes.
    edge = {"win_rate": 0.5, "ci_low": 0.44, "ci_high": 0.56, "lower_1s": 0.46, "wins": 1, "losses": 1}
    monkeypatch.setattr(pw, "summarize", lambda *a, **k: dict(edge))
    rep = pw.run_pairwise(pw_items(), ("hydrogen", "neon"), codex_fraction=0, complete=fake_pair("tie"))
    assert rep["verdict"] == "pass"
    monkeypatch.setattr(pw, "summarize", lambda *a, **k: dict(edge, lower_1s=0.449))
    rep = pw.run_pairwise(pw_items(), ("hydrogen", "neon"), codex_fraction=0, complete=fake_pair("tie"))
    assert rep["verdict"] == "fail"


# ---------------------------------------------------------------- calibration
def P(i, src, tgt):
    return cal.Pair(i, src, tgt)


def test_perturbation_rules():
    p = P("a", "Jesus called James and his brother, and they left everything to follow him now.",
          "Jesús llamó a Jacobo y a su hermano, y ellos dejaron todo para seguirlo ahora.")  # fmt: skip
    assert "Santiago" in cal.p_term_swap(p) and "Jacobo" not in cal.p_term_swap(p)
    assert cal.p_wrong_name(P("b", "", "Pablo escribió una carta.")) == "Pedro escribió una carta."
    assert cal.p_wrong_name(p) is None
    assert cal.p_number_change(P("c", "", "Fueron 40 años.")) == "Fueron 43 años."
    assert cal.p_number_change(P("c", "", "Eran tres hombres.")) == "Eran siete hombres."
    assert cal.p_negation(P("d", "", "Dios no abandona a su pueblo.")) == "Dios abandona a su pueblo."
    assert cal.p_negation(P("d", "", "Dios es fiel.")) == "Dios no es fiel."
    assert cal.p_omission(P("e", "", "Dios nos amó, y envió a su Hijo por nosotros.")) == "Dios nos amó."
    assert cal.p_omission(P("e", "", "Dios es fiel.")) is None
    assert cal.p_register(
        P("f", "", "Tú eres hijo de Dios.")
    ) == "usted es hijo de Dios." or "es hijo" in cal.p_register(P("f", "", "Tú eres hijo"))
    out = cal.p_untranslated(P("g", "He is faithful to the end of time", "Él es fiel hasta el fin de los tiempos."))
    assert out.endswith("end of time.") and out.startswith("Él es fiel hasta")
    assert cal.p_term_swap(P("h", "", "Dios es fiel.")) is None


def test_perturb_caps_and_changes_text():
    pairs = [
        P(f"p{i}", "God loves us all very much today", "Dios nos ama, y Pablo lo sabe muy bien hoy.") for i in range(30)
    ]
    out = cal.perturb(pairs, per_type=5)
    assert len(out["wrong_name"]) == 5 and all(new != p.tgt for lst in out.values() for p, new in lst)


def fake_judge(sens, fa_ids=(), blind_types=()):
    """Flag every perturbed item at severity `sens` except blind types; flag controls in fa_ids."""

    def complete(model, prompt, schema, cache=True):
        out = []
        for r in rows_of(prompt):
            _, _, kind = r["id"].rpartition(":")
            if kind == "ctl":
                errs = [err("major")] if r["id"] in fa_ids else []
            else:
                errs = [] if kind in blind_types else [err(sens)]
            out.append({"id": r["id"], "errors": errs})
        return {"results": out}

    return complete


def cal_pairs(n=30):
    return [
        P(f"p{i:02d}", "God loves us all very much today", "Dios no nos ama, y Pablo lo sabe con Jacobo 3 veces hoy.")
        for i in range(n)
    ]


def test_calibration_pass_and_math():
    res = cal.calibrate(cal_pairs(), ["hydrogen"], per_type=10, complete=fake_judge("critical"))
    e = res["judges"]["hydrogen"]
    assert e["pass"] and e["failures"] == []
    assert e["types"]["negation"]["sensitivity"] == 1.0 and e["types"]["negation"]["n"] == 10
    assert e["types"]["negation"]["ci"][0] > 0.6 and e["controls"]["false_alarm"] == 0


def test_calibration_fails_on_blind_type_false_alarms_and_low_severity():
    r = cal.calibrate(cal_pairs(), ["hydrogen"], 10, complete=fake_judge("critical", blind_types=("omission",)))
    assert not r["judges"]["hydrogen"]["pass"] and any("omission" in f for f in r["judges"]["hydrogen"]["failures"])
    r = cal.calibrate(cal_pairs(), ["neon"], 10, complete=fake_judge("minor"))  # minor on critical types
    assert any("severity" in f for f in r["judges"]["neon"]["failures"])
    fa = {f"p{i:02d}:ctl" for i in range(6)}  # 6 of 30 = 20 % false alarms
    r = cal.calibrate(cal_pairs(), ["neon"], 10, complete=fake_judge("major", fa_ids=fa))
    assert any("false alarm" in f for f in r["judges"]["neon"]["failures"])


def test_check_judges_and_gate_refusal(tmp_path):
    path = tmp_path / "cal.json"
    good = cal.calibrate(cal_pairs(), ["hydrogen"], 10, complete=fake_judge("major"))
    bad = cal.calibrate(cal_pairs(), ["neon"], 10, complete=fake_judge("minor"))
    assert cal.check_judges(["hydrogen"], path)  # no file yet
    cal.write_calibration(good, path)
    cal.write_calibration(bad, path)
    assert cal.check_judges(["hydrogen"], path) == []
    assert cal.check_judges(["codex"], path) == []  # cross-check only
    probs = cal.check_judges(["hydrogen", "neon"], path)
    assert len(probs) == 1 and "neon" in probs[0]
    assert cal.check_judges(["gamma"], path) == ["judge 'gamma' has no calibration"]
    # the latest calibration wins
    cal.write_calibration(cal.calibrate(cal_pairs(), ["neon"], 10, complete=fake_judge("major")), path)
    assert cal.check_judges(["hydrogen", "neon"], path) == []
    cal.write_calibration(bad, path)

    cfg = tiers.TIERS["release"]
    h = {"candidate_sha256": "a" * 64, "control_sha256": "b" * 64, "set_sha256": "c" * 64}  # release needs hashes
    one = {"verdict": "pass", "judges": ["hydrogen", "neon"], "inputs": h}
    pw_s = {"win_rate": 0.5, "ci_low": 0.47, "lower_1s": 0.47}  # holds the guardrail, no claim
    mqm_s = {"delta": {"delta": 0.0, "upper": 0.0}}
    ok = [  # release needs both modes; each report holds both judges' results
        one
        | {
            "mode": "pairwise",
            "n_segments": 200,
            "n_by_judge": {"hydrogen": 200, "neon": 200},
            "report": {"n": 200, "judges": {"hydrogen": pw_s, "neon": pw_s}},
        },
        one
        | {
            "mode": "mqm",
            "n_segments": 300,
            "n_by_judge": {"hydrogen": 300, "neon": 300},
            "report": {"n": 300, "judges": {"hydrogen": mqm_s, "neon": mqm_s}},
        },
    ]
    terms_ok = {
        "doctrine": {"lower_bound_1s": 0.0, "n": 30},
        "_meta": {
            "subset": "full",
            "n_items": 30,
            "expected_classes": ["doctrine"],
            "excluded_splits": [],
            "items_sha256": "a" * 64,
            "system_sha256": "s" * 64,
            "control_sha256": "c" * 64,
            "lemmatizer": "spacy:es_core_news_md",
        },
    }  # release needs a full report
    known = {
        "term_items_sha": "a" * 64,
        "term_hyp_sha": {"system_sha256": "s" * 64, "control_sha256": "c" * 64, "lemmatizer": "spacy:es_core_news_md"},
    }
    g = run.gate_verdict({}, cfg, terms_ok, ok, calibration_path=path, **known)
    assert g["verdict"] == "incomplete" and "not calibrated" in g["missing_inputs"][0]
    cal.write_calibration(good, path)
    cal.write_calibration(cal.calibrate(cal_pairs(), ["neon"], 10, complete=fake_judge("major")), path)
    assert (
        run.gate_verdict({}, cfg, terms_ok, ok, calibration_path=path, **known)["verdict"] == "no-promotion"
    )  # guardrails hold, no claim
    failed = {"verdict": "fail", "judges": ["hydrogen"]}
    assert run.gate_verdict({}, cfg, {}, failed, calibration_path=path)["verdict"] == "fail"
    # a verdict that names no judge pair cannot fill the slot: no hand-written "pass"
    anon = run.gate_verdict({}, cfg, {}, {"verdict": "pass"}, calibration_path=path)
    assert anon["verdict"] == "incomplete" and any("required judge pair" in m for m in anon["missing_inputs"])
    # a fail verdict still fails, named or not
    assert run.gate_verdict({}, cfg, {}, {"verdict": "fail"}, calibration_path=path)["verdict"] == "fail"


def test_shipped_fixture_supports_every_error_type():
    pairs = cal.load_pairs()
    assert len(pairs) >= 60 and len({p.id for p in pairs}) == len(pairs)
    counts = {t: len(v) for t, v in cal.perturb(pairs, 15).items()}
    assert all(n >= 10 for n in counts.values()), counts


def test_pairs_from_segments():
    from evals.schema import Segment

    segs = [Segment("a", "s", "src", ("ref",), "en-es"), Segment("b", "s", "src", ("ref",), "es-en")]
    assert cal.pairs_from_segments(segs) == [cal.Pair("a", "src", "ref")]


# ---------------------------------------------------------------- run.py wiring
def make_segs(n=12):
    from evals.schema import Segment

    return [
        Segment(f"s{i}", "plain", f"src {i} one two three", (f"ref {i}",), "en-es", group=f"g{i % 3}") for i in range(n)
    ]


def test_run_judges_modes(monkeypatch):
    from evals import schema

    segs = make_segs()
    ps = schema.Pairing(segs, [f"sys{i}" for i in range(12)])
    pc = schema.Pairing(segs, [f"ctl{i}" for i in range(12)])
    assert run.run_judges(tiers.TIERS["smoke"], segs, ps, pc) is None
    rep = run.run_judges({"judge_mode": "pairwise", "judge_n": 8}, segs, ps, pc, complete=fake_pair("tie"))
    assert rep["mode"] == "pairwise" and rep["report"]["n"] == 8 and rep["judges"] == ["hydrogen", "neon-high"]
    rep = run.run_judges({"judge_mode": "mqm", "judge_n": 0}, segs, ps, pc, complete=fake_mqm(set()))
    assert rep["mode"] == "mqm" and rep["verdict"] == "pass" and rep["report"]["n"] == 12
    json.dumps(rep)  # report is serializable


def test_judge_sample_context_stays_in_group():
    from evals import schema

    segs = make_segs(6)
    ps = pc = schema.Pairing(segs, ["h"] * 6)
    rows = run._judge_sample(segs, ps, pc, 0)
    assert rows[0][1] == "" and rows[1][1] == ""  # g0 -> g1: different group, no context


# ---------------------------------------------------------------- judge-family split
def test_hash_split_is_stable_and_has_the_right_shares():
    ids = [f"seg{i}" for i in range(2000)]
    p1, o1 = jc.assign_families(ids, ["gemini", "terra"], 0.2)
    p2, o2 = jc.assign_families(list(reversed(ids)), ["gemini", "terra"], 0.2)
    assert p1 == p2 and o1 == o2  # stable, independent of order
    share = sum(f == "gemini" for f in p1.values()) / len(ids)
    assert 0.46 < share < 0.54 and 0.17 < len(o1) / len(ids) < 0.23
    # the overlap draw is independent of the family draw
    ov_gemini = sum(p1[i] == "gemini" for i in o1) / len(o1)
    assert 0.42 < ov_gemini < 0.58
    p3, _ = jc.assign_families(ids, ["gemini", "terra"], 0.2, shares=[0.8, 0.2])
    assert 0.76 < sum(f == "gemini" for f in p3.values()) / len(ids) < 0.84
    assert jc.assign_families(ids, ["a", "b"], 0)[1] == set()
    assert jc.assign_families(ids, ["a", "b"], 1)[1] == set(ids)
    with pytest.raises(ValueError):
        jc.assign_families(ids, ["a", "b"], 0.2, shares=[0.5, 0.2])


def test_kappa_labels_and_agreement():
    assert jc.cohen_kappa_labels(list("aabb"), list("aabb")) == 1.0
    k = jc.cohen_kappa_labels(list("aabb"), list("abab"))
    assert k == pytest.approx(0.0)
    r = jc.label_agreement(["win", "win", "tie", "loss"], ["win", "tie", "tie", "loss"])
    assert r["agreement"] == 0.75 and r["kappa"] == pytest.approx(0.6364, abs=1e-3)
    assert jc.cohen_kappa_labels(["a", "a"], ["a", "a"]) is None
    assert jc.cis_disjoint({"ci_low": 0.6, "ci_high": 0.8}, {"ci_low": 0.2, "ci_high": 0.5})
    assert not jc.cis_disjoint({"ci_low": 0.4, "ci_high": 0.8}, {"ci_low": 0.2, "ci_high": 0.5})


def fake_by_model(table):
    """Route a fake judge by model alias: table maps alias -> the fake used for it."""

    def complete(model, prompt, schema, cache=True):
        return table[model](model, prompt, schema, cache)

    return complete


FAMS = {"gemini": ("hydrogen", "neon-high"), "terra": ("terra",)}
GOOD = dict.fromkeys(["hydrogen", "neon-high", "terra"], True)


def test_pairwise_split_counts_overlap_in_both_families():
    items = pw_items(200)
    seen: dict[str, set] = {"hydrogen": set(), "neon-high": set(), "terra": set()}
    base = fake_pair("sys")

    def complete(model, prompt, schema, cache=True):
        seen[model] |= {r["id"].split("#")[0] for r in rows_of(prompt)}
        return base(model, prompt, schema, cache)

    rep = pw.run_pairwise_split(items, FAMS, overlap=0.2, calibrated=GOOD, complete=complete, resamples=200)
    primary, shared = jc.assign_families([i.id for i in items], ["gemini", "terra"], 0.2)
    assert seen["hydrogen"] == seen["neon-high"] == jc.family_ids(primary, shared, "gemini")
    assert seen["terra"] == jc.family_ids(primary, shared, "terra")
    assert shared <= seen["terra"] and shared <= seen["hydrogen"]
    assert len(seen["terra"]) + len(seen["hydrogen"]) == 200 + len(shared)
    assert rep["verdict"] == "pass" and rep["combined"]["n"] == 200 and rep["combined"]["win_rate"] == 1.0
    assert rep["cross_family"]["n_overlap"] == len(shared) and rep["cross_family"]["agreement"] == 1.0
    assert rep["family"]["terra"]["n"] == len(seen["terra"])
    json.dumps(rep)


def test_pairwise_cross_family_stats():
    items = pw_items(200)
    _, shared = jc.assign_families([i.id for i in items], ["gemini", "terra"], 0.5)
    # terra prefers the system on even segments and ties on odd ones; gemini always prefers the system
    sysfake, tie = fake_pair("sys"), fake_pair("tie")

    def terra(model, prompt, schema, cache=True):
        rows = rows_of(prompt)
        out = sysfake(model, prompt, schema)["results"]
        for r, o in zip(rows, out, strict=True):
            if int(r["id"].split("#")[0][1:]) % 2:
                o["verdict"] = "tie"
        return {"results": out}

    comp = fake_by_model({"hydrogen": sysfake, "neon-high": sysfake, "terra": terra})
    rep = pw.run_pairwise_split(items, FAMS, overlap=0.5, calibrated=GOOD, complete=comp, resamples=300)
    cf = rep["cross_family"]
    ov = [i for i in items if i.id in shared]
    odd = sum(int(i.id[1:]) % 2 for i in ov)
    assert cf["n_overlap"] == len(ov)
    assert cf["agreement"] == pytest.approx((len(ov) - odd) / len(ov))  # odd segments: win vs tie
    assert cf["win_rate_delta"]["delta"] == pytest.approx(odd / len(ov) * 0.5)
    assert set(cf["judge_pairs"]) == {"hydrogen|neon-high", "hydrogen|terra", "neon-high|terra"}
    assert cf["judge_pairs"]["hydrogen|neon-high"]["agreement"] == 1.0
    assert cf["position_bias"]["gemini"]["flip_rate"] == 0 and "terra" in cf["position_bias"]
    assert tie  # keep the helper referenced


def test_split_gate_refuses_uncalibrated_family():
    items = pw_items(100)
    rep = pw.run_pairwise_split(
        items, FAMS, calibrated={"hydrogen": True, "neon-high": True, "terra": False},
        complete=fake_pair("sys"), resamples=200,
    )  # fmt: skip
    assert rep["verdict"] == "incomplete" and any("terra" in r for r in rep["reasons"])
    judge = {"verdict": rep["verdict"], "judges": ["hydrogen", "neon-high", "terra"], "report": rep}
    g = run.gate_verdict({}, tiers.TIERS["screen"] | {"require_judge": True}, {}, judge)
    assert g["verdict"] == "incomplete" and any("incomplete" in m for m in g["missing_inputs"])


def test_split_gate_checks_calibration_file(tmp_path):
    from evals import schema

    path = tmp_path / "cal.json"
    for j in ("hydrogen", "neon-high"):
        cal.write_calibration(cal.calibrate(cal_pairs(), [j], 10, complete=fake_judge("major")), path)
    segs = make_segs(40)
    ps = schema.Pairing(segs, [f"sys{i}" for i in range(40)])
    pc = schema.Pairing(segs, [f"ctl{i}" for i in range(40)])
    cfg = {"judge_mode": "pairwise", "judge_n": 0}
    rep = run.run_judges(
        cfg, segs, ps, pc, complete=fake_pair("sys"), split=["gemini", "terra"], overlap=0.5, calibration_path=path
    )
    assert rep["verdict"] == "incomplete" and rep["judges"] == ["hydrogen", "neon-high", "terra"]
    cal.write_calibration(cal.calibrate(cal_pairs(), ["terra"], 10, complete=fake_judge("major")), path)
    rep = run.run_judges(
        cfg, segs, ps, pc, complete=fake_pair("sys"), split=["gemini", "terra"], overlap=0.5, calibration_path=path
    )
    assert rep["verdict"] == "pass" and rep["split"] == ["gemini", "terra"]
    with pytest.raises(ValueError):
        run.run_judges(cfg, segs, ps, pc, split=["gemini", "nope"], calibration_path=path)


def test_disagreement_makes_the_verdict_incomplete():
    items = pw_items(300)
    comp = fake_by_model({"hydrogen": fake_pair("sys"), "neon-high": fake_pair("sys"), "terra": fake_pair("ctl")})
    rep = pw.run_pairwise_split(items, FAMS, overlap=0.5, calibrated=GOOD, complete=comp, resamples=200)
    assert rep["cross_family"]["disagree"] is True and rep["verdict"] == "incomplete"
    assert any("disagree" in r for r in rep["reasons"])
    # no disagreement, a real fail: both families prefer the control
    comp = fake_by_model({"hydrogen": fake_pair("ctl"), "neon-high": fake_pair("ctl"), "terra": fake_pair("ctl")})
    rep = pw.run_pairwise_split(items, FAMS, overlap=0.5, calibrated=GOOD, complete=comp, resamples=200)
    assert rep["verdict"] == "fail" and not rep["reasons"]


def test_overlap_too_small_gives_incomplete():
    rep = pw.run_pairwise_split(
        pw_items(40), FAMS, overlap=0.0, calibrated=GOOD, complete=fake_pair("sys"), resamples=100
    )
    assert rep["verdict"] == "incomplete" and "fewer than" in rep["reasons"][0]


def test_mqm_split():
    n = 120
    sys_items = [mqm.MqmItem(f"s{i}", "src one two three", f"bad{i}", group=f"g{i % 4}") for i in range(n)]
    ctl_items = [mqm.MqmItem(f"s{i}", "src one two three", f"good{i}", group=f"g{i % 4}") for i in range(n)]

    def fake(bad_when):
        def complete(model, prompt, schema, cache=True):
            return {"results": [{"id": r["id"], "errors": [err("major")] if bad_when(model, r) else []}
                                for r in rows_of(prompt)]}  # fmt: skip

        return complete

    clean = fake(lambda m, r: False)
    rep = mqm.run_mqm_split(sys_items, ctl_items, FAMS, overlap=0.4, calibrated=GOOD, complete=clean, resamples=200)
    assert rep["verdict"] == "pass" and rep["combined"]["score"] == 0
    cf = rep["cross_family"]
    assert cf["n_overlap"] > 20 and cf["major_flag"]["agreement"] == 1.0
    assert cf["spearman"] is None  # constant scores
    # terra flags every system segment; gemini flags none -> deltas disagree
    comp = fake_by_model({
        "hydrogen": clean, "neon-high": clean,
        "terra": fake(lambda m, r: r["HYP (Spanish)"].startswith("bad")),
    })  # fmt: skip
    rep = mqm.run_mqm_split(sys_items, ctl_items, FAMS, overlap=0.4, calibrated=GOOD, complete=comp, resamples=200)
    assert rep["verdict"] in ("incomplete", "fail")
    # a family-level score is the mean of its judges
    one_bad = fake_by_model({"hydrogen": fake(lambda m, r: True), "neon-high": clean, "terra": clean})
    rep = mqm.run_mqm_split(sys_items, ctl_items, FAMS, overlap=0.4, calibrated=GOOD, complete=one_bad, resamples=200)
    assert rep["judges"]["gemini"]["hydrogen"]["score"] > 0 and rep["judges"]["gemini"]["neon-high"]["score"] == 0
    assert rep["family"]["gemini"]["score"] == pytest.approx(rep["judges"]["gemini"]["hydrogen"]["score"] / 2)
    bad = mqm.run_mqm_split(
        sys_items, ctl_items, FAMS, calibrated={**GOOD, "terra": False}, complete=clean, resamples=100
    )
    assert bad["verdict"] == "incomplete"


def test_shipped_calibration_covers_the_default_split():
    assert run.DEFAULT_SPLIT == ["gemini", "terra"]
    names = [j for f in run.DEFAULT_SPLIT for j in jc.FAMILIES[f]]
    # every judge of the default split has a calibration of the model id it runs as today. Whether it
    # passes is data, not code: the gate itself refuses an uncalibrated or failing judge ("incomplete").
    shipped = json.loads(cal.DEFAULT_PATH.read_text())["judges"]
    for n in names:
        if n in ("codex", "claude"):
            continue
        assert shipped[n]["model"] == llm.resolve_model(n)[1], n


def test_check_judges_refuses_a_calibration_of_another_model_id(tmp_path):
    """agy renamed its models on 2026-12-18; a calibration of the old id does not cover the new one."""
    import json

    path = tmp_path / "cal.json"
    entry = {"pass": True, "failures": [], "model": "Gemini 4 Hydrogen (Medium)"}
    path.write_text(json.dumps({"judges": {"hydrogen": entry, "codex": dict(entry, model="x")}}))
    probs = cal.check_judges(["hydrogen", "codex"], path)
    assert len(probs) == 1 and "Gemini 4 Hydrogen (Medium)" in probs[0] and "Gemini Hydrogen (Medium)" in probs[0]
    entry["model"] = "Gemini Hydrogen (Medium)"
    path.write_text(json.dumps({"judges": {"hydrogen": entry}}))
    assert cal.check_judges(["hydrogen"], path) == []
