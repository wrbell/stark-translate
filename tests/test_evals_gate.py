"""Eval v2 automatic gate: DESIGN.md 'Automatic default gate' (guardrails, promotion claim)."""

import json

import pytest

from evals import gate, run, terms

CFG = {"require_term_suite": False, "require_judge": False}
HOLD = {"delta": 0.0, "lower_1s": 0.0, "p_value": 0.9}


def res(**metrics):
    """results dict; each kwarg is the `overall` dict (deltas are improvement-positive)."""
    return {k.replace("_", "-"): {"overall": {"delta": 0.0, "lower_1s": 0.0, "p_value": 0.9, "p_holm": 0.9} | v}
            for k, v in metrics.items()}  # fmt: skip


def verdict(results=None, terms_=None, judge=None, **kw):
    return run.gate_verdict(res() if results is None else results, CFG, terms_, judge, **kw)


def names(g, ok):
    return [r["name"] for r in g["guardrails"] if r["pass"] is ok]


# ---- guardrails at the margin edge
@pytest.mark.parametrize(("metric", "edge"), [("metricx_xl_ref", -0.3), ("xcomet_xl", -0.01)])
def test_mt_margin_edge(metric, edge):
    # metricx is lower-is-better: improvement-positive lower bound -0.3 means candidate-control upper bound +0.3
    assert verdict(res(**{metric: {"lower_1s": edge}}))["verdict"] != "fail"
    g = verdict(res(**{metric: {"lower_1s": edge - 1e-4}}))
    assert g["verdict"] == "fail" and metric.replace("_", "-") in g["reasons"][0]


def test_metricx_row_reports_upper_bound_in_design_terms():
    row = verdict(res(metricx_xl_ref={"lower_1s": -0.25}))["guardrails"][0]
    assert row["bound"] == pytest.approx(0.25) and row["margin"] == 0.3 and row["pass"] is True


@pytest.mark.parametrize("cls", ["doctrine", "ambiguity_set"])
def test_term_margin_edge(cls):
    assert verdict(terms_={cls: {"lower_bound_1s": -0.02, "n": 100}})["verdict"] != "fail"
    g = verdict(terms_={cls: {"lower_bound_1s": -0.0201, "n": 100}})
    assert g["verdict"] == "fail" and cls in g["reasons"][0]


def test_small_term_class_is_flagged_not_hidden():
    g = verdict(terms_={"name": {"lower_bound_1s": -0.15, "n": 12, "delta": -0.08}})
    row = next(r for r in g["guardrails"] if "name" in r["name"])
    assert row["pass"] is False and "n=12" in row["note"]


def pw(low):
    s = {"win_rate": 0.5, "ci_low": low, "ci_high": 0.7}
    return {"verdict": "pass", "judges": ["hydrogen", "neon-high"], "mode": "pairwise",
            "report": {"judges": {"hydrogen": s, "neon-high": s | {"ci_low": 0.6}}}}  # fmt: skip


def test_pairwise_edge_each_judge_separately(cal_ok):
    kw = {}
    assert verdict(judge=pw(0.45), **kw)["verdict"] != "fail"
    one_sided = pw(0.40)
    for s in one_sided["report"]["judges"].values():
        s["lower_1s"] = 0.46  # the guardrail reads the one-sided bound when the report has it
    assert verdict(judge=one_sided, **kw)["verdict"] != "fail"
    g = verdict(judge=pw(0.449), **kw)
    assert g["verdict"] == "fail" and "hydrogen" in g["reasons"][0]


@pytest.fixture
def cal_ok(monkeypatch):
    monkeypatch.setattr(run.judge_calibration, "check_judges", lambda *a, **k: [])


def mqm(upper):
    return {"verdict": "pass", "judges": ["hydrogen", "neon-high"], "mode": "mqm",
            "report": {"judges": {k: {"delta": {"delta": 0.1, "upper": upper}} for k in ("hydrogen", "neon-high")}}}  # fmt: skip


def test_mqm_edge_only_when_present(cal_ok):
    assert [r for r in verdict()["guardrails"] if "mqm" in r["name"]] == []
    g = run.gate_verdict(res(), CFG, None, mqm(0.51))
    assert any("mqm" in r["name"] and r["pass"] is False for r in g["guardrails"])


def test_monitor_edge():
    mon = lambda d: {"system": {"empty": 0.01 + d}, "control": {"empty": 0.01}}
    assert verdict(monitors=mon(0.005))["verdict"] != "fail"
    g = verdict(monitors=mon(0.0051))
    assert g["verdict"] == "fail" and "empty" in g["reasons"][0]


# ---- no Holm on guardrails; no margin means report only
def test_guardrail_ignores_holm():
    # p_holm is far from significant, yet the bound is outside the margin: the gate must still fail
    bad = res(xcomet_xl={"lower_1s": -0.05, "p_holm": 1.0, "p_value": 0.4})
    assert verdict(bad)["verdict"] == "fail"


def test_chrf_bleu_comet22_kiwi_are_report_only():
    awful = {"delta": -9.0, "lower_1s": -9.0, "p_value": 1e-9, "p_holm": 1e-9}
    r = res(chrf=awful, bleu=awful, comet22=awful, cometkiwi=awful)
    g = verdict(r)
    assert g["verdict"] != "fail" and g["reasons"] == []
    assert set(g["report_only"]) == {"chrf", "bleu", "comet22", "cometkiwi"}
    assert all(not any(m in x["name"] for m in g["report_only"]) for x in g["guardrails"])


# ---- promotion claim
def test_verdict_names():
    win = {"delta": 1.0, "lower_1s": 0.5, "p_value": 0.001}
    assert verdict(res(metricx_xl_ref=win, xcomet_xl=win))["verdict"] == "pass"
    assert verdict(res(metricx_xl_ref=win))["verdict"] == "no-promotion"  # one metric family alone never claims
    assert verdict(res(metricx_xl_ref={"delta": 0.0, "lower_1s": -0.1}))["verdict"] == "no-promotion"
    assert verdict(res(xcomet_xl={"lower_1s": -0.5}))["verdict"] == "fail"
    assert run.gate_verdict(res(), {"require_term_suite": True, "require_judge": False})["verdict"] == "incomplete"


def test_claim_holm_across_claimed_metrics_only():
    g = lambda *p: verdict(res(metricx_xl_ref={"delta": 1, "lower_1s": 0.1, "p_value": p[0]},
                               xcomet_xl={"delta": 0.1, "lower_1s": 0.0, "p_value": p[1]}))["verdict"]  # fmt: skip
    assert g(0.03, 0.04) == "no-promotion"  # Holm: 0.06, 0.06
    assert g(0.01, 0.04) == "pass"  # Holm: 0.02, 0.04


# ---- family-wise control (Holm across the claims that can promote alone)
TERM_WIN = {"improvement": True, "delta": 0.05, "p_value": 0.002}  # two-sided p; one-sided 0.001
WER_WIN = {"delta": 0.01, "lower_1s": 0.002}


def wer_p(two_sided):
    return res(wer=WER_WIN | {"p_value": two_sided})


def test_two_claims_at_one_sided_003_do_not_promote():
    # WER one-sided p 0.03 and term gain one-sided p 0.03: Holm over two claims gives 0.06 each
    t = {"all": TERM_WIN | {"p_value": 0.06}}
    assert verdict(wer_p(0.06), terms_=t)["verdict"] == "no-promotion"


def test_one_claim_at_001_promotes_with_another_at_003():
    t = {"all": TERM_WIN | {"p_value": 0.06}}
    assert verdict(wer_p(0.02), terms_=t)["verdict"] == "pass"  # Holm: 0.02 and 0.06 -> 0.02 < 0.05


def test_wer_alone_in_family_still_promotes_at_003():
    assert verdict(wer_p(0.06))["verdict"] == "pass"


def test_term_gain_on_one_of_eight_classes_at_004_does_not_promote():
    cls = ["all", "name", "book", "doctrine", "place", "title", "verse", "other"]
    t = {c: {"delta": 0.0, "p_value": 0.9, "n": 50} for c in cls}
    t["name"] = TERM_WIN | {"p_value": 0.08, "n": 50}  # one-sided 0.04, Holm over 8 classes: 0.32
    assert verdict(terms_=t)["verdict"] == "no-promotion"


def test_term_gain_flag_without_p_value_does_not_promote():
    assert verdict(terms_={"doctrine": {"improvement": True, "delta": 0.1, "n": 50}})["verdict"] == "no-promotion"


def test_wer_claim_needs_a_p_value():
    assert verdict(res(wer=WER_WIN | {"p_value": None}))["verdict"] == "no-promotion"


def test_pair_counts_once_with_the_larger_holm_p():
    win = {"delta": 1.0, "lower_1s": 0.5}
    pair = res(metricx_xl_ref=win | {"p_value": 0.001}, xcomet_xl=win | {"p_value": 0.03})
    assert verdict(pair)["verdict"] == "pass"  # pair p = max(0.002, 0.03) = 0.03 alone in family
    both = verdict(pair | wer_p(0.06), terms_={"all": TERM_WIN | {"p_value": 0.06}})
    assert both["verdict"] == "no-promotion"  # three claims near 0.03: Holm 0.09


def _term_claim(term_results):
    ev = gate_evaluate(term_results)
    return next(c for c in ev["claims"] if c["name"] == "gain on term accuracy")


def gate_evaluate(term_results):
    return gate.evaluate(res(), term_results)


def _compare_gain():
    items = [{"id": f"i{k}", "cls": "doctrine", "dir": "en-es", "doc": f"d{k % 5}"} for k in range(40)]
    a = [{"pass": True}] * 40
    b = [{"pass": k >= 20} for k in range(40)]  # control misses 20 items the system gets
    return terms.compare_systems(items, a, b)


def test_mt_term_gain_survives_gate_results_end_to_end():
    shaped = terms.gate_results(_compare_gain())
    assert shaped["doctrine"]["p_value"] < 0.001
    assert _term_claim(shaped)["holds"] is True


def test_direction_rows_alone_never_hold_the_term_claim():
    shaped = {c: r for c, r in terms.gate_results(_compare_gain()).items() if ":" in c}
    assert shaped and _term_claim(shaped)["holds"] is False


def test_latency_claim_is_outside_the_family():
    cfg = CFG | {"budgets": {"latency_p95_ms": 900, "peak_mem_mb": 9000}}
    lat = {
        "system": {"latency_p95_ms": 680, "peak_mem_mb": 8000},
        "control": {"latency_p95_ms": 800, "peak_mem_mb": 8000},
    }
    g = run.gate_verdict(wer_p(0.06) | {}, cfg, {"all": TERM_WIN | {"p_value": 0.06}}, None, latency=lat)
    assert g["verdict"] == "pass"  # the deterministic claim still promotes alone


def test_claim_from_terms_judge_and_latency(cal_ok):
    assert verdict(terms_={"doctrine": TERM_WIN | {"lower_bound_1s": 0.01, "n": 50}})["verdict"] == "pass"
    assert verdict(judge=pw(0.45) | {"report": {"judges": {k: {"win_rate": 0.7, "ci_low": 0.55} for k in ("hydrogen", "neon-high")}}})["verdict"] == "pass"  # fmt: skip
    cfg = CFG | {"budgets": {"latency_p95_ms": 900, "peak_mem_mb": 9000}}
    lat = lambda s: {"system": s, "control": {"latency_p95_ms": 800, "peak_mem_mb": 8000}}
    ok = run.gate_verdict(res(), cfg, None, None, latency=lat({"latency_p95_ms": 680, "peak_mem_mb": 8000}))
    assert ok["verdict"] == "pass"  # 15 % lower p95
    small = run.gate_verdict(res(), cfg, None, None, latency=lat({"latency_p95_ms": 700, "peak_mem_mb": 8000}))
    assert small["verdict"] == "no-promotion"
    over = run.gate_verdict(res(), cfg, None, None, latency=lat({"latency_p95_ms": 950, "peak_mem_mb": 8000}))
    assert over["verdict"] == "fail"
    assert "latency" in run.gate_verdict(res(), cfg, None, None)["missing_inputs"][0]


# ---- inputs of the gate
def test_compare_gives_one_sided_lower_bound():
    from evals import stats

    segs = [type("S", (), {"group": f"g{i % 5}", "stratum": "a"})() for i in range(40)]
    a = [0.1 * (i % 7) for i in range(40)]
    b = [0.1 * (i % 5) for i in range(40)]
    out = run.compare("mt", ["xcomet-xl"], segs, {"xcomet-xl": (a, True)}, {"xcomet-xl": (b, True)}, 300)
    want = stats.paired_bootstrap(a, b, 300, 0, groups=[s.group for s in segs], alpha=0.10).ci_low
    assert out["xcomet-xl"]["overall"]["lower_1s"] == pytest.approx(want)


def test_compare_systems_term_margin_rule():
    its = lambda n, c: [{"id": f"{c}{i}", "cls": c, "doc": f"d{i % 5}", "ambiguity": c == "amb"} for i in range(n)]
    items = its(100, "big") + its(10, "small") + its(30, "amb")
    ok = [{"pass": True}] * 140
    sys_ = [{"pass": i != 0} for i in range(100)] + [{"pass": i != 0} for i in range(10)] + [{"pass": True}] * 30
    cmp = terms.compare_systems(items, sys_, ok)
    big, small = cmp["by_class"]["big"], cmp["by_class"]["small"]
    assert big["n"] == 100 and small["n"] == 10
    assert small["lower_bound_1s"] < -0.02 and small["regression"] is True  # one loss in ten
    assert cmp["by_class"]["amb"]["regression"] is False
    assert cmp["by_class"]["ambiguity_set"]["n"] == 30
    assert terms.gate_results(cmp)["small"]["lower_bound_1s"] == small["lower_bound_1s"]


def test_failure_flags():
    f = gate.failure_flags
    assert f("Hello there my friend", "  ", "en-es")["empty"]
    assert f("a long source sentence about the covenant of grace in Christ", "Dios", "en-es")["truncated"]
    assert f("x y", "uno dos tres uno dos tres uno dos tres uno dos tres", "en-es")["repeated"]
    assert f("The word is near you.", "The word is near you and in the heart.", "en-es")["wrong_language"]
    assert not any(f("The word is near you.", "La palabra está cerca de ti.", "en-es").values())
    echo = "Cuando un término a continuación tiene su sentido eclesiástico, use esta traducción:\n- psalm = salmo\n\nSalmo 106."
    assert f("Psalm 106.", echo, "en-es")["overlong"]
    assert not f("Psalm 106.", "Salmo ciento seis, versículo uno.", "en-es")["overlong"]
    r = gate.failure_rates(["a b", "c d"], ["", "x y"], ["z", "x y"], ["en-es"] * 2)
    assert r["system"]["empty"] == 0.5 and r["control"]["empty"] == 0.0 and r["n"] == 2


# ---- STT WER guardrail and claim; a missing guardrail metric is a missing input
def test_wer_margin_edge_and_raw_wer_report_only():
    # WER is lower-is-better; deltas are improvement-positive, so lower_1s -0.005 = candidate-control upper +0.5 pp
    assert verdict(res(wer={"lower_1s": -0.005}))["verdict"] != "fail"
    g = verdict(res(wer={"lower_1s": -0.0051}))
    assert g["verdict"] == "fail" and "wer" in g["reasons"][0]
    awful = {"delta": -0.5, "lower_1s": -0.5, "p_value": 1e-9}
    g = verdict(res(wer={"lower_1s": 0.0}, raw_wer=awful))
    assert g["verdict"] != "fail" and "raw-wer" in g["report_only"]


def test_wer_claim_is_one_sided_significant_reduction():
    assert verdict(res(wer={"delta": 0.01, "lower_1s": 0.002, "p_value": 0.02}))["verdict"] == "pass"
    assert verdict(res(wer={"delta": 0.01, "lower_1s": -0.001}))["verdict"] == "no-promotion"


@pytest.mark.parametrize(
    ("task", "tier", "have", "missing"),
    [
        ("mt", "screen", ["metricx-xl-ref"], "xcomet-xl"),
        ("mt", "screen", ["xcomet-xl"], "metricx-xl-ref"),
        ("mt", "smoke", ["chrf"], "metricx-large-ref"),
        ("stt", "smoke", ["raw_wer"], "wer"),
    ],
)
def test_missing_guardrail_metric_is_incomplete(task, tier, have, missing):
    from evals.tiers import TIERS

    cfg = TIERS[tier] | {"require_term_suite": False}
    r = {m: {"overall": {"delta": 0.0, "lower_1s": 0.0, "p_value": 0.9}} for m in have}
    g = run.gate_verdict(r, cfg, None, None, task=task)
    assert g["verdict"] == "incomplete" and any(missing in m for m in g["missing_inputs"])


# ---- metric agreement, QE report-only, split-judge claim
def test_metricx_qe_is_report_only():
    g = verdict(res(metricx_xl_qe={"delta": -9.0, "lower_1s": -9.0}))
    assert g["verdict"] != "fail" and "metricx-xl-qe" in g["report_only"]
    assert not any("qe" in r["name"] for r in g["guardrails"])


def test_claim_needs_both_metric_families_significant():
    win = {"delta": 1.0, "lower_1s": 0.5, "p_value": 0.001}
    # DESIGN principle 5: no candidate wins on one metric alone
    mixed = res(metricx_xl_ref=win, xcomet_xl={"delta": -0.001, "lower_1s": -0.005})
    assert verdict(mixed)["verdict"] == "no-promotion"
    flat = res(metricx_xl_ref=win, xcomet_xl={"delta": 0.01, "lower_1s": -0.001, "p_value": 0.2})
    assert verdict(flat)["verdict"] == "no-promotion"  # xcomet positive but not significant
    both = res(metricx_xl_ref=win, xcomet_xl={"delta": 0.02, "lower_1s": 0.01, "p_value": 0.001})
    assert verdict(both)["verdict"] == "pass"
    qe_only = res(metricx_xl_qe=win)
    assert verdict(qe_only)["verdict"] == "no-promotion"


def test_required_metrics_name_xcomet_for_mt():
    cfg = {"mt_metrics": ["chrf", "xcomet-xl", "metricx-xl-ref", "metricx-xl-qe"]}
    assert gate.required_metrics(cfg, "mt") == ["xcomet-xl", "metricx-xl-ref"]
    g = run.gate_verdict(res(metricx_xl_ref={}), cfg | CFG, task="mt")
    assert g["verdict"] == "incomplete" and any("xcomet" in m for m in g["missing_inputs"])


def split_judge(neon_low, combined_low=None):
    s = lambda low: {"win_rate": 0.6, "ci_low": low, "ci_high": 0.8}
    rep = {
        "judges": {"gemini": {"hydrogen": s(0.46), "neon-high": s(neon_low)}}
    }  # family -> judge, as judge_pairwise writes it
    if combined_low is not None:
        rep["combined"] = s(combined_low)
    return {"verdict": "pass", "judges": ["hydrogen", "neon-high"], "mode": "pairwise", "report": rep}


def test_one_judge_slice_cannot_promote(cal_ok):
    assert verdict(judge=split_judge(0.6, 0.48))["verdict"] == "no-promotion"  # combined decides
    assert verdict(judge=split_judge(0.6, 0.55))["verdict"] == "pass"
    assert verdict(judge=split_judge(0.6))["verdict"] == "no-promotion"  # no combined: every judge must clear 0.5
    assert verdict(judge=split_judge(0.6, 0.48))["guardrails"]  # guardrails still check each judge


# ---- hardware-tier budgets (DESIGN addendum 2026-12-18, tier budgets)
def _lat(sys_vram, ctl_vram=10.0, sys_p95=None, ctl_p95=None):
    side = lambda v, p: {k: x for k, x in (("peak_mem_mb", v), ("latency_p95_ms", p)) if x is not None}
    return {"system": side(sys_vram, sys_p95), "control": side(ctl_vram, ctl_p95)}


def test_vram_budget_comes_from_profiles():
    from evals import tiers
    from stark_translate import profiles

    for name, b in profiles.TIER_BUDGETS.items():
        want = b.min_vram_gb * 1024 if b.min_vram_gb else None
        assert tiers.hw_budgets(name)["peak_mem_mb"] == want
        assert tiers.hw_budgets(name)["latency_p95_ms"] is None  # no agreed latency number
    assert tiers.DEFAULT_HW_TIER == "heavy"


def _gv(latency, hw="standard"):
    from evals import tiers

    return run.gate_verdict(res(), CFG | {"budgets": tiers.hw_budgets(hw)}, None, None, latency=latency)


def test_vram_over_budget_fails_and_under_passes():
    over = _gv(_lat(13 * 1024))  # standard = 12 GB
    assert over["verdict"] == "fail"
    assert "peak_mem_mb" in names(over, False)
    ok = _gv(_lat(11 * 1024))
    assert ok["verdict"] == "no-promotion"
    assert "peak_mem_mb" in names(ok, True)


def test_latency_without_budget_is_report_only():
    g = _gv(_lat(1000, sys_p95=5000.0, ctl_p95=100.0))  # far worse latency: no row, no failure
    assert g["verdict"] == "no-promotion"
    assert not any(r["name"] == "latency_p95_ms" for r in g["guardrails"])
    assert any("latency_p95_ms" in x for x in g["report_only"])
    assert g["missing_inputs"] == []


def test_gain_claim_fires_only_with_guardrails_held():
    assert _gv(_lat(8 * 1024, ctl_vram=11 * 1024))["verdict"] == "pass"  # 27 % lower memory
    assert _gv(_lat(10.5 * 1024, ctl_vram=11 * 1024))["verdict"] == "no-promotion"  # 5 % only
    bad = _gv(_lat(8 * 1024, ctl_vram=11 * 1024), hw="mini")  # 8 GB tier: 8 GB is at the ceiling
    assert bad["verdict"] != "fail"
    assert _gv(_lat(13 * 1024, ctl_vram=20 * 1024))["verdict"] == "fail"  # gain 35 %, over budget


def test_missing_measurement_is_incomplete_not_a_crash():
    assert _gv(None)["missing_inputs"]
    g = _gv({"system": {}, "control": {}})
    assert g["verdict"] == "incomplete"


def test_latency_from_meta_prefers_set_values(tmp_path):
    def arm(name, meta):
        (tmp_path / name).mkdir()
        (tmp_path / name / "meta.json").write_text(__import__("json").dumps(meta))
        return tmp_path / name

    s = arm("s", {"vram_peak_gb": 5.0, "sets": {"x": {"latency_ms_p95": 900.0, "vram_peak_gb": 3.0}}})
    c = arm("c", {"vram_peak_gb": 6.0, "sets": {"x": {"latency_ms_p95": 1000.0}}})
    lat = run.latency_from_meta(s, c, "x")
    assert lat["system"] == {"latency_p95_ms": 900.0, "peak_mem_mb": 3.0 * 1024}
    assert lat["control"] == {"latency_p95_ms": 1000.0, "peak_mem_mb": 6.0 * 1024}  # top-level fallback
    assert run.latency_from_meta(tmp_path / "none", c, "x") is None


def test_latency_from_stt_screen_summary(tmp_path):
    import json

    def arm(name, summary):
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{name}__s.summary.json").write_text(json.dumps(summary))
        return tmp_path / name

    full = {
        "vram": {"delta_mib": 1168, "max_mib": 1385},
        "latency_b1": {"latency_ms": {"p95": 1046.0}},
        "quality_pass_batch_latency_ms": {"p95": 927.0},
    }
    old = {"vram": {"delta_mib": 900}, "quality_pass_batch_latency_ms": {"p95": 800.0}}
    # system and control outputs carry their own tag: a__s.jsonl, b__s.jsonl
    lat = run.latency_from_meta(arm("a", full), arm("b", old), "a__s", control_set_name="b__s")
    assert lat["system"] == {"latency_p95_ms": 1046.0, "peak_mem_mb": 1168}  # batch-1 p95 wins
    assert lat["control"] == {"latency_p95_ms": 800.0, "peak_mem_mb": 900}  # fallback to the quality pass


def test_efficiency_claim_needs_latency_not_much_worse():
    cfg = CFG | {"budgets": {"latency_p95_ms": None, "peak_mem_mb": 16384}}

    def claim(sys_p95):
        lat = {
            "system": {"latency_p95_ms": sys_p95, "peak_mem_mb": 800},
            "control": {"latency_p95_ms": 1000, "peak_mem_mb": 1000},
        }
        out = run.gate_verdict(res(), cfg, None, None, latency=lat)
        return next(c for c in out["claims"] if c["name"].startswith("latency or memory"))["holds"]

    assert claim(1040)  # memory -20 %, latency +4 %: within tolerance
    assert not claim(1300)  # memory -20 %, latency +30 %


def test_stt_summary_vram_is_the_whole_run_not_the_batch1_pass(tmp_path):
    """The batch-1 sampler starts after the model load (or reads 0): its delta is not a footprint."""
    import json

    f = tmp_path / "x.summary.json"
    f.write_text(json.dumps({
        "vram": {"baseline_mib": 216, "max_mib": 6761, "delta_mib": 6545},
        "latency_b1": {"latency_ms": {"p95": 500.0}, "vram": {"baseline_mib": 2959, "max_mib": 3375, "delta_mib": 416}},
    }))  # fmt: skip
    assert run.stt_summary_side(f) == {"latency_p95_ms": 500.0, "peak_mem_mb": 6545}


def test_stt_compare_reports_corpus_wer_not_clip_mean():
    segs = [
        type("S", (), {"group": "g", "stratum": "a", "refs": [r], "lang_pair": "en-en"})()
        for r in ("a b c", "d e f " * 10)
    ]
    hyps_sys = ["a b c", "d e f " * 10]
    hyps_ctl = ["a b c x y z w v u t s r q p", "d e f " * 10]  # 11 insertions in the 3-word clip
    ident = lambda t: t
    s = run.score_all("stt", ["wer"], type("P", (), {"segments": segs, "hyps": hyps_sys})(), normalizer=ident)
    c = run.score_all("stt", ["wer"], type("P", (), {"segments": segs, "hyps": hyps_ctl})(), normalizer=ident)
    o = run.compare("stt", ["wer"], segs, s, c, 100)["wer"]["overall"]
    assert o["control_mean"] == pytest.approx(11 / 33)  # per-clip mean would be (11/3 + 0) / 2
    assert o["system_mean"] == 0.0
    assert o["delta"] == pytest.approx(11 / 33)


def test_stt_summary_prefers_valid_batch1_vram_else_whole_run(tmp_path):
    import json

    b1 = {"latency_ms": {"p95": 500.0}, "vram": {"baseline_mib": 216, "delta_mib": 3100, "batch1_valid": True}}
    d = {"vram": {"baseline_mib": 216, "max_mib": 6761, "delta_mib": 6545}, "latency_b1": b1}
    f = tmp_path / "x.summary.json"
    f.write_text(json.dumps(d))
    assert run.stt_summary_side(f) == {"latency_p95_ms": 500.0, "peak_mem_mb": 3100}
    del d["latency_b1"]["vram"]  # an old summary: no batch-1 block at all
    f.write_text(json.dumps(d))
    assert run.stt_summary_side(f)["peak_mem_mb"] == 6545


def test_stt_summary_invalid_batch1_vram_gives_no_memory_and_the_gate_is_incomplete(tmp_path):
    import json

    b1 = {"latency_ms": {"p95": 500.0}, "vram": {"baseline_mib": 216, "delta_mib": 0, "batch1_valid": False}}
    f = tmp_path / "x.summary.json"
    f.write_text(json.dumps({"vram": {"delta_mib": 14263}, "latency_b1": b1}))
    side = run.stt_summary_side(f)
    assert side == {"latency_p95_ms": 500.0}  # no mixed batch-8 against batch-1 comparison
    cfg = CFG | {"budgets": {"latency_p95_ms": None, "peak_mem_mb": 16384}}
    lat = {"system": side, "control": {"latency_p95_ms": 600.0, "peak_mem_mb": 3000}}
    g = run.gate_verdict(res(), cfg, None, None, latency=lat)
    assert g["verdict"] == "incomplete" and any("peak_mem_mb" in m for m in g["missing_inputs"])


def test_a_pair_with_a_loss_takes_no_holm_rank_from_the_other_claims():
    # a significant MetricX/XCOMET loss is not evidence of a gain: its p must not lower the others' Holm factor
    loss = {"delta": -0.01, "lower_1s": -0.02, "p_value": 0.001}
    ev = gate.evaluate(res(metricx_xl_ref=loss, xcomet_xl=loss), {"all": TERM_WIN | {"p_value": 0.06}})
    pair = next(c for c in ev["claims"] if c["name"].startswith("gain on MetricX"))
    term = next(c for c in ev["claims"] if c["name"] == "gain on term accuracy")
    assert pair["p_family"] == 1.0 and term["holds"] is False  # Holm 2 x 0.03 = 0.06


def test_a_mixed_pair_takes_no_holm_rank_either():
    win, loss = {"delta": 1.0, "lower_1s": 0.5, "p_value": 0.001}, {"delta": -0.01, "lower_1s": -0.02, "p_value": 0.001}
    ev = gate.evaluate(res(metricx_xl_ref=win, xcomet_xl=loss), {"all": TERM_WIN | {"p_value": 0.06}})
    assert next(c for c in ev["claims"] if c["name"] == "gain on term accuracy")["holds"] is False


def _b1_summary(path, p95, delta):
    import json

    path.write_text(
        json.dumps({"latency_b1": {"latency_ms": {"p95": p95}, "vram": {"delta_mib": delta, "batch1_valid": True}}})
    )
    return path


def test_summary_overrides_replace_the_file_beside_the_outputs(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "a__s.summary.json").write_text('{"vram": {"delta_mib": 1}}')  # old, must not be read
    s = _b1_summary(tmp_path / "new_a.summary.json", 700.0, 1200)
    c = _b1_summary(tmp_path / "new_b.summary.json", 900.0, 800)
    lat = run.latency_from_meta(tmp_path / "a", tmp_path / "b", "a__s", "b__s", system_summary=s, control_summary=c)
    assert lat["system"] == {"latency_p95_ms": 700.0, "peak_mem_mb": 1200}
    assert lat["control"] == {"latency_p95_ms": 900.0, "peak_mem_mb": 800}
    # one override only: the other side keeps its default place (missing file -> None)
    assert run.latency_from_meta(tmp_path / "a", tmp_path / "b", "a__s", "b__s", system_summary=s) is None
    assert run.latency_from_meta(tmp_path / "a", tmp_path / "b", "a__s", "b__s", system_summary=tmp_path / "x") is None


def test_main_records_summary_paths_and_rejects_them_for_mt(tmp_path, monkeypatch):
    import json

    import pytest

    s = _b1_summary(tmp_path / "s.summary.json", 700.0, 1200)
    c = _b1_summary(tmp_path / "c.summary.json", 900.0, 800)
    seen = {}

    def fake_run_eval(*a, **kw):
        seen.update(kw)
        return {"gate": {"verdict": "incomplete"}}

    monkeypatch.setattr(run, "run_eval", fake_run_eval)
    monkeypatch.setattr(run, "render_md", lambda r: "")
    monkeypatch.setattr(run.schema, "load_dataset", lambda p: [])
    monkeypatch.setattr(run.schema, "load_outputs", lambda p: [])
    base = [
        "--tier",
        "screen",
        "--set",
        "d",
        "--system",
        str(tmp_path / "x" / "a__s.jsonl"),
        "--control",
        str(tmp_path / "y" / "b__s.jsonl"),
        "--out",
        str(tmp_path / "o"),
    ]
    run.main([*base, "--task", "stt", "--system-summary", str(s), "--control-summary", str(c)])
    assert seen["latency"]["system"]["peak_mem_mb"] == 1200
    rep = json.loads((tmp_path / "o" / "report.json").read_text())
    assert rep["latency_summaries"] == {"system": str(s), "control": str(c)}
    run.main([*base, "--task", "stt"])  # default behaviour: nothing recorded
    assert "latency_summaries" not in json.loads((tmp_path / "o" / "report.json").read_text())
    with pytest.raises(SystemExit):
        run.main([*base, "--task", "mt", "--system-summary", str(s)])


def _schema_arm(tmp_path, name, schema, delta):
    import json

    (tmp_path / name).mkdir(exist_ok=True)
    d = {"latency_b1": {"latency_ms": {"p95": 500.0}, "vram": {"delta_mib": delta, "batch1_valid": True}}}
    if schema is not None:
        d["vram_schema"] = schema
    (tmp_path / name / f"{name}__s.summary.json").write_text(json.dumps(d))
    return tmp_path / name


def test_mixed_vram_schema_drops_memory_from_both_sides_and_the_gate_is_incomplete(tmp_path):
    a, b = _schema_arm(tmp_path, "a", 4, 1000), _schema_arm(tmp_path, "b", 5, 3000)
    lat = run.latency_from_meta(a, b, "a__s", "b__s")
    assert lat["system"] == {"latency_p95_ms": 500.0} and lat["control"] == {"latency_p95_ms": 500.0}
    assert lat["memory_note"] == "vram_schema 4 vs 5: memory not compared"
    cfg = CFG | {"budgets": {"latency_p95_ms": None, "peak_mem_mb": 16384}}
    g = run.gate_verdict(res(), cfg, None, None, latency=lat)
    assert g["verdict"] == "incomplete" and any("peak_mem_mb" in m for m in g["missing_inputs"])
    # a missing key counts as its own value
    lat = run.latency_from_meta(_schema_arm(tmp_path, "c", None, 1), b, "c__s", "b__s")
    assert "peak_mem_mb" not in lat["system"] and "memory_note" in lat


def test_equal_vram_schema_keeps_memory(tmp_path):
    a, b = _schema_arm(tmp_path, "a", 5, 1000), _schema_arm(tmp_path, "b", 5, 3000)
    lat = run.latency_from_meta(a, b, "a__s", "b__s")
    assert lat["system"]["peak_mem_mb"] == 1000 and lat["control"]["peak_mem_mb"] == 3000
    assert "memory_note" not in lat


def test_stt_summary_with_schema_but_no_batch1_pass_gives_no_latency_or_memory(tmp_path):
    """A schema-tagged screen run with --latency-n 0 has only batch-8 numbers: never use them in the gate."""
    import json

    f = tmp_path / "x.summary.json"
    f.write_text(json.dumps({
        "vram_schema": 5,
        "vram": {"baseline_mib": 700, "delta_mib": 5300, "load": {"delta_mib": 4700}},
        "quality_pass_batch_latency_ms": {"p95": 120.0},
    }))  # fmt: skip
    assert run.stt_summary_side(f) == {}


# ---- judge pair and paired latency (Addendum 2026-12-20)
def _judge(names):
    j = pw(0.6)
    return j | {"judges": names}


@pytest.mark.parametrize(
    ("names", "usable"),
    [
        (["hydrogen"], False),
        (["terra"], False),
        (["neon-high"], False),
        (["hydrogen", "terra"], False),
        (["hydrogen", "neon-high"], True),
        (["hydrogen", "neon-high", "terra"], True),
    ],
)
def test_default_gate_needs_hydrogen_and_neon(cal_ok, names, usable):
    cfg = CFG | {"require_judge": True, "judge_mode": "pairwise"}
    g = run.gate_verdict(res(), cfg, None, _judge(names))
    assert (not any("judge" in m for m in g["missing_inputs"])) is usable
    if not usable:
        assert g["verdict"] == "incomplete" and "required judge pair" in g["missing_inputs"][0]


def test_neon_failing_calibration_is_incomplete(monkeypatch):
    monkeypatch.setattr(run.judge_calibration, "check_judges", lambda *a, **k: ["neon-high failed"])
    g = run.gate_verdict(
        res(), CFG | {"require_judge": True, "judge_mode": "pairwise"}, None, _judge(["hydrogen", "neon-high"])
    )
    assert g["verdict"] == "incomplete" and "not calibrated" in g["missing_inputs"][0]


def _p95(paired, budget=900, sys_p95=680, mem_budget=None):
    cfg = CFG | {"budgets": {"latency_p95_ms": budget, "peak_mem_mb": mem_budget}}
    lat = {"system": {"latency_p95_ms": sys_p95}, "control": {"latency_p95_ms": 800}}
    if paired is not None:
        lat["paired"] = paired
    return run.gate_verdict(res(), cfg, None, None, latency=lat)


def test_latency_gain_needs_paired_sample_and_budget():
    assert _p95(True)["verdict"] == "pass"
    assert _p95(None)["verdict"] == "pass"  # a caller that sets no flag (meta.json arms, same set)
    g = _p95(False)  # cohere-bk shape: p95 76 % of the control, samples differ
    assert g["verdict"] == "no-promotion" and any("samples differ" in r for r in g["report_only"])
    g = _p95(True, budget=None)  # no latency budget: report only
    assert g["verdict"] == "no-promotion" and any("no budget set" in r for r in g["report_only"])


def _summary(tmp_path, name, n, seed, p95, vram=1000, ids="aaa"):
    f = tmp_path / f"{name}.summary.json"
    f.write_text(json.dumps({"vram_schema": 5, "set": "dev", "latency_b1": {
        "n": n, "seed": seed, "clip_ids_sha256": ids, "latency_ms": {"p95": p95},
        "vram": {"batch1_valid": True, "delta_mib": vram}}}))  # fmt: skip
    return str(f)


@pytest.mark.parametrize(("cn", "cseed", "paired"), [(100, 0, True), (300, 0, False), (100, 1, False)])
def test_summary_pairing_from_n_and_seed(tmp_path, cn, cseed, paired):
    s = _summary(tmp_path, "s", 100, 0, 760)
    c = _summary(tmp_path, "c", cn, cseed, 1000)
    lat = run.latency_from_meta(tmp_path, tmp_path, "s", "c", system_summary=s, control_summary=c)
    assert lat["paired"] is paired and "sample" not in lat["system"]
    cfg = CFG | {"budgets": {"latency_p95_ms": 2000, "peak_mem_mb": None}}
    g = run.gate_verdict(res(), cfg, None, None, latency=lat)
    assert g["verdict"] == ("pass" if paired else "no-promotion")


def test_summary_without_sample_is_unpaired(tmp_path):
    f = tmp_path / "x.summary.json"
    f.write_text(json.dumps({"vram_schema": 5, "quality_pass_batch_latency_ms": {"p95": 5}}))
    lat = run.latency_from_meta(tmp_path, tmp_path, "x", system_summary=str(f), control_summary=str(f))
    assert lat["paired"] is False


def test_same_n_seed_set_but_different_clip_list_is_unpaired(tmp_path):
    s = _summary(tmp_path, "s", 100, 0, 760, ids="aaa")
    same = _summary(tmp_path, "c1", 100, 0, 1000, ids="aaa")
    other = _summary(tmp_path, "c2", 100, 0, 1000, ids="bbb")
    assert (
        run.latency_from_meta(tmp_path, tmp_path, "s", "c1", system_summary=s, control_summary=same)["paired"] is True
    )
    lat = run.latency_from_meta(tmp_path, tmp_path, "s", "c2", system_summary=s, control_summary=other)
    assert lat["paired"] is False and "clip" in lat["pair_note"]


def test_missing_clip_hash_is_unpaired_with_a_note(tmp_path):
    s = _summary(tmp_path, "s", 100, 0, 760, ids=None)  # an older summary: null hash
    c = _summary(tmp_path, "c", 100, 0, 1000, ids=None)
    lat = run.latency_from_meta(tmp_path, tmp_path, "s", "c", system_summary=s, control_summary=c)
    assert lat["paired"] is False and "clip_ids_sha256" in lat["pair_note"]


# ---- release needs both a pairwise and an MQM judge verdict (DESIGN addendum 2026-12-20 (3))
REL = CFG | {"require_judge": True, "judge_modes": ["pairwise", "mqm"], "judge_tasks": ["mt"]}
PAIR = {"verdict": "pass", "judges": ["hydrogen", "neon-high"], "mode": "pairwise",
        "report": {"judges": {k: {"win_rate": 0.6, "ci_low": 0.55, "lower_1s": 0.55} for k in ("hydrogen", "neon-high")}}}  # fmt: skip


def test_release_pairwise_only_is_incomplete(cal_ok):
    g = run.gate_verdict(res(), REL, None, PAIR)
    assert g["verdict"] == "incomplete" and "mqm verdict" in g["missing_inputs"][0]


def test_release_mqm_only_is_incomplete(cal_ok):
    g = run.gate_verdict(res(), REL, None, mqm(0.0))
    assert g["verdict"] == "incomplete" and "pairwise verdict" in g["missing_inputs"][0]


def test_release_both_verdicts_can_pass(cal_ok):
    g = run.gate_verdict(res(), REL, None, [PAIR, mqm(0.0)])
    assert g["missing_inputs"] == [] and g["verdict"] == "pass"


def test_release_a_failing_verdict_fails(cal_ok):
    g = run.gate_verdict(res(), REL, None, [PAIR, mqm(0.0) | {"verdict": "fail"}])
    assert g["verdict"] == "fail" and any("mqm" in r for r in g["reasons"])


def test_release_verdict_for_another_system_is_incomplete(cal_ok):
    ids = {"system": "out/cand.jsonl", "control": "out/ctl.jsonl"}
    other = PAIR | {"system": "out/other.jsonl", "control": "out/ctl.jsonl"}
    g = run.gate_verdict(res(), REL, None, [other, mqm(0.0)], ids=ids)
    assert g["verdict"] == "incomplete" and "not out/cand.jsonl" in g["missing_inputs"][0]
    mine = [PAIR | ids, mqm(0.0) | ids]
    assert run.gate_verdict(res(), REL, None, mine, ids=ids)["missing_inputs"] == []


def test_release_stt_names_the_missing_judge_path(cal_ok):
    cfg = {k: v for k, v in REL.items() if k != "judge_tasks"}
    g = run.gate_verdict(res(), cfg, None, None, task="stt")
    assert g["verdict"] == "incomplete" and "no STT judge path exists yet" in g["missing_inputs"][0]


def test_screen_tier_still_takes_one_pairwise_verdict(cal_ok):
    from evals import tiers

    assert "judge_modes" not in tiers.TIERS["screen"] and tiers.TIERS["release"]["judge_modes"] == ["pairwise", "mqm"]
    g = run.gate_verdict(res(), tiers.TIERS["screen"] | {"require_term_suite": False}, None, PAIR | cnt(200), task="mt")
    assert not [m for m in g["missing_inputs"] if "judge" in m]


# ---- a judge counts by its results, not its name (DESIGN addendum 2026-12-20 (4))
def _only_hydrogen(j):
    rep = {"judges": {"hydrogen": next(iter(j["report"]["judges"].values()))}}
    return j | {"report": rep}  # the name list still names both judges


@pytest.mark.parametrize("judge", [pw(0.6), PAIR], ids=["screen", "release-pairwise"])
def test_names_without_neon_results_are_incomplete_pairwise(cal_ok, judge):
    g = run.gate_verdict(res(), REL, None, [_only_hydrogen(judge), mqm(0.0)])
    assert g["verdict"] == "incomplete"
    assert any("neon" in m and "pairwise" in m and "no result" in m for m in g["missing_inputs"])
    g = run.gate_verdict(res(), CFG | {"require_judge": True, "judge_mode": "pairwise"}, None, _only_hydrogen(judge))
    assert g["verdict"] == "incomplete" and any("neon" in m for m in g["missing_inputs"])


def test_names_without_neon_results_are_incomplete_mqm(cal_ok):
    g = run.gate_verdict(res(), REL, None, [PAIR, _only_hydrogen(mqm(0.0))])
    assert g["verdict"] == "incomplete"
    assert any("neon" in m and "mqm" in m for m in g["missing_inputs"])


def test_names_without_hydrogen_results_are_incomplete(cal_ok):
    j = pw(0.6)
    j["report"]["judges"].pop("hydrogen")
    g = run.gate_verdict(res(), CFG | {"require_judge": True, "judge_mode": "pairwise"}, None, j)
    assert g["verdict"] == "incomplete" and any("hydrogen" in m for m in g["missing_inputs"])


def test_both_judges_in_report_can_pass(cal_ok):
    assert run.gate_verdict(res(), REL, None, [PAIR, mqm(0.0)])["verdict"] == "pass"
    assert run.judge_result_gap(split_judge(0.6, 0.6), "pairwise") is None  # family -> judge nesting


def test_summary_without_its_bound_is_not_a_result(cal_ok):
    j = pw(0.6)
    j["report"]["judges"]["neon-high"] = {"win_rate": 0.6}
    assert "neon" in run.judge_result_gap(j, "pairwise")
    m = mqm(0.0)
    m["report"]["judges"]["neon-high"] = {"delta": {"delta": 0.1}}
    assert "neon" in run.judge_result_gap(m, "mqm")


@pytest.mark.parametrize("value", [None, "", "no-promotion", "ok"])
def test_verdict_without_pass_value_is_incomplete(cal_ok, value):
    j = pw(0.6)
    if value is None:
        j.pop("verdict")
    else:
        j["verdict"] = value
    g = run.gate_verdict(res(), CFG | {"require_judge": True, "judge_mode": "pairwise"}, None, j)
    assert g["verdict"] == "incomplete" and any("verdict" in m and "pass" in m for m in g["missing_inputs"])


# ---- exact verdict match (Addendum 2026-12-20: mode, judge variant, bounds, input hashes)
SCREEN = CFG | {"require_judge": True, "judge_mode": "pairwise", "judge_tasks": ["mt"]}
H = {"candidate_sha256": "a" * 64, "control_sha256": "b" * 64, "set_sha256": "c" * 64}


def test_mqm_verdict_is_not_a_pairwise_screen_verdict(cal_ok):
    g = run.gate_verdict(res(), SCREEN, None, mqm(0.0))
    assert g["verdict"] == "incomplete" and any("mode" in m for m in g["missing_inputs"])
    assert run.gate_verdict(res(), SCREEN, None, pw(0.6))["verdict"] != "incomplete"


def test_required_judge_with_no_declared_mode_is_incomplete(cal_ok):
    cfg = CFG | {"require_judge": True, "judge_tasks": ["mt"]}
    g = run.gate_verdict(res(), cfg, None, pw(0.6))
    assert g["verdict"] == "incomplete" and any("no judge mode" in m for m in g["missing_inputs"])


def test_declared_neon_a_with_results_for_neon_b_is_incomplete(cal_ok):
    j = pw(0.6) | {"judges": ["hydrogen", "neon-a"]}
    j["report"]["judges"] = {
        "hydrogen": j["report"]["judges"]["hydrogen"],
        "neon-b": j["report"]["judges"]["neon-high"],
    }
    g = run.gate_verdict(res(), SCREEN, None, j)
    assert g["verdict"] == "incomplete" and any("neon-a" in m and "neon-b" in m for m in g["missing_inputs"])


def test_calibration_is_checked_on_the_names_with_results(monkeypatch):
    seen = []
    monkeypatch.setattr(run.judge_calibration, "check_judges", lambda names, *a, **k: seen.append(list(names)) or [])
    run.gate_verdict(res(), SCREEN, None, pw(0.6))
    assert seen and sorted(seen[0]) == ["hydrogen", "neon-high"]


def test_summary_with_only_lower_1s_does_not_raise(cal_ok):
    j = pw(0.6)
    j["report"]["judges"] = {k: {"win_rate": 0.6, "lower_1s": 0.55} for k in ("hydrogen", "neon-high")}
    g = run.gate_verdict(res(), SCREEN, None, j)
    assert g["verdict"] != "incomplete" and any("judge pairwise" in r["name"] and r["pass"] for r in g["guardrails"])
    assert any(c["holds"] for c in g["claims"] if "judge pairwise" in c["name"])


def test_input_hashes_must_match_when_the_run_knows_them(cal_ok):
    ok = pw(0.6) | {"inputs": H}
    assert run.gate_verdict(res(), SCREEN, None, ok, ids=H)["verdict"] != "incomplete"
    for bad in (pw(0.6), pw(0.6) | {"inputs": H | {"control_sha256": "d" * 64}}):
        g = run.gate_verdict(res(), SCREEN, None, bad, ids=H)
        assert g["verdict"] == "incomplete" and any("control_sha256" in m or "inputs" in m for m in g["missing_inputs"])


def test_release_without_known_hashes_fails_closed(cal_ok):
    cfg = SCREEN | {"require_input_hashes": True}
    g = run.gate_verdict(res(), cfg, None, pw(0.6), ids={"system": "a"})
    assert g["verdict"] == "incomplete" and any("candidate_sha256" in m for m in g["missing_inputs"])
    assert run.gate_verdict(res(), cfg, None, pw(0.6) | {"inputs": H}, ids={"system": "a"})["verdict"] != "incomplete"
    assert run.gate_verdict(res(), SCREEN, None, pw(0.6), ids={"system": "a"})["verdict"] != "incomplete"


def test_run_eval_judge_inputs_come_from_the_hashes():
    ids = {"system": "s.json", "control": "c.json"} | H
    assert run.judge_inputs(ids) == H
    assert run.judge_inputs({"system": "s.json"}) is None


# ---- term and judge evidence must be complete (Addendum 2026-12-20: term and judge evidence must be complete)
TERMS_CFG = CFG | {"require_term_suite": True, "term_subset": "full"}


def term_report(
    classes=("doctrine", "names"),
    subset="full",
    n_items=40,
    expected=None,
    excluded=("test",),
    sha="a" * 64,
    hyp=("s" * 64, "c" * 64),
    lemmatizer="spacy:es_core_news_md",
):
    """A term report as `terms.run_terms` writes it: class rows plus `_meta` (what was scored)."""
    rows = {c: {"n": 30, "delta": 0.0, "lower_bound_1s": 0.0, "regression": False} for c in classes}
    meta = {"subset": subset, "n_items": n_items, "expected_classes": list(expected or classes),
            "excluded_splits": sorted(excluded), "items_sha256": sha,
            "system_sha256": hyp[0], "control_sha256": hyp[1], "lemmatizer": lemmatizer}  # fmt: skip
    return rows | {"_meta": meta}


def _term_gap(term_results, **kw):
    kw.setdefault("term_items_sha", "a" * 64)  # a term report counts only when bound to this run's files
    kw.setdefault("term_hyp_sha", {"system_sha256": "s" * 64, "control_sha256": "c" * 64})
    g = run.gate_verdict(res(), kw.pop("cfg", TERMS_CFG), term_results, None, **kw)
    return g, [m for m in g["missing_inputs"] if m.startswith("term_suite")]


def test_complete_term_report_passes_the_presence_check():
    g, gap = _term_gap(term_report())
    assert gap == [] and g["verdict"] == "no-promotion"
    assert not any("_meta" in r["name"] for r in g["guardrails"])  # the metadata is not a term class


def test_empty_term_report_is_incomplete():
    g, gap = _term_gap({})
    assert g["verdict"] == "incomplete" and gap and "no class" in gap[0]


def test_report_with_metadata_but_no_class_is_incomplete():
    g, gap = _term_gap(term_report(classes=(), expected=("doctrine",)))
    assert g["verdict"] == "incomplete" and gap


def test_smoke_subset_report_is_incomplete_at_a_full_tier():
    g, gap = _term_gap(term_report(subset="smoke"))
    assert g["verdict"] == "incomplete" and gap and "smoke" in gap[0] and "full" in gap[0]


def test_term_report_missing_a_class_is_incomplete():
    g, gap = _term_gap(term_report(classes=("doctrine",), expected=("doctrine", "names")))
    assert g["verdict"] == "incomplete" and gap and "names" in gap[0]


def test_ambiguity_set_counts_as_an_expected_class():
    g, gap = _term_gap(term_report(expected=("doctrine", "names", "ambiguity_set")))
    assert g["verdict"] == "incomplete" and gap and "ambiguity_set" in gap[0]


@pytest.mark.parametrize("meta", [None, {}, {"subset": "full"}, {"subset": "full", "n_items": 0, "expected_classes": ["a"]},
                                  {"subset": "full", "n_items": 5, "expected_classes": []},
                                  {"subset": "full", "n_items": 5, "expected_classes": ["a"], "items_sha256": "a" * 64},
                                  {"subset": "full", "n_items": 5, "expected_classes": ["a"], "excluded_splits": ["test"]}])  # fmt: skip
def test_term_report_without_usable_metadata_is_incomplete(meta):
    rep = {k: v for k, v in term_report().items() if k != "_meta"}
    if meta is not None:
        rep["_meta"] = meta
    g, gap = _term_gap(rep)
    assert g["verdict"] == "incomplete" and gap


def test_stt_term_input_needs_classes_but_no_item_metadata():
    stt = {"all": {"n_clips": 20, "lower_bound_1s": 0.0, "regression": False}}
    g, gap = _term_gap(stt, task="stt")
    assert gap == [] and g["verdict"] == "no-promotion"
    assert _term_gap({}, task="stt")[1]


def test_term_check_follows_the_tier_subset():
    g, gap = _term_gap(term_report(subset="smoke"), cfg=TERMS_CFG | {"term_subset": "smoke"})
    assert gap == []


def test_run_terms_reports_subset_count_and_every_class(tmp_path):
    items = [
        {"id": "a", "dir": "en-es", "src": "s", "term": "t", "cls": "doctrine", "accepted": ["x"], "forbidden": [],
         "doc": "d1", "ambiguity": False, "smoke": True},
        {"id": "b", "dir": "en-es", "src": "s", "term": "t", "cls": "names", "accepted": ["x"], "forbidden": [],
         "doc": "d2", "ambiguity": True},
        {"id": "c", "dir": "en-es", "src": "s", "term": "t", "cls": "book", "accepted": ["x"], "forbidden": [],
         "doc": "d3", "ambiguity": False, "split": "test"},
    ]  # fmt: skip
    (tmp_path / "t.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    hyps = "".join(json.dumps({"id": i["id"], "hyp": "x"}) + "\n" for i in items)
    (tmp_path / "s.jsonl").write_text(hyps)
    (tmp_path / "c.jsonl").write_text(hyps)
    rep = terms.run_terms(tmp_path / "t.jsonl", tmp_path / "s.jsonl", tmp_path / "c.jsonl", "smoke", None, ("test",))
    meta = rep["gate"]["_meta"]
    # expected classes come from the whole items file (same split filter), not from the subset that was scored
    assert meta["subset"] == "smoke" and meta["n_items"] == 1
    import hashlib

    assert meta["system_sha256"] == hashlib.sha256((tmp_path / "s.jsonl").read_bytes()).hexdigest()
    assert meta["control_sha256"] == hashlib.sha256((tmp_path / "c.jsonl").read_bytes()).hexdigest()
    assert meta["expected_classes"] == ["ambiguity_set", "doctrine", "names"]
    assert meta["excluded_splits"] == ["test"] and meta["items_sha256"] == terms.items_sha256(
        [it for it in items if it["id"] == "a"]
    )
    full = terms.run_terms(tmp_path / "t.jsonl", tmp_path / "s.jsonl", tmp_path / "c.jsonl", "full", None, ())
    assert full["gate"]["_meta"]["excluded_splits"] == [] and full["gate"]["_meta"]["n_items"] == 3
    assert full["gate"]["_meta"]["items_sha256"] != meta["items_sha256"]
    g = run.gate_verdict(res(), TERMS_CFG, rep["gate"], None)
    assert g["verdict"] == "incomplete" and any("smoke" in m for m in g["missing_inputs"])


# ---- the term split and the item ids must be those the tier scores
REL_TERMS = TERMS_CFG | {"term_exclude_splits": []}


def test_screen_split_term_report_is_incomplete_at_release():
    g, gap = _term_gap(term_report(excluded=("test",)), cfg=REL_TERMS)
    assert g["verdict"] == "incomplete" and gap and "split" in gap[0]
    assert _term_gap(term_report(excluded=()), cfg=REL_TERMS)[1] == []


def test_release_split_term_report_is_incomplete_at_screen():
    g, gap = _term_gap(term_report(excluded=()))  # the default tier leaves the test split out
    assert g["verdict"] == "incomplete" and gap and "split" in gap[0]


def test_tiers_name_the_term_split_in_one_place():
    from evals import tiers

    assert tiers.TIERS["release"]["term_exclude_splits"] == []
    assert tiers.TIERS["screen"]["term_exclude_splits"] == ["test"] == tiers.TIERS["smoke"]["term_exclude_splits"]


def test_item_ids_hash_must_match_when_the_run_knows_it():
    assert _term_gap(term_report(), term_items_sha="a" * 64)[1] == []
    g, gap = _term_gap(term_report(), term_items_sha="b" * 64)
    assert g["verdict"] == "incomplete" and gap and "items_sha256" in gap[0]


HYP = {"system_sha256": "s" * 64, "control_sha256": "c" * 64}
REL_HASH = REL_TERMS | {"require_input_hashes": True}  # the release tier fails closed on unknown hashes


def test_term_report_must_match_the_hypothesis_files_the_run_knows():
    assert _term_gap(term_report(), term_hyp_sha=HYP)[1] == []
    for bad in (HYP | {"system_sha256": "x" * 64}, HYP | {"control_sha256": "x" * 64}):
        g, gap = _term_gap(term_report(), term_hyp_sha=bad)
        assert g["verdict"] == "incomplete" and gap and "sha256" in gap[0]
    old = term_report()
    for k in ("system_sha256", "control_sha256"):
        old["_meta"].pop(k)
        assert _term_gap(old, term_hyp_sha=HYP)[1]  # a report without the hash cannot match


def test_release_term_report_is_incomplete_when_the_run_knows_no_hypothesis_hashes():
    ok = {"term_items_sha": "a" * 64, "term_hyp_sha": HYP}
    assert _term_gap(term_report(excluded=()), cfg=REL_HASH, **ok)[1] == []
    g, gap = _term_gap(term_report(excluded=()), cfg=REL_HASH, term_items_sha="a" * 64, term_hyp_sha=None)
    assert g["verdict"] == "incomplete" and gap and "hypothesis" in gap[0]
    assert _term_gap(term_report())[1] == []  # the default helper binds the report to its files


def test_release_term_report_is_incomplete_when_the_items_hash_cannot_be_computed():
    g, gap = _term_gap(term_report(excluded=()), cfg=REL_HASH, term_hyp_sha=HYP, term_items_sha=None)
    assert g["verdict"] == "incomplete" and gap and "items" in gap[0]


def test_screen_term_report_without_run_hashes_is_incomplete():
    for kw in ({"term_items_sha": None}, {"term_hyp_sha": None}):
        g, gap = _term_gap(term_report(), **kw)
        assert g["verdict"] == "incomplete" and gap, kw
    assert _term_gap(term_report())[1] == []


def test_term_hyp_hashes_come_from_the_files(tmp_path):
    import hashlib

    s, c = tmp_path / "s.jsonl", tmp_path / "c.jsonl"
    s.write_bytes(b"sys")
    c.write_bytes(b"ctl")
    assert run.term_hyp_hashes(s, c) == {
        "system_sha256": hashlib.sha256(b"sys").hexdigest(),
        "control_sha256": hashlib.sha256(b"ctl").hexdigest(),
    }
    assert run.term_hyp_hashes(s, tmp_path / "none.jsonl") is None and run.term_hyp_hashes(None, None) is None


@pytest.mark.parametrize("lemmatizer", ["es_stem", "", None, "spacy:en_core_web_sm"])
def test_term_report_scored_without_spacy_is_incomplete(lemmatizer):
    rep = term_report(lemmatizer=lemmatizer)
    if lemmatizer is None:
        del rep["_meta"]["lemmatizer"]  # an old report: the method is unknown
    g, gap = _term_gap(rep)
    assert g["verdict"] == "incomplete" and gap and "lemmatizer" in gap[0]
    assert _term_gap(term_report())[1] == []


def test_run_terms_records_the_lemmatizer(monkeypatch, tmp_path):
    assert terms.SPACY_LEMMATIZER == "spacy:es_core_news_md"
    monkeypatch.setattr(terms, "spacy_available", lambda: False)
    it = {
        "id": "a",
        "dir": "en-es",
        "src": "s",
        "term": "t",
        "cls": "doctrine",
        "accepted": ["x"],
        "forbidden": [],
        "doc": "d",
    }
    (tmp_path / "t.jsonl").write_text(json.dumps(it) + "\n")
    (tmp_path / "h.jsonl").write_text(json.dumps({"id": "a", "hyp": "x"}) + "\n")
    rep = terms.run_terms(tmp_path / "t.jsonl", tmp_path / "h.jsonl", tmp_path / "h.jsonl", "full", None, ())
    assert rep["gate"]["_meta"]["lemmatizer"] == "es_stem"
    assert _term_gap(rep["gate"])[1]  # the gate refuses what the stemmer scored


def test_items_sha256_changes_with_any_scoring_field():
    base = {
        "id": "x",
        "cls": "doctrine",
        "dir": "en-es",
        "term": "t",
        "accepted": ["p"],
        "forbidden": ["q"],
        "split": "dev",
    }
    h = terms.items_sha256([base])
    for k, v in (("accepted", ["p", "r"]), ("forbidden", []), ("cls", "names"), ("split", "test"), ("term", "u")):
        assert terms.items_sha256([base | {k: v}]) != h, k  # same id, one changed field
    assert terms.items_sha256([dict(reversed(list(base.items())))]) == h  # key order does not matter
    other = base | {"id": "y"}
    assert terms.items_sha256([base, other]) == terms.items_sha256([other, base])


def test_changed_variant_with_the_same_ids_makes_the_term_report_incomplete():
    old = {"id": "x", "cls": "doctrine", "accepted": ["p"], "forbidden": []}
    new = old | {"accepted": ["p", "q"]}
    g, gap = _term_gap(term_report(sha=terms.items_sha256([old])), term_items_sha=terms.items_sha256([new]))
    assert g["verdict"] == "incomplete" and gap and "items_sha256" in gap[0]


def test_items_sha256_covers_the_sorted_ids():
    a, b = [{"id": "x"}, {"id": "y"}], [{"id": "y"}, {"id": "x"}]
    assert terms.items_sha256(a) == terms.items_sha256(b) != terms.items_sha256(a[:1])


# ---- judge sample coverage: each of hydrogen and neon must reach the tier count, as the REPORT shows
JUDGE_CFG = SCREEN | {"judge_n": 200}
REL_N = REL | {"judge_n": 300, "judge_n_pairwise": 200}
PW_SUM = {"win_rate": 0.6, "ci_low": 0.55, "lower_1s": 0.55}
MQM_SUM = {"delta": {"delta": 0.1, "upper": 0.0}}


def cnt(n, **per):
    """Pairwise count fields: stated `n_by_judge` and a report whose judge summaries carry the same `n`."""
    by = {"hydrogen": n, "neon-high": n} | per
    return {"n_segments": n, "n_by_judge": dict(by),
            "report": {"n": n, "judges": {k: PW_SUM | {"n": v} for k, v in by.items()}}}  # fmt: skip


def cntm(n):
    """MQM count fields: the non-split MQM report keeps one `n` for the set both judges scored."""
    return {"n_segments": n, "n_by_judge": {"hydrogen": n, "neon-high": n},
            "report": {"n": n, "judges": {k: MQM_SUM for k in ("hydrogen", "neon-high")}}}  # fmt: skip


def _count_gap(g):
    return [m for m in g["missing_inputs"] if "segments" in m or "judged count" in m or "report" in m]


def test_pairwise_verdict_with_50_segments_is_incomplete_at_screen(cal_ok):
    g = run.gate_verdict(res(), JUDGE_CFG, None, pw(0.6) | cnt(50))
    assert g["verdict"] == "incomplete" and any("50" in m and "200" in m for m in _count_gap(g))


def test_non_split_verdict_with_200_each_passes_the_count_check(cal_ok):
    assert run.gate_verdict(res(), JUDGE_CFG, None, pw(0.6) | cnt(200))["missing_inputs"] == []


def test_stated_count_of_200_with_a_report_showing_150_is_incomplete(cal_ok):
    j = pw(0.6) | cnt(200)
    j["report"] = cnt(150)["report"]  # the verdict file says 200; what the judges scored was 150
    g = run.gate_verdict(res(), JUDGE_CFG, None, j)
    assert g["verdict"] == "incomplete" and any("200" in m and "150" in m for m in _count_gap(g))


def test_non_split_report_without_a_count_is_incomplete_whatever_the_verdict_says(cal_ok):
    j = pw(0.6) | {"n_segments": 200, "n_by_judge": {"hydrogen": 200, "neon-high": 200}}  # pw has no `n`
    g = run.gate_verdict(res(), JUDGE_CFG, None, j)
    assert g["verdict"] == "incomplete" and any("no judged count" in m for m in _count_gap(g))


FAMS = {"gemini": ("hydrogen", "neon-high"), "terra": ("terra",)}


def spl(union=200, short=None, overlap=0.2):
    """A split pairwise verdict whose report and stated counts agree. `short` lowers what a judge scored."""
    ids = [f"s{i}" for i in range(union)]
    assigned = run._judge_counts(ids, FAMS, overlap)
    judged = assigned | (short or {})
    rep = {"overlap": overlap, "combined": PW_SUM | {"n": union},
           "judges": {f: {j: PW_SUM | {"n": judged[j]} for j in js} for f, js in FAMS.items()}}  # fmt: skip
    return {"split": list(FAMS), "ids": ids, "n_segments": union, "n_by_judge": dict(judged),
            "n_assigned_by_judge": dict(assigned), "report": rep}  # fmt: skip


@pytest.mark.parametrize("who", ["hydrogen", "neon-high"])
def test_split_verdict_where_one_judge_skipped_assigned_segments_is_incomplete(cal_ok, who):
    full = spl(200)["n_assigned_by_judge"][who]
    g = run.gate_verdict(res(), JUDGE_CFG, None, pw(0.6) | spl(200, short={who: full - 20}))
    assert g["verdict"] == "incomplete"
    assert any(who in m and str(full - 20) in m and str(full) in m for m in _count_gap(g))


def test_split_verdict_with_every_assigned_segment_judged_passes_the_count_check(cal_ok):
    j = pw(0.6) | spl(200)
    assert j["n_by_judge"]["hydrogen"] < 200  # the families share the load; the union reaches 200
    assert run.gate_verdict(res(), JUDGE_CFG, None, j)["missing_inputs"] == []


def test_split_verdict_with_a_union_of_150_is_incomplete_at_screen(cal_ok):
    g = run.gate_verdict(res(), JUDGE_CFG, None, pw(0.6) | spl(150))
    assert g["verdict"] == "incomplete" and any("150" in m and "200" in m for m in _count_gap(g))


def test_split_stated_judged_count_above_the_report_is_incomplete(cal_ok):
    j = pw(0.6) | spl(200, short={"hydrogen": spl(200)["n_assigned_by_judge"]["hydrogen"] - 20})
    j["n_by_judge"]["hydrogen"] = j["n_assigned_by_judge"]["hydrogen"]  # the file claims the full share
    g = run.gate_verdict(res(), JUDGE_CFG, None, j)
    assert g["verdict"] == "incomplete" and any("hydrogen" in m and "report" in m for m in _count_gap(g))


@pytest.mark.parametrize("field", ["n_assigned_by_judge", "n_segments"])
def test_split_stated_assigned_or_union_that_differs_from_the_recount_is_incomplete(cal_ok, field):
    j = pw(0.6) | spl(200)
    if field == "n_segments":
        j[field] = 250
    else:
        j[field]["hydrogen"] += 5
    assert run.gate_verdict(res(), JUDGE_CFG, None, j)["verdict"] == "incomplete"


@pytest.mark.parametrize("drop", ["n_assigned_by_judge", "n_by_judge", "ids"])
def test_split_verdict_without_the_stated_or_recountable_fields_is_incomplete(cal_ok, drop):
    j = pw(0.6) | {k: v for k, v in spl(200).items() if k != drop}
    assert run.gate_verdict(res(), JUDGE_CFG, None, j)["verdict"] == "incomplete"


def test_split_verdict_with_no_recoverable_union_is_incomplete(cal_ok):
    j = pw(0.6) | spl(200)
    del j["report"]["combined"]  # a pairwise split report gives its union in `combined`
    g = run.gate_verdict(res(), JUDGE_CFG, None, j)
    assert g["verdict"] == "incomplete" and any("union" in m for m in _count_gap(g))


@pytest.mark.parametrize("fields", [{}, {"n_segments": 200}, {"ids": [f"s{i}" for i in range(200)]},
                                    {"n_by_judge": {"hydrogen": 200}}, {"n_by_judge": []}])  # fmt: skip
def test_verdict_without_per_judge_counts_is_incomplete(cal_ok, fields):
    g = run.gate_verdict(res(), JUDGE_CFG, None, pw(0.6) | fields)
    assert g["verdict"] == "incomplete" and any(
        "how many" in m or "judged count" in m or "neon-high" in m for m in g["missing_inputs"]
    )


def test_release_counts_each_mode_against_its_own_tier_number(cal_ok):
    both = [PAIR | cnt(200), mqm(0.0) | cntm(300)]
    assert run.gate_verdict(res(), REL_N, None, both)["missing_inputs"] == []
    g = run.gate_verdict(res(), REL_N, None, [PAIR | cnt(200), mqm(0.0) | cntm(299)])
    assert g["verdict"] == "incomplete" and any("mqm" in m and "299" in m for m in _count_gap(g))
    g = run.gate_verdict(res(), REL_N, None, [PAIR | cnt(199), mqm(0.0) | cntm(300)])
    assert g["verdict"] == "incomplete" and any("pairwise" in m and "199" in m for m in _count_gap(g))


def test_a_small_set_needs_all_its_segments_only(cal_ok):
    assert run.gate_verdict(res(), JUDGE_CFG, None, pw(0.6) | cnt(40), n_set=40)["missing_inputs"] == []
    assert run.gate_verdict(res(), JUDGE_CFG, None, pw(0.6) | cnt(30), n_set=40)["verdict"] == "incomplete"
    # a verdict that claims a small set does not lower the bar when the run knows the real set size
    lie = pw(0.6) | cnt(30) | {"n_set": 30}
    assert run.gate_verdict(res(), JUDGE_CFG, None, lie, n_set=400)["verdict"] == "incomplete"
    assert run.gate_verdict(res(), JUDGE_CFG, None, lie)["missing_inputs"] == []  # no run size: the verdict's own


def test_tier_without_a_judge_count_asks_for_none(cal_ok):
    assert run.gate_verdict(res(), SCREEN, None, pw(0.6))["missing_inputs"] == []


def _ten(n):
    from evals import schema

    segs = [schema.Segment(f"s{i}", "plain", "a", ("b",), "en-es", None, f"g{i}") for i in range(n)]
    return segs, schema.Pairing(segs, [f"h{i}" for i in range(n)]), schema.Pairing(segs, [f"c{i}" for i in range(n)])


def test_run_judges_records_counts_per_judge(monkeypatch):
    from evals import judge_pairwise

    segs, ps, pc = _ten(10)
    monkeypatch.setattr(judge_pairwise, "run_pairwise", lambda items, judges, complete=None: {"verdict": "pass"})
    slot = run.run_judges({"judge_mode": "pairwise", "judge_n": 4}, segs, ps, pc)
    assert slot["n_segments"] == 4 == len(slot["ids"]) and slot["n_set"] == 10
    assert slot["n_by_judge"] == {"hydrogen": 4, "neon-high": 4}
    slot = run.run_judges({"judge_mode": "pairwise", "judge_n": 50}, segs, ps, pc)
    assert slot["n_segments"] == 10 and slot["n_by_judge"] == {"hydrogen": 10, "neon-high": 10}


def test_run_judges_split_counts_assigned_and_leaves_unknown_counts_none(monkeypatch):
    from evals import judge_pairwise

    segs, ps, pc = _ten(60)
    monkeypatch.setattr(run.judge_calibration, "check_judges", lambda *a, **k: [])
    monkeypatch.setattr(judge_pairwise, "run_pairwise_split", lambda items, fams, **kw: {"verdict": "pass"})
    slot = run.run_judges({"judge_mode": "pairwise", "judge_n": 0}, segs, ps, pc, split=["gemini", "terra"])
    na = slot["n_assigned_by_judge"]
    assert slot["split"] == ["gemini", "terra"]
    assert na["hydrogen"] == na["neon-high"] < 60  # one family: its share plus the overlap
    assert na["hydrogen"] + na["terra"] >= 60 and set(na) == {"hydrogen", "neon-high", "terra"}
    # a report without counts gives no judged count and no union: nothing falls back to the sample size
    assert slot["n_by_judge"] == {"hydrogen": None, "neon-high": None, "terra": None} and slot["n_segments"] is None
    g = run.gate_verdict(
        res(),
        JUDGE_CFG,
        None,
        pw(0.6) | {k: slot[k] for k in ("split", "ids", "n_segments", "n_by_judge", "n_assigned_by_judge")},
    )
    assert g["verdict"] == "incomplete" and any("union" in m for m in _count_gap(g))


def test_run_judges_split_takes_judged_counts_from_the_report(monkeypatch):
    from evals import judge_pairwise

    segs, ps, pc = _ten(60)
    monkeypatch.setattr(run.judge_calibration, "check_judges", lambda *a, **k: [])
    rep = {"verdict": "pass", "combined": {"n": 55},
           "judges": {"gemini": {"hydrogen": {"n": 20}, "neon-high": {"n": 21}}, "terra": {"terra": {"n": 22}}}}  # fmt: skip
    monkeypatch.setattr(judge_pairwise, "run_pairwise_split", lambda items, fams, **kw: rep)
    slot = run.run_judges({"judge_mode": "pairwise", "judge_n": 0}, segs, ps, pc, split=["gemini", "terra"])
    assert slot["n_by_judge"] == {"hydrogen": 20, "neon-high": 21, "terra": 22} and slot["n_segments"] == 55
    assert slot["n_by_judge"] != slot["n_assigned_by_judge"]  # the gate sees the shortfall


def test_screen_need_stays_200_for_a_verdict_of_20_segments(cal_ok):
    from evals import tiers

    cfg = tiers.TIERS["screen"] | {"require_term_suite": False}
    g = run.gate_verdict(res(), cfg, None, pw(0.6) | cnt(20), task="mt", n_set=400)
    assert g["verdict"] == "incomplete" and any("20" in m and "200" in m for m in _count_gap(g))


def test_run_judges_split_mqm_takes_judged_counts_from_the_family_row(monkeypatch):
    from evals import judge_mqm

    segs, ps, pc = _ten(60)
    monkeypatch.setattr(run.judge_calibration, "check_judges", lambda *a, **k: [])
    rep = {"verdict": "pass", "n": 60, "family": {"gemini": {"n": 30}, "terra": {"n": 28}},
           "judges": {"gemini": {"hydrogen": {"score": 1}, "neon-high": {"score": 1}}, "terra": {"terra": {"score": 1}}}}  # fmt: skip
    monkeypatch.setattr(judge_mqm, "run_mqm_split", lambda s, c, fams, **kw: rep)
    slot = run.run_judges({"judge_mode": "mqm", "judge_n": 0}, segs, ps, pc, split=["gemini", "terra"])
    assert slot["n_by_judge"] == {"hydrogen": 30, "neon-high": 30, "terra": 28}
    assert slot["n_segments"] == 60  # every family has a row, so the union is the whole sample
    rep.pop("n")
    assert (
        run.run_judges({"judge_mode": "mqm", "judge_n": 0}, segs, ps, pc, split=["gemini", "terra"])["n_segments"]
        is None
    )
