"""Glossary-term recall for STT (Eval v2 DESIGN: term and name recall), paired by clip, cluster bootstrap."""

from __future__ import annotations

import pytest

from evals import gate, metrics_stt, run, schema, stats, terms

TABLE = {
    "terms": {
        "atonement": {"cls": "doctrine", "default_es": "expiación"},
        "baptism": {"cls": "sacrament", "default_es": "bautismo"},
        "Paul": {"cls": "name", "default_es": "Pablo"},
    }
}


@pytest.fixture(autouse=True)
def _no_spacy(monkeypatch):
    monkeypatch.setattr(terms, "_spacy_es", lambda: None)  # same fallback lemmatizer on both sides


def test_clip_term_hits_count_the_reference_terms_found_in_the_hypothesis():
    ref = "Paul wrote about the atonement. The atonement is complete, and baptism follows."
    hyp = "Paul wrote about the atonements, the atone meant is complete."
    got = metrics_stt.clip_term_hits(ref, hyp, "en", TABLE)
    assert got["doctrine"] == (2, 1)  # two in the reference, one matched (plural, lemma)
    assert got["sacrament"] == (1, 0)
    assert got["name"] == (1, 1)


def test_clip_term_hits_match_case_accents_and_spanish_forms():
    got = metrics_stt.clip_term_hits("La EXPIACION y el bautismo.", "La expiación y los bautismos.", "es", TABLE)
    assert got["doctrine"] == (1, 1) and got["sacrament"] == (1, 1)


def test_clip_without_terms_has_no_entry():
    assert metrics_stt.clip_term_hits("Good evening everyone.", "Good evening.", "en", TABLE) == {}


def test_hits_never_exceed_the_reference_count():
    got = metrics_stt.clip_term_hits("Paul spoke.", "Paul Paul Paul.", "en", TABLE)
    assert got["name"] == (1, 1)


VARIANT_TABLE = {
    "terms": {
        "1 Peter": {
            "cls": "book",
            "default_es": "1 Pedro",
            "en_accepted": ["1 Peter", "First Peter"],
            "es_accepted": ["1 Pedro", "Primera de Pedro"],
        },
        "2 Corinthians": {
            "cls": "book",
            "default_es": "2 Corintios",
            "en_accepted": ["Second Corinthians"],
            "es_accepted": ["2 Corintios"],
        },
        "Corinthians": {
            "cls": "name",
            "default_es": "Corintios",
            "en_accepted": ["Corinthians"],
            "en_forbidden": ["Korinthians"],
        },
        "Paul": {"cls": "name", "default_es": "Pablo", "en_forbidden": ["Pol"]},
        "1 Corinthians": {
            "cls": "book",
            "default_es": "1 Corintios",
            "es_accepted": ["1 Corintios", "Primera de Corintios"],
        },
    }
}


def test_en_accepted_variant_counts_as_a_hit():
    got = metrics_stt.clip_term_hits("Read 1 Peter today.", "Read first Peter today.", "en", VARIANT_TABLE)
    assert got["book"] == (1, 1)


def test_second_corinthians_matches_2_corinthians():
    got = metrics_stt.clip_term_hits("See 2 Corinthians.", "See Second Corinthians.", "en", VARIANT_TABLE)
    assert got["book"] == (1, 1)


def test_terms_are_counted_independently_without_span_competition():
    # before #351 (and again now): "Corinthians" inside a book name still counts as the name "Corinthians"
    got = metrics_stt.clip_term_hits(
        "Second Corinthians, then Corinthians.", "Second Corinthians.", "en", VARIANT_TABLE
    )
    assert got["book"] == (1, 1) and got["name"] == (2, 1)
    nested = {"terms": {"sin": {"cls": "doctrine"}, "original sin": {"cls": "doctrine"}}}
    assert metrics_stt.clip_term_hits("Original sin is sin.", "Original sin.", "en", nested)["doctrine"] == (3, 2)


def test_translation_alternatives_are_not_variants():
    table = {
        "terms": {
            "communion": {"cls": "sacrament", "en_accepted": ["communion", "fellowship"]},
            "faith": {"cls": "doctrine", "en_accepted": ["faith", "belief"]},
        }
    }
    assert metrics_stt.clip_term_hits("Communion today.", "Fellowship today.", "en", table)["sacrament"] == (1, 0)
    assert metrics_stt.clip_term_hits("By faith.", "By belief.", "en", table)["doctrine"] == (1, 0)
    assert metrics_stt.clip_term_hits("We share fellowship.", "We share fellowship.", "en", table) == {}


def test_ordinal_normalizer_folds_spelling_only():
    f = metrics_stt._orthographic_form
    assert f("First Peter") == f("1st Peter") == f("1 Peter") == "1 peter"
    assert f("Primera de Corintios") == f("1.ª de Corintios") == f("1ª de Corintios") == f("1 Corintios")
    assert f("Segundo de Crónicas") == "2 cronicas" and f("Tercera de Juan") == "3 juan"
    assert f("belief") != f("faith")


def test_forbidden_variant_is_not_a_hit():
    got = metrics_stt.clip_term_hits("Paul spoke.", "Pol spoke.", "en", VARIANT_TABLE)
    assert got["name"] == (1, 0)


def test_es_accepted_variant_counts_as_a_hit():
    got = metrics_stt.clip_term_hits("Lee 1 Corintios.", "Lee Primera de Corintios.", "es", VARIANT_TABLE)
    assert got["book"] == (1, 1)


def test_forbidden_variant_is_never_a_surface():
    table = {"terms": {"1 Peter": {"cls": "book", "en_accepted": ["First Peter"], "en_forbidden": ["First Peter"]}}}
    assert metrics_stt.clip_term_hits("Read 1 Peter.", "Read first Peter.", "en", table)["book"] == (1, 0)


def test_term_without_variants_behaves_as_before():
    assert metrics_stt.clip_term_hits("Paul spoke.", "Paul spoke.", "en", VARIANT_TABLE)["name"] == (1, 1)
    assert metrics_stt.clip_term_hits("Pablo habló.", "Habló.", "es", VARIANT_TABLE)["name"] == (1, 0)


def _segs(rows):
    return [schema.Segment(id=i, stratum="s", src="a.wav", refs=(r,), lang_pair="en-es", group=g) for i, r, g in rows]


def test_stt_term_results_flags_a_loss_beyond_two_points_and_passes_equal_systems():
    segs = _segs([(f"c{i}", "the atonement and baptism", f"g{i % 5}") for i in range(30)])
    ctl = {s.id: "the atonement and baptism" for s in segs}
    bad = {s.id: "the and" for s in segs}
    ps, pc = schema.pair(segs, bad, "system"), schema.pair(segs, ctl, "control")
    res = run.stt_term_results(segs, ps, pc, resamples=200, table=TABLE)
    assert res["all"]["regression"] is True and res["all"]["delta"] == -1.0
    assert res["doctrine"]["n_clips"] == 30 and res["doctrine"]["control_recall"] == 1.0
    same = run.stt_term_results(segs, pc, pc, resamples=200, table=TABLE)
    assert same["all"]["regression"] is False and same["all"]["delta"] == 0.0


def test_stt_term_results_pair_by_clip_and_skip_clips_without_terms():
    segs = _segs([("a", "the atonement", "g1"), ("b", "no terms here", "g2"), ("c", "the atonement", "g3")])
    ctl = {"a": "the atonement", "b": "x", "c": "the atonement"}
    sys_ = {"a": "the atonement", "b": "x", "c": "something else"}
    res = run.stt_term_results(
        segs, schema.pair(segs, sys_, "system"), schema.pair(segs, ctl, "control"), resamples=100, table=TABLE
    )
    assert res["all"]["n_clips"] == 2 and res["all"]["system_recall"] == 0.5 and res["all"]["delta"] == -0.5


def test_stt_improvement_flags_use_the_one_sided_claim_rule(monkeypatch):
    def fake(sv, cv, *args, **kw):  # fixed two-sided p by direction: loss 1e-4, gain 0.02, tie 1
        d = sum(sv) / len(sv) - sum(cv) / len(cv)
        p = 1e-4 if d < -1e-9 else 0.02 if d > 1e-9 else 1.0
        return stats.BootstrapResult(d, d - 0.1, d + 0.1, p, len(sv), len(sv))

    monkeypatch.setattr(stats, "paired_bootstrap", fake)
    rows = [(f"d{i}", "the atonement", f"g{i}") for i in range(2)]
    rows += [(f"s{i}", "baptism", f"g{i}") for i in range(6)] + [(f"n{i}", "Paul spoke", f"g{i}") for i in range(3)]
    segs = _segs(rows)
    ctl = {s.id: "the atonement" if s.id[0] == "d" else "Paul" if s.id[0] == "n" else "x" for s in segs}
    sys_ = {s.id: "x" if s.id[0] == "d" else "baptism" if s.id[0] == "s" else "Paul" for s in segs}
    res = run.stt_term_results(
        segs, schema.pair(segs, sys_, "system"), schema.pair(segs, ctl, "control"), resamples=10, table=TABLE
    )
    # four classes: the old two-sided Holm gives the gain 3 * 0.02 = 0.06 (denied); one-sided 4 * 0.01 = 0.04
    assert res["doctrine"]["delta"] < 0 and res["sacrament"]["delta"] > 0 and res["name"]["delta"] == 0
    assert [c for c in res if res[c]["improvement"]] == ["all", "sacrament"]
    assert gate.term_claim_p(res) == pytest.approx(0.04) and gate.term_claim_p(res) < run.ALPHA


def test_gate_decides_with_the_stt_term_input():
    segs = _segs([(f"c{i}", "the atonement", f"g{i % 4}") for i in range(20)])
    ctl = {s.id: "the atonement" for s in segs}
    cfg = {"require_term_suite": True, "require_judge": False}
    ps = schema.pair(segs, ctl, "system")
    ok = run.stt_term_results(segs, ps, ps, resamples=100, table=TABLE)
    assert run.gate_verdict({}, cfg, ok, task="stt")["verdict"] == "no-promotion"  # equal systems: held, nothing gained
    bad = run.stt_term_results(
        segs, schema.pair(segs, {s.id: "x" for s in segs}, "system"), ps, resamples=100, table=TABLE
    )
    assert run.gate_verdict({}, cfg, bad)["verdict"] == "fail"


def test_spanish_stt_term_recall_refuses_the_fallback_stemmer():
    # #279 made the MT term path refuse to score without spaCy; the STT path must refuse too
    segs = [schema.Segment(id="e1", stratum="s", src="a.wav", refs=("La expiación.",), lang_pair="es-en", group="g")]
    ps, pc = schema.pair(segs, {"e1": "La expiación."}, "system"), schema.pair(segs, {"e1": "La expiación."}, "control")
    with pytest.raises(RuntimeError, match="spaCy"):
        run.stt_term_results(segs, ps, pc, resamples=50, table=TABLE)
    assert run.stt_term_results(segs, ps, pc, resamples=50, table=TABLE, allow_stem=True)["doctrine"]["n_clips"] == 1
