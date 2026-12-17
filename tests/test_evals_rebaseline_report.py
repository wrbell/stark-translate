"""Tests for the re-baseline report tables. Pure data in, markdown out."""

from evals import rebaseline_report as rr


def _rep():
    mk = lambda lat, q: {
        "meta": {"sets": {"sermon_en_es": {"latency_ms_p50": lat}}, "vram_peak_gb": 1.0},
        "sets": {"sermon_en_es": {"absolute": {"metricx-xl-ref": {"mean": q}}}},
    }
    return {
        "arms": {"fast_bad": mk(100, 5.0), "slow_good": mk(900, 3.0), "dominated": mk(950, 5.5), "mid": mk(500, 4.0)}
    }


def test_pareto_marks_non_dominated_arms():
    _, front = rr.pareto(_rep())
    assert front == {"fast_bad", "mid", "slow_good"}


def test_discriminating_splits_items():
    mk = lambda ok: {"pass_by_id": {"i1": ok[0], "i2": ok[1], "i3": ok[2]}}
    rep = {"terms": {"smoke": {"a": mk([True, True, False]), "b": mk([True, False, False])}}}
    d = rr.discriminating(rep, "smoke")
    assert d["all_pass"] == 1 and d["all_fail"] == ["i3"] and d["split"] == [("i2", 1)]
