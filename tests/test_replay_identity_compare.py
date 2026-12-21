"""`tools/replay_identity_compare.py`: identity of finals/translations, p95 and similarity checks."""

from __future__ import annotations

import csv

from tools import replay_identity_compare as ric

FIELDS = ["english", "spanish_a", "e2e_latency_ms", "marian_similarity"]


def _write(d, lang, rows, session="baseline_20261216"):
    (d / "metrics").mkdir(parents=True, exist_ok=True)
    with (d / "metrics" / f"ab_metrics_{session}_{lang}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(dict(zip(FIELDS, r)) for r in rows)


def _both(d, rows):
    for lang in ("en", "es"):
        _write(d, lang, rows)


ROWS = [("hello", "hola", 1000, 0.9), ("bye", "adios", 1200, 0.8), ("yes", "si", 1100, 0.85)]


def test_identical_runs_pass(tmp_path, capsys):
    _both(tmp_path / "a", ROWS)
    _both(tmp_path / "b", ROWS)
    assert ric.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert "PASS" in capsys.readouterr().out


def test_one_changed_translation_fails(tmp_path):
    _both(tmp_path / "a", ROWS)
    _both(tmp_path / "b", [ROWS[0], ("bye", "chao", 1200, 0.8), ROWS[2]])
    assert ric.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 1


def test_one_changed_final_fails(tmp_path):
    _both(tmp_path / "a", ROWS)
    _both(tmp_path / "b", [ROWS[0], ("bye!", "adios", 1200, 0.8), ROWS[2]])
    assert ric.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 1


def test_p95_allows_max_of_5_percent_or_100_ms():
    base = [{"english": "a", "spanish_a": "b", "e2e_latency_ms": "1000"}]
    ok = [{"english": "a", "spanish_a": "b", "e2e_latency_ms": "1100"}]  # +100 ms: allowed
    bad = [{"english": "a", "spanish_a": "b", "e2e_latency_ms": "1101"}]
    assert ric.compare_lang(base, ok)["ok"] and not ric.compare_lang(base, bad)["ok"]
    big = [{"english": "a", "spanish_a": "b", "e2e_latency_ms": "10000"}]
    ok_big = [{"english": "a", "spanish_a": "b", "e2e_latency_ms": "10500"}]  # +5 %: allowed
    assert ric.compare_lang(big, ok_big)["ok"]


def test_mean_similarity_drop_over_2pp_fails():
    mk = lambda s: [{"english": "a", "spanish_a": "b", "e2e_latency_ms": "1", "marian_similarity": s}]
    assert ric.compare_lang(mk("0.90"), mk("0.881"))["ok"]
    assert not ric.compare_lang(mk("0.90"), mk("0.87"))["ok"]


def test_session_flag_and_empty_cells(tmp_path):
    for d in ("a", "b"):
        for lang in ("en", "es"):
            _write(tmp_path / d, lang, [("x", "y", "", "")], session="s1")
    assert ric.main([str(tmp_path / "a"), str(tmp_path / "b"), "--session", "s1"]) == 0


# --strict: match rows by (sample_start, sample_end); missing rows or measurements fail.
def _r(s, e, en, es, lat="1000", sim="0.9"):
    return {
        "sample_start": str(s),
        "sample_end": str(e),
        "english": en,
        "spanish_a": es,
        "e2e_latency_ms": lat,
        "marian_similarity": sim,
    }


BASE = [_r(0, 10, "a", "a1"), _r(10, 20, "b", "b1"), _r(20, 30, "c", "c1")]


def test_strict_matches_by_sample_range_not_position():
    # an extra final in the candidate shifts positions; by range, the three shared rows match but one is extra
    cand = [_r(0, 10, "a", "a1"), _r(5, 8, "x", "x1"), _r(10, 20, "b", "b1"), _r(20, 30, "c", "c1")]
    r = ric.compare_lang(BASE, cand, strict=True)
    assert r["stt"] == 3 and r["n"] == 4 and not r["ok"]


def test_strict_identical_by_range_passes_in_any_order():
    r = ric.compare_lang(BASE, list(reversed(BASE)), strict=True)
    assert r["ok"] and r["stt"] == r["tr"] == r["n"] == 3


def test_strict_missing_measurement_fails():
    cand = [_r(0, 10, "a", "a1"), _r(10, 20, "b", "b1"), _r(20, 30, "c", "c1", lat="")]
    assert not ric.compare_lang(BASE, cand, strict=True)["ok"]
    assert ric.compare_lang(BASE, cand)["ok"]  # the default mode is unchanged
    one_side = [_r(0, 10, "a", "a1"), _r(10, 20, "b", "b1"), _r(20, 30, "c", "c1", sim="")]
    assert ric.compare_lang(BASE, one_side, strict=True)["ok"]  # preview presence varies run to run


def test_strict_final_without_preview_on_both_sides_passes():
    rows = [_r(0, 10, "a", "a1"), _r(10, 20, "b", "b1", sim="")]
    assert ric.compare_lang(rows, [dict(r) for r in rows], strict=True)["ok"]


def test_strict_duplicate_range_fails():
    cand = [_r(0, 10, "a", "a1"), _r(0, 10, "a", "a1"), _r(20, 30, "c", "c1")]
    assert not ric.compare_lang(BASE, cand, strict=True)["ok"]


def test_strict_rows_without_sample_range_fail():
    rows = [{"english": "a", "spanish_a": "b", "e2e_latency_ms": "1", "marian_similarity": "0.9"}]
    assert not ric.compare_lang(rows, rows, strict=True)["ok"]


def test_strict_flag_exit_status(tmp_path):
    for d, rows in (("a", BASE), ("b", BASE[:2])):
        for lang in ("en", "es"):
            p = tmp_path / d / "metrics"
            p.mkdir(parents=True, exist_ok=True)
            with (p / f"ab_metrics_baseline_20261216_{lang}.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(BASE[0]))
                w.writeheader()
                w.writerows(rows)
    assert ric.main([str(tmp_path / "a"), str(tmp_path / "b"), "--strict"]) == 1
    assert ric.main([str(tmp_path / "a"), str(tmp_path / "a"), "--strict"]) == 0


def test_strict_candidate_without_any_preview_fails():
    # Astra 2026-12-20 20:57 F3: every candidate similarity value removed still passed
    cand = [dict(r, marian_similarity="") for r in BASE]
    r = ric.compare_lang(BASE, cand, strict=True)
    assert not r["ok"] and not r["sim_ok"]
    assert ric.compare_lang(BASE, cand)["ok"]  # the default mode is unchanged


def test_strict_no_preview_on_either_side_fails():
    rows = [dict(r, marian_similarity="") for r in BASE]
    assert not ric.compare_lang(rows, [dict(r) for r in rows], strict=True)["ok"]


def test_strict_preview_coverage_may_drop_one_row_not_two():
    base = [_r(10 * i, 10 * i + 10, f"e{i}", f"s{i}") for i in range(22)]
    one = [dict(r, marian_similarity="") if i == 0 else dict(r) for i, r in enumerate(base)]
    two = [dict(r, marian_similarity="") if i < 2 else dict(r) for i, r in enumerate(base)]
    assert ric.compare_lang(base, one, strict=True)["ok"]
    r = ric.compare_lang(base, two, strict=True)
    assert not r["ok"] and r["sim_n"] == (22, 20)
