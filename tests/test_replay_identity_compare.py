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
