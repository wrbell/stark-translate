"""The test-set guard in every eval CLI that reads a set or items file. No model loads, real ledger untouched."""

import json
import sys
import types

import pytest

from evals import gen_mt, rebaseline, run, run_stt_screen, terms, test_ledger
from evals.mt_candidates import riva_translate


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "registry" / "test_ledger.jsonl"
    monkeypatch.setattr(test_ledger, "LEDGER", path)
    return path


@pytest.fixture
def sets(tmp_path):
    row = {"id": "a", "src": "x", "audio": "a.wav", "lang": "en", "lang_pair": "en-es", "refs": ["y"]}
    out = {}
    for name in ("dev.jsonl", "x_test.jsonl"):
        p = tmp_path / "d" / name
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(row) + "\n")
        out[name.split(".")[0]] = p
    return out


class Stop(Exception):
    pass


def _refused(call):
    with pytest.raises(SystemExit) as e:
        call()
    assert "--release" in str(e.value)


def _stt_argv(path, *extra):
    return ["--candidate", "c", "--set", str(path), "--out", "o", *extra]


@pytest.fixture
def stt_stop(monkeypatch):
    def boom(*a, **k):
        raise Stop

    monkeypatch.setitem(sys.modules, "evals.stt_candidates", types.SimpleNamespace(get_candidate=boom))


def test_stt_screen_refuses_test_set(sets, ledger, stt_stop):
    _refused(lambda: run_stt_screen.main(_stt_argv(sets["x_test"])))
    assert not ledger.exists()


def test_stt_screen_dev_and_release(sets, ledger, stt_stop, tmp_path):
    with pytest.raises(Stop):
        run_stt_screen.main(_stt_argv(sets["dev"], "--out", str(tmp_path / "o")))
    assert not ledger.exists()
    with pytest.raises(Stop):
        run_stt_screen.main(_stt_argv(sets["x_test"], "--release"))
    assert len(ledger.read_text().splitlines()) == 1  # logged once


@pytest.fixture
def mt_stop(monkeypatch):
    def boom(*a, **k):
        raise Stop

    monkeypatch.setattr(gen_mt, "read_items", boom)


def _mt_argv(*paths, release=False):
    argv = []
    for p in paths:
        argv += ["--set", str(p), "--out", str(p) + ".out"]
    return [*argv, "--release"] if release else argv


def test_gen_mt_refuses_any_test_set(sets, ledger, mt_stop):
    _refused(lambda: gen_mt.main(_mt_argv(sets["dev"], sets["x_test"])))
    assert not ledger.exists()


def test_gen_mt_dev_and_release(sets, ledger, mt_stop):
    with pytest.raises(Stop):
        gen_mt.main(_mt_argv(sets["dev"]))
    assert not ledger.exists()
    with pytest.raises(Stop):
        gen_mt.main(_mt_argv(sets["x_test"], release=True))
    assert len(ledger.read_text().splitlines()) == 1


@pytest.fixture
def terms_stub(monkeypatch):
    monkeypatch.setattr(terms, "spacy_available", lambda: True)
    monkeypatch.setattr(terms, "run_terms", lambda *a, **k: {"gate": {}})


def _terms_argv(items, tmp_path, *extra):
    return ["--items", str(items), "--system", "s", "--control", "c", "--out", str(tmp_path / "r.json"), *extra]


def test_terms_cli_guards_test_items(sets, ledger, terms_stub, tmp_path):
    _refused(lambda: terms.main(_terms_argv(sets["x_test"], tmp_path)))
    assert terms.main(_terms_argv(sets["dev"], tmp_path)) == 0
    assert not ledger.exists()
    items = sets["dev"].with_name("items.jsonl")
    items.write_text(json.dumps({"id": "t", "split": "test"}) + "\n")
    assert terms.main(_terms_argv(items, tmp_path)) == 0  # test rows are dropped, so no guard
    _refused(lambda: terms.main(_terms_argv(items, tmp_path, "--include-test")))
    assert terms.main(_terms_argv(items, tmp_path, "--include-test", "--release")) == 0
    assert len(ledger.read_text().splitlines()) == 1


@pytest.mark.parametrize("cmd", ["report", "pairs"])
def test_rebaseline_report_and_pairs_guard(cmd, sets, ledger, monkeypatch, tmp_path):
    base = [cmd, "--root", "r", "--control", "c", "--out", str(tmp_path / "o.json")]
    if cmd == "pairs":
        base += ["--ref", "ref", "--arms", "a"]
    monkeypatch.setattr(rebaseline, "build_report", lambda *a, **k: {})
    monkeypatch.setattr(rebaseline, "term_tables", lambda *a, **k: {})
    monkeypatch.setattr(rebaseline, "pair_table", lambda *a, **k: "t")
    monkeypatch.setattr(rebaseline, "data_path", lambda name, root=None: sets["x_test"])
    _refused(lambda: rebaseline.main(base))
    assert not ledger.exists()
    rebaseline.main([*base, "--release"])
    assert ledger.exists()
    monkeypatch.setattr(rebaseline, "data_path", lambda name, root=None: sets["dev"])
    ledger.unlink()
    rebaseline.main(base)
    assert not ledger.exists()


def test_run_terms_items_guard(sets, ledger, monkeypatch):
    seen = []
    monkeypatch.setattr(terms, "spacy_available", lambda: False)  # stops main right after the guard
    items = sets["x_test"]
    base = ["--tier", "screen", "--set", str(sets["dev"]), "--system", "s", "--control", "c", "--out", "o",
            "--terms-system", "ts", "--terms-control", "tc", "--terms-items", str(items)]  # fmt: skip
    with pytest.raises(SystemExit) as e:
        run.main(base)
    assert "--tier release" in str(e.value)
    assert not ledger.exists() and not seen


@pytest.fixture
def mixed_terms(tmp_path):
    p = tmp_path / "terms_v1.1.jsonl"
    rows = [{"id": "a", "split": "dev"}, {"id": "b", "split": "test"}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _seen_kwargs(monkeypatch, module):
    seen = []

    def spy(*a, **k):
        seen.append(k)
        raise Stop

    monkeypatch.setattr(module, "read_items", spy)
    if module is riva_translate:  # no server: the engine load must not connect
        monkeypatch.setattr(riva_translate.RivaLlamaCppEngine, "load", lambda self: self)
    return seen


@pytest.mark.parametrize("module", [gen_mt, riva_translate])
def test_release_reads_test_rows_of_a_mixed_file_and_ledgers_it(module, mixed_terms, ledger, monkeypatch):
    seen = _seen_kwargs(monkeypatch, module)
    with pytest.raises(Stop):
        module.main(_mt_argv(mixed_terms, release=True))
    assert seen[0]["exclude_splits"] == ()
    assert len(ledger.read_text().splitlines()) == 1  # the mixed file holds test rows: logged


@pytest.mark.parametrize("module", [gen_mt, riva_translate])
def test_without_release_a_mixed_file_drops_test_rows_and_is_not_ledgered(module, mixed_terms, ledger, monkeypatch):
    seen = _seen_kwargs(monkeypatch, module)
    with pytest.raises(Stop):
        module.main(_mt_argv(mixed_terms))
    assert seen[0]["exclude_splits"] == ("test",)
    assert not ledger.exists()


def test_has_test_rows_scans_rows_not_names(mixed_terms, sets):
    assert test_ledger.has_test_rows(mixed_terms)
    assert not test_ledger.has_test_rows(sets["dev"])
    assert not test_ledger.has_test_rows(mixed_terms.parent / "missing.jsonl")
