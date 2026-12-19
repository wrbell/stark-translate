"""Tests for evals/test_ledger.py and its use in evals.run and evals.rebaseline. No model loads."""

import json

import pytest

from evals import rebaseline, run, test_ledger


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "registry" / "test_ledger.jsonl"
    monkeypatch.setattr(test_ledger, "LEDGER", path)
    return path


def _seg(i, **extra):
    return {"id": f"s{i}", "stratum": "plain", "src": f"src {i}", "refs": ["ref"], "lang_pair": "en-es", **extra}


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture
def files(tmp_path):
    rows = [_seg(i) for i in range(3)]
    out = [{"id": r["id"], "hyp": "h"} for r in rows]
    return {
        "test": _write(tmp_path / "d" / "test.jsonl", rows),
        "dev": _write(tmp_path / "d" / "dev.jsonl", rows),
        "system": _write(tmp_path / "sys.jsonl", out),
        "control": _write(tmp_path / "ctl.jsonl", out),
        "out": tmp_path / "out",
    }


def _argv(f, tier, which="test"):
    return ["--tier", tier, "--set", str(f[which]), "--system", str(f["system"]), "--control", str(f["control"]),
            "--out", str(f["out"])]  # fmt: skip


@pytest.fixture
def fake_eval(monkeypatch):
    monkeypatch.setattr(run, "run_eval", lambda *a, **k: {"gate": {"verdict": "pass"}, "tier": "x", "task": "mt"})
    monkeypatch.setattr(run, "render_md", lambda rep: "md")


def test_is_test_set_signals(tmp_path):
    assert test_ledger.is_test_set(tmp_path / "mt" / "test.jsonl")
    assert test_ledger.is_test_set(tmp_path / "stt_es" / "fleurs_test.jsonl")
    assert test_ledger.is_test_set(tmp_path / "d" / "test_chunks.jsonl")
    assert test_ledger.is_test_set(tmp_path / "stt_en" / "test" / "audit.jsonl")
    assert not test_ledger.is_test_set(tmp_path / "mt" / "dev.jsonl")
    assert not test_ledger.is_test_set(tmp_path / "d" / "contest.jsonl")
    # the STT screen copies the set into its run dir as <cand>__<name>.set.jsonl (name = folder_file stem)
    assert test_ledger.is_test_set(tmp_path / "w16-ct2" / "w16-ct2__stt_es_fleurs_test.set.jsonl")
    assert test_ledger.is_test_set(tmp_path / "w16-ct2" / "w16-ct2__test_fresh_test.set.jsonl")
    assert not test_ledger.is_test_set(tmp_path / "w16-ct2" / "w16-ct2__stt_es_fleurs_dev.set.jsonl")
    assert not test_ledger.is_test_set(tmp_path / "w16-ct2" / "w16-ct2__dev_fresh_dev.set.jsonl")
    assert not test_ledger.is_test_set(tmp_path / "r" / "latest_contest.jsonl")
    assert test_ledger.is_test_set([{"id": "a", "split": "dev"}, {"id": "b", "split": "test"}])
    assert not test_ledger.is_test_set([{"id": "a", "split": "dev"}, {"id": "b"}])
    assert test_ledger.is_test_set(_write(tmp_path / "x" / "mixed.jsonl", [{"split": "test"}]))  # the row signal


def test_screen_on_test_set_is_refused(files, ledger, fake_eval):
    for tier in ("smoke", "screen"):
        with pytest.raises(SystemExit) as e:
            run.main(_argv(files, tier))
        assert e.value.code not in (0, None)
        assert "release" in str(e.value.code)
    assert not ledger.exists()


def test_release_on_test_set_is_logged(files, ledger, fake_eval):
    assert run.main(_argv(files, "release")) == 0
    (line,) = ledger.read_text().splitlines()
    rec = json.loads(line)
    assert rec["tier"] == "release"
    assert rec["set"] == str(files["test"])
    assert len(rec["sha256"]) == 64
    assert rec["system"] == str(files["system"])
    assert {"utc", "git_sha", "command"} <= set(rec)


def test_dev_set_is_never_logged(files, ledger, fake_eval):
    for tier in ("smoke", "screen", "release"):
        assert run.main(_argv(files, tier, "dev")) == 0
    assert not ledger.exists()


def test_rebaseline_needs_release_flag(files, ledger):
    base = ["regate", "--root", "r", "--control", "c", "--arm", "a", "--out", "o", "--set-file", str(files["test"])]
    with pytest.raises(SystemExit) as e:
        rebaseline.main(base)
    assert "--release" in str(e.value.code)
    assert not ledger.exists()
    # With the flag the ledger line is written before scoring; the missing root then fails later.
    with pytest.raises(Exception) as e2:
        rebaseline.main([*base, "--release"])
    assert not isinstance(e2.value, SystemExit)
    assert len(ledger.read_text().splitlines()) == 1


def test_rebaseline_score_checks_dev_files(files, ledger, monkeypatch, tmp_path):
    monkeypatch.setattr(rebaseline, "data_path", lambda s, eval_root=None: files["test"])
    with pytest.raises(SystemExit):
        rebaseline.main(["score", "--root", "r", "--control", "c"])
    assert not ledger.exists()


def test_generator_guard_checks_names_only(tmp_path, monkeypatch):
    import json

    import pytest

    from evals import test_ledger

    monkeypatch.setattr(test_ledger, "LEDGER", tmp_path / "ledger.jsonl")
    mixed = tmp_path / "terms_v1.1.jsonl"
    mixed.write_text("\n".join(json.dumps({"id": i, "split": s}) for i, s in enumerate(["dev", "test"])) + "\n")
    assert test_ledger.enforce_generator([mixed], release=False, tier="screen", system="x") == []
    named = tmp_path / "x_test.jsonl"
    named.write_text("{}\n")
    with pytest.raises(SystemExit, match="refused"):
        test_ledger.enforce_generator([named], release=False, tier="screen", system="x")
    assert len(test_ledger.enforce_generator([named], release=True, tier="screen", system="x")) == 1
