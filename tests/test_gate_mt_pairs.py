"""scripts/cuda/gate_mt_pairs.sh with a stub interpreter: call order, and judges only when every guardrail holds."""

import json
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GATE = ROOT / "scripts" / "cuda" / "gate_mt_pairs.sh"

STUB = f"""#!{sys.executable}
import json, os, subprocess, sys
a = sys.argv[1:]
with open(os.environ["STUB_LOG"], "a") as fh:
    tag = ("spacy" if "spacy" in a[1] else "guard" if "guardrails" in a[1] else "verdict") if a[0] == "-c" else (
        a[1].split(".")[-1] + (":" + a[2] if a[1] == "evals.rebaseline" else ""))
    fh.write(tag + "\\n")
if a[0] != "-c" and a[1] == "evals.rebaseline":
    with open(os.environ["STUB_LOG"] + ".args", "a") as fh:
        fh.write(json.dumps(a) + "\\n")
out = a[a.index("--out") + 1] if "--out" in a else None
if a[0] == "-c":
    if "spacy" in a[1]:
        sys.exit(0)
    sys.exit(subprocess.call([{sys.executable!r}, *a]))
if out:
    guard = [{{"pass": ok}} for ok in json.loads(os.environ["STUB_GUARDRAILS"])]
    miss = json.loads(os.environ.get("STUB_MISSING", "[]"))
    json.dump({{"gate": {{"guardrails": guard, "claims": [], "verdict": "stub", "missing_inputs": miss}}}}, open(out, "w"))
"""


def setup(tmp_path):
    run = tmp_path / "run"
    for arm in ("arm", "ctl"):
        (run / arm).mkdir(parents=True, exist_ok=True)
        (run / arm / "sermon_en_es.jsonl").write_text("{}\n")
        if not (run / arm / "terms_full.jsonl").exists():
            (run / arm / "terms_full.jsonl").write_text("{}\n")
        (run / "scores").mkdir(exist_ok=True)
        if not (run / "scores" / f"{arm}__sermon_en_es.json").exists():
            (run / "scores" / f"{arm}__sermon_en_es.json").write_text("{}")
    (tmp_path / "dev.jsonl").write_text("{}\n")
    (tmp_path / "items.jsonl").write_text("{}\n")
    stub = tmp_path / "py"
    stub.write_text(textwrap.dedent(STUB))
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return run, stub


def gate(tmp_path, guardrails, **env):
    run, stub = setup(tmp_path)
    e = {
        **os.environ,
        "R": str(run),
        "DEV": str(tmp_path / "dev.jsonl"),
        "ITEMS": str(tmp_path / "items.jsonl"),
        "GATES": str(tmp_path / "g"),
        "PAIRS": "arm:ctl",
        "PY": str(stub),
        "STUB_LOG": str(tmp_path / "log"),
        "STUB_GUARDRAILS": json.dumps(guardrails),
        **env,
    }
    r = subprocess.run(["bash", str(GATE)], env=e, capture_output=True, text=True, check=False)
    log = (tmp_path / "log").read_text().splitlines() if (tmp_path / "log").exists() else []
    return r, log


def test_gate_script_parses():
    assert subprocess.run(["bash", "-n", str(GATE)], check=False).returncode == 0


def test_judges_run_after_a_judge_free_regate_when_every_guardrail_holds(tmp_path):
    r, log = gate(tmp_path, [True, True])
    assert r.returncode == 0, r.stderr
    assert log == ["spacy", "terms", "rebaseline:regate", "guard", "rebaseline:judge", "rebaseline:regate", "verdict"]
    for ext in ("terms", "nojudge", "judge", "gate"):
        assert (tmp_path / "g" / f"arm__vs__ctl.{ext}.json").exists()


def test_judges_are_skipped_when_a_guardrail_fails(tmp_path):
    r, log = gate(tmp_path, [True, False])
    assert r.returncode == 0, r.stderr
    assert "rebaseline:judge" not in log and log[-1] == "guard"
    assert (tmp_path / "g" / "arm__vs__ctl.nojudge.json").exists()
    assert not (tmp_path / "g" / "arm__vs__ctl.judge.json").exists()


def test_existing_outputs_are_never_overwritten(tmp_path):
    g = tmp_path / "g"
    g.mkdir()
    (g / "arm__vs__ctl.terms.json").write_text("KEEP")
    r, _ = gate(tmp_path, [True])
    assert r.returncode == 0, r.stderr
    assert (g / "arm__vs__ctl.terms.json").read_text() == "KEEP"


def test_every_regate_binds_the_term_report_to_its_inputs(tmp_path):
    r, _ = gate(tmp_path, [True])
    assert r.returncode == 0, r.stderr
    calls = [json.loads(x) for x in (tmp_path / "log.args").read_text().splitlines()]
    regates = [c for c in calls if c[2] == "regate"]
    assert len(regates) == 2
    run = tmp_path / "run"
    for c in regates:
        assert c[c.index("--terms-items") + 1] == str(tmp_path / "items.jsonl")
        assert c[c.index("--terms-system") + 1] == str(run / "arm" / "terms_full.jsonl")
        assert c[c.index("--terms-control") + 1] == str(run / "ctl" / "terms_full.jsonl")


def test_judges_are_skipped_when_a_non_judge_input_is_missing(tmp_path):
    r, log = gate(tmp_path, [True, True], STUB_MISSING=json.dumps(["judge", "term_suite (unbound)"]))
    assert r.returncode == 0, r.stderr
    assert "rebaseline:judge" not in log
    assert not (tmp_path / "g" / "arm__vs__ctl.judge.json").exists()


def test_judges_run_when_only_the_judge_is_missing(tmp_path):
    r, log = gate(tmp_path, [True], STUB_MISSING=json.dumps(["judge"]))
    assert r.returncode == 0, r.stderr
    assert "rebaseline:judge" in log


def _pair_files(tmp_path):
    g = tmp_path / "g"
    return g, {e: g / f"arm__vs__ctl.{e}.json" for e in ("terms", "nojudge", "judge", "gate")}


def test_unchanged_inputs_reuse_outputs_without_rerunning(tmp_path):
    r, _ = gate(tmp_path, [True])
    assert r.returncode == 0, r.stderr
    g, files = _pair_files(tmp_path)
    assert (g / "arm__vs__ctl.inputs.sha256").exists()
    files["terms"].write_text("KEEP")
    (tmp_path / "log").unlink()
    r, log = gate(tmp_path, [True])
    assert "STALE" not in r.stdout and "rebaseline:judge" not in log
    assert files["terms"].read_text() == "KEEP"


def test_changed_input_refuses_the_pair_and_keeps_outputs(tmp_path):
    r, _ = gate(tmp_path, [True])
    assert r.returncode == 0, r.stderr
    _, files = _pair_files(tmp_path)
    files["judge"].write_text("PAID")
    (tmp_path / "run" / "arm" / "terms_full.jsonl").write_text('{"changed": 1}\n')
    (tmp_path / "log").unlink()
    r, log = gate(tmp_path, [True])
    assert "STALE arm:ctl" in r.stdout
    assert [x for x in log if x != "spacy"] == []
    assert files["judge"].read_text() == "PAID"


def test_outputs_without_a_manifest_are_refused(tmp_path):
    g = tmp_path / "g"
    g.mkdir()
    (g / "arm__vs__ctl.terms.json").write_text("OLD")
    r, log = gate(tmp_path, [True])
    assert "STALE arm:ctl" in r.stdout
    assert [x for x in log if x != "spacy"] == []
    assert (g / "arm__vs__ctl.terms.json").read_text() == "OLD"
    assert not (g / "arm__vs__ctl.inputs.sha256").exists()
