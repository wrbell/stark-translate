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
if os.environ.get("STUB_ARGV"):
    with open(os.environ["STUB_ARGV"], "a") as fh:
        fh.write(" ".join(a) + "\\n")
out = a[a.index("--out") + 1] if "--out" in a else None
if a[0] == "-c":
    if "spacy" in a[1]:
        sys.exit(0)
    sys.exit(subprocess.call([{sys.executable!r}, *a]))
if out:
    guard = [{{"pass": ok}} for ok in json.loads(os.environ["STUB_GUARDRAILS"])]
    json.dump({{"gate": {{"guardrails": guard, "claims": [], "verdict": "stub"}}}}, open(out, "w"))
"""


def setup(tmp_path):
    run = tmp_path / "run"
    for arm in ("arm", "ctl"):
        (run / arm).mkdir(parents=True)
        (run / arm / "terms_full.jsonl").write_text("{}\n")
        (run / "scores").mkdir(exist_ok=True)
        (run / "scores" / f"{arm}__sermon_en_es.json").write_text("{}")
    stub = tmp_path / "py"
    stub.write_text(textwrap.dedent(STUB))
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return run, stub


def gate(tmp_path, guardrails, **env):
    run, stub = setup(tmp_path)
    e = {
        **os.environ,
        "R": str(run),
        "DEV": "dev.jsonl",
        "ITEMS": "items.jsonl",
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


def test_set_selects_the_scored_set_passed_to_regate_and_judge(tmp_path):
    r, log = gate(tmp_path / "a", [True, True], SET="sermon_es_en")  # setup writes only en-es scores
    assert r.returncode == 0 and "SKIP arm:ctl" in r.stdout and "sermon_es_en" in r.stdout

    calls = tmp_path / "argv"
    real_setup = setup

    def with_es_en(p):
        run, stub = real_setup(p)
        for arm in ("arm", "ctl"):
            (run / "scores" / f"{arm}__sermon_es_en.json").write_text("{}")
        return run, stub

    globals()["setup"] = with_es_en
    try:
        r, log = gate(tmp_path / "b", [True, True], SET="sermon_es_en", STUB_ARGV=str(calls))
    finally:
        globals()["setup"] = real_setup
    assert r.returncode == 0, r.stderr
    assert "rebaseline:judge" in log
    argv = calls.read_text()
    assert "--set sermon_es_en" in argv and "--set sermon_en_es" not in argv


def test_an_unknown_set_is_refused(tmp_path):
    r, _ = gate(tmp_path, [True], SET="nope")
    assert r.returncode == 2 and "SET" in r.stderr
