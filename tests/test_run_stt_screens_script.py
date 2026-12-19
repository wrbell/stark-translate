"""`scripts/cuda/run_stt_screens.sh`: the ONLY filter and the DRY print-only mode. No model runs."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cuda" / "run_stt_screens.sh"
ALL = ["w16-ct2", "nemotron-3.5", "cohere", "cohere-nano", "granite-2b", "granite-nar", "parakeet-v3", "canary-v2"]


def _dry(tmp_path, **env):
    en, es = tmp_path / "en.jsonl", tmp_path / "es.jsonl"
    en.write_text("{}\n")
    es.write_text("{}\n")
    base = {k: v for k, v in os.environ.items() if k not in ("ONLY", "CANDIDATES")}
    # ALLOW_TEST: pytest tmp paths contain "test", which the script refuses as a test set
    base.update(
        NVIDIA_SMI="true", DRY="1", ALLOW_TEST="1", EN_SET=str(en), ES_SETS=str(es), OUT=str(tmp_path / "out"), **env
    )
    return subprocess.run(["bash", str(SCRIPT)], env=base, capture_output=True, text=True, timeout=60)


def _cands(stdout):
    return [line.split("--candidate ")[1].split()[0] for line in stdout.splitlines() if "--candidate" in line]


def test_default_runs_every_candidate_on_both_sets(tmp_path):
    r = _dry(tmp_path)
    assert r.returncode == 0, r.stderr
    got = _cands(r.stdout)
    assert [c for i, c in enumerate(got) if i % 2 == 0] == ALL and len(got) == 2 * len(ALL)
    assert not (tmp_path / "out").exists()  # a dry run writes nothing


def test_only_keeps_the_listed_candidates(tmp_path):
    r = _dry(tmp_path, ONLY="canary-v2 nemotron-3.5 parakeet-v3")
    assert r.returncode == 0, r.stderr
    assert sorted(set(_cands(r.stdout))) == ["canary-v2", "nemotron-3.5", "parakeet-v3"]
    assert "--stream-ms 80 320 560 1120" in next(ln for ln in r.stdout.splitlines() if "nemotron-3.5" in ln)
    assert "stark-nemo/bin/python" in next(ln for ln in r.stdout.splitlines() if "parakeet-v3" in ln)


def test_only_with_an_unknown_name_is_an_error(tmp_path):
    r = _dry(tmp_path, ONLY="cohere nope")
    assert r.returncode == 2 and "unknown candidate nope" in r.stderr


def test_only_with_score_and_no_control_fails_and_names_control_dir(tmp_path):
    r = _dry(tmp_path, ONLY="parakeet-v3", SCORE="1")
    assert r.returncode == 2 and "CONTROL_DIR" in r.stderr


def test_control_dir_unlocks_a_subset_rerun(tmp_path):
    ctl = tmp_path / "yesterday" / "w16-ct2"
    ctl.mkdir(parents=True)
    r = _dry(tmp_path, ONLY="parakeet-v3", SCORE="1", CONTROL_DIR=str(ctl))
    assert r.returncode == 0, r.stderr


def test_only_that_includes_the_control_needs_no_control_dir(tmp_path):
    r = _dry(tmp_path, ONLY="w16-ct2 parakeet-v3", SCORE="1")
    assert r.returncode == 0, r.stderr


def test_default_stride_is_the_full_set(tmp_path):
    r = _dry(tmp_path)
    lines = [ln for ln in r.stdout.splitlines() if "--candidate" in ln]
    assert lines and all("--stride 1" in ln for ln in lines)


def test_stride_override_warns(tmp_path):
    r = _dry(tmp_path, STRIDE="5")
    assert "WARNING" in r.stderr and "STRIDE=5" in r.stderr
    assert "WARNING" not in _dry(tmp_path).stderr


def test_fair_rerun_script_uses_a_new_folder_and_the_three_arms(tmp_path):
    rerun = SCRIPT.with_name("rerun_stt_fair.sh")
    text = rerun.read_text()
    assert 'ONLY="w16-ct2 cohere cohere-nano"' in text and "fair_" in text
    out = tmp_path / "exists"
    out.mkdir()
    r = subprocess.run(
        ["bash", str(rerun)], env={**os.environ, "NVIDIA_SMI": "true", "OUT": str(out)}, capture_output=True, text=True
    )
    assert r.returncode == 2 and "refusing" in r.stderr


def test_scoring_skips_latency_and_other_side_files(tmp_path):
    name = "stt_es_fleurs_dev"
    out, venvs = tmp_path / "out", tmp_path / "venvs"
    fake = venvs / "stark-nemo" / "bin" / "python"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    ctl, cand = out / "w16-ct2", out / "parakeet-v3"
    ctl.mkdir(parents=True)
    cand.mkdir()
    for side in ("", ".latency_b1", ".clips", ".events"):
        (ctl / f"w16-ct2__{name}{side}.jsonl").write_text("{}\n")
        (cand / f"parakeet-v3__{name}{side}.jsonl").write_text("{}\n")
    (ctl / f"w16-ct2__{name}.set.jsonl").write_text("{}\n")
    log = tmp_path / "eval_calls.log"
    evalpy = tmp_path / "eval_py"
    evalpy.write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
    evalpy.chmod(0o755)
    en = tmp_path / "en.jsonl"
    en.write_text("{}\n")
    env = {k: v for k, v in os.environ.items() if k not in ("ONLY", "CANDIDATES")}
    env.update(
        NVIDIA_SMI="true",  # a stub: the real driver can stall and block the test
        ALLOW_TEST="1",
        EN_SET=str(en),
        ES_SETS=str(en),
        OUT=str(out),
        VENV_ROOT=str(venvs),
        ONLY="parakeet-v3",
        SCORE="1",
        CONTROL_DIR=str(ctl),
        EVAL_PY=str(evalpy),
    )
    subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
    systems = [a for ln in log.read_text().splitlines() for a in ln.split() if a.startswith(str(cand))]
    assert systems and all(s.endswith(f"parakeet-v3__{name}.jsonl") for s in systems)


def test_script_calls_nvidia_smi_through_the_override_variable():
    text = SCRIPT.read_text()
    assert 'NVIDIA_SMI="${NVIDIA_SMI:-nvidia-smi}"' in text
    calls = [ln for ln in text.splitlines() if "nvidia-smi" in ln and not ln.lstrip().startswith("#")]
    assert len(calls) == 1  # only the default of the variable names the real binary
    assert '"$NVIDIA_SMI" --query-gpu' in text
