"""Overnight SFT chain, GPU queue runner and mix materializer. No GPU, no model."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

from training import materialize_mix as mm

ROOT = Path(__file__).resolve().parent.parent
CHAIN = ROOT / "scripts" / "cuda" / "overnight_sft_chain.sh"
QUEUE = ROOT / "scripts" / "cuda" / "gpu_queue.sh"
ARMS = ["e4b_sft_v3", "e2b_sft_v3", "e4b_qat_sft_v3", "e2b_qat_sft_v3", "e4b_sft_v4a"]
CONFIGS = ROOT / "training" / "configs"


def run_queue(tmp_path, lines, extra_env=None, timeout=30):
    qdir, logs = tmp_path / "q", tmp_path / "logs"
    qdir.mkdir(exist_ok=True)
    (qdir / "queue.txt").write_text("".join(f"{x}\n" for x in lines))
    env = {
        **os.environ,
        "QUEUE_DIR": str(qdir),
        "LOG_DIR": str(logs),
        "POLL": "1",
        "ONCE": "1",
        "IDLE_MAX_MIB": "0",
        "GPU_BUSY_CMD": "false",
        **(extra_env or {}),
    }
    r = subprocess.run(["bash", str(QUEUE)], env=env, capture_output=True, text=True, timeout=timeout, check=False)
    return r, qdir, logs


def test_scripts_parse():
    for s in (CHAIN, QUEUE):
        assert subprocess.run(["bash", "-n", str(s)], check=False).returncode == 0


def test_queue_runs_in_order_and_continues_after_failure(tmp_path):
    lines = ["# comment", "echo one", "", "exit 3", "echo three"]
    r, _, logs = run_queue(tmp_path, lines)
    assert r.returncode == 0, r.stderr
    assert (logs / "2.done").read_text().startswith("exit=0")
    assert (logs / "4.failed").read_text().startswith("exit=3")
    assert (logs / "5.done").exists()
    assert (logs / "2.log").read_text().strip() == "one"
    assert (logs / "5.cmd").read_text().strip() == "echo three"
    assert not list(logs.glob("*.running"))
    assert not (logs / "1.done").exists()  # comment lines get no status


def test_queue_skips_lines_with_status(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "1.done").write_text("exit=0 seconds=1\n")
    marker = tmp_path / "ran"
    r, _, _ = run_queue(tmp_path, [f"touch {marker}", "true"])
    assert r.returncode == 0
    assert not marker.exists()
    assert (logs / "2.done").exists()


def test_queue_never_overlaps_jobs(tmp_path):
    lock = tmp_path / "lock"
    job = f"test ! -e {lock} && touch {lock} && sleep 0.3 && rm {lock}"
    r, _, logs = run_queue(tmp_path, [job, job, job], {"GPU_BUSY_CMD": f"test -e {lock}"})
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in logs.glob("*.done")) == ["1.done", "2.done", "3.done"]


def test_queue_waits_while_gpu_busy(tmp_path):
    qdir = tmp_path / "q"
    qdir.mkdir()
    (qdir / "queue.txt").write_text("echo hi\n")
    env = {
        **os.environ,
        "QUEUE_DIR": str(qdir),
        "LOG_DIR": str(tmp_path / "logs"),
        "POLL": "1",
        "ONCE": "1",
        "GPU_BUSY_CMD": "true",
    }
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run(["bash", str(QUEUE)], env=env, capture_output=True, timeout=4, check=False)
    assert not list((tmp_path / "logs").glob("*.done"))


def test_queue_picks_up_appended_line(tmp_path):
    qfile = tmp_path / "q" / "queue.txt"

    def append():
        time.sleep(0.5)
        with qfile.open("a") as fh:
            fh.write("echo appended\n")

    t = threading.Thread(target=append)
    t.start()
    r, _, logs = run_queue(tmp_path, ["sleep 2"])
    t.join()
    assert r.returncode == 0
    assert (logs / "2.done").exists()
    assert (logs / "2.log").read_text().strip() == "appended"


def chain(arm, tmp_path, env=None):
    e = {**os.environ, "RUN_ROOT": str(tmp_path / "runs"), "RUN_DATE": "20260101", **(env or {})}
    return subprocess.run(["bash", str(CHAIN), arm, "--dry-run"], env=e, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("arm", ARMS)
def test_chain_dry_run_prints_every_step_and_writes_nothing(arm, tmp_path):
    r = chain(arm, tmp_path)
    assert r.returncode == 0, r.stderr
    for name in ("preflight", "data", "train", "export", "cleanup", "gen", "screen", "summary"):
        assert f"step {name}" in r.stdout
    assert "--require-approved" in r.stdout
    assert "llama.cpp-v1.2.0" in r.stdout
    assert not (tmp_path / "runs").exists()


def test_chain_quant_type_and_control_per_arm(tmp_path):
    assert "--qtype Q4_K_M" in chain("e4b_sft_v3", tmp_path).stdout
    assert "e2b_q4km_v120" in chain("e2b_sft_v3", tmp_path).stdout
    out = chain("e4b_qat_sft_v3", tmp_path).stdout
    assert "--qtype Q4_0" in out and "e4b_qat_v120" in out


def test_chain_rejects_bad_arm(tmp_path):
    assert subprocess.run(["bash", str(CHAIN), "nope"], capture_output=True, check=False).returncode == 2
    assert subprocess.run(["bash", str(CHAIN)], capture_output=True, check=False).returncode == 2


def test_chain_passes_judge_args_and_names_no_judge(tmp_path):
    r = chain("e4b_sft_v3", tmp_path, {"JUDGE_ARGS": "--judge-split gemini,terra --judge-overlap 0.2"})
    assert "--judge-overlap" in r.stdout and "--judge-split" in r.stdout
    assert "--judges" not in r.stdout
    text = CHAIN.read_text().lower()
    assert "hydrogen" not in text and "neon" not in text


def _row(en, es, **kw):
    return {"en": en, "es": es, **kw}


def test_sample_rows_is_deterministic_and_ordered():
    rows = [_row(str(i), str(i)) for i in range(100)]
    a, b = mm.sample_rows(rows, 10, 42), mm.sample_rows(rows, 10, 42)
    assert a == b and len(a) == 10
    assert [int(r["en"]) for r in a] == sorted(int(r["en"]) for r in a)
    with pytest.raises(ValueError):
        mm.sample_rows(rows, 101, 1)


def write_mix(tmp_path, rows, sha=None, approved=False):
    f = tmp_path / "part.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    digest = sha or hashlib.sha256(f.read_bytes()).hexdigest()
    comp = {"name": "part", "path": str(f), "rows": "all", "sha256": digest}
    mix = {"seed": 1, "guard": {"require_approved": ["part"] if approved else []}, "components": [comp]}
    m = tmp_path / "mix.json"
    m.write_text(json.dumps(mix))
    return m


def test_materialize_ok_and_sha_mismatch(tmp_path):
    m = write_mix(tmp_path, [_row("a", "b")])
    assert mm.materialize(m, tmp_path / "out")["components"]["part"]["rows"] == 1
    bad = write_mix(tmp_path, [_row("a", "b")], sha="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        mm.materialize(bad, tmp_path / "out")
    assert mm.main(["--mix", str(bad), "--out-dir", str(tmp_path / "out")]) == 1


def test_materialize_rejects_unapproved_rows(tmp_path):
    m = write_mix(tmp_path, [_row("a", "b")], approved=True)
    with pytest.raises(ValueError, match="approval"):
        mm.materialize(m, tmp_path / "out")


def test_chain_reads_approval_records_from_the_mix(tmp_path):
    mix = json.loads((ROOT / "training" / "configs" / "sft_v3_mix.json").read_text())
    for comp in mix["components"]:
        if comp["name"] == "sermon_pairs_train_v3":
            comp["records"] = "/elsewhere/sermon_records.jsonl"
    path = tmp_path / "mix.json"
    path.write_text(json.dumps(mix))
    r = chain("e4b_sft_v3", tmp_path, {"MIX": str(path)})
    assert r.returncode == 0, r.stderr
    assert "--approval-records /elsewhere/sermon_records.jsonl" in r.stdout


def test_committed_mix_keeps_pairs_and_records_together():
    mix = json.loads((ROOT / "training" / "configs" / "sft_v3_mix.json").read_text())
    for comp in mix["components"]:
        if comp.get("records"):
            assert Path(comp["records"]).parent == Path(comp["path"]).parent, comp["name"]


def test_run_term_subset_flag_overrides_the_tier(monkeypatch, tmp_path):
    from evals import run, terms

    seen = {}

    class Stop(Exception):
        pass

    def fake_run_terms(items, system, control, subset, judge, exclude_splits=()):
        seen["subset"], seen["exclude"] = subset, tuple(exclude_splits)
        raise Stop

    monkeypatch.setattr(terms, "run_terms", fake_run_terms)
    monkeypatch.setattr(terms, "spacy_available", lambda: True)
    for name in ("set", "sys", "ctl", "ts", "tc"):
        (tmp_path / f"{name}.jsonl").write_text("")
    args = ["--tier", "screen", "--task", "mt", "--set", str(tmp_path / "set.jsonl")]
    args += ["--system", str(tmp_path / "sys.jsonl"), "--control", str(tmp_path / "ctl.jsonl")]
    args += ["--out", str(tmp_path / "out"), "--terms-system", str(tmp_path / "ts.jsonl")]
    args += ["--terms-control", str(tmp_path / "tc.jsonl"), "--term-subset", "smoke"]
    with pytest.raises(Stop):
        run.main(args)
    assert seen["subset"] == "smoke"
    assert seen["exclude"] == ("test",)


def test_term_items_can_leave_out_the_test_split(tmp_path):
    from evals import terms

    p = tmp_path / "terms.jsonl"
    rows = [{"id": "a", "split": "dev", "smoke": True}, {"id": "b", "split": "test", "smoke": True}, {"id": "c"}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [i["id"] for i in terms.load_items(p, "full")] == ["a", "b", "c"]
    assert [i["id"] for i in terms.load_items(p, "full", exclude_splits=("test",))] == ["a", "c"]
    assert [i["id"] for i in terms.load_items(p, "smoke", exclude_splits=("test",))] == ["a"]


# ---- SFT v4a: the v3 recipe without the verse rows


def test_v4a_arm_is_the_v3_recipe_with_the_v4a_mix(tmp_path):
    v3, v4 = chain("e4b_sft_v3", tmp_path), chain("e4b_sft_v4a", tmp_path)
    assert v4.returncode == 0, v4.stderr
    assert "sft_v4a_mix.json" in v4.stdout and "sft_v3_mix.json" in v3.stdout
    assert "--qtype Q4_K_M" in v4.stdout and "e4b_q4km_v120" in v4.stdout
    assert "gemma-4-E4B-it" in v4.stdout and "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c" in v4.stdout
    assert "--verse-pairs" in v3.stdout and "--verse-pairs" not in v4.stdout
    assert "--sermon-pairs" in v4.stdout and "--glossary-pairs" in v4.stdout


def test_v4a_mix_has_no_verse_component_and_keeps_the_guard():
    v3 = json.loads((CONFIGS / "sft_v3_mix.json").read_text())
    v4 = json.loads((CONFIGS / "sft_v4a_mix.json").read_text())
    assert v4["name"] == "sft_v4a_mix" and v4["note"]
    assert v4["seed"] == v3["seed"]
    assert not [c for c in v4["components"] if "verse" in c["name"]]
    assert v4["components"] == [c for c in v3["components"] if "verse" not in c["name"]]
    assert v4["guard"]["splits"] == v3["guard"]["splits"]
    assert v4["guard"]["require_approved"] == v3["guard"]["require_approved"]
    assert v4["guard"]["verses"] is True  # the held-out verse check covers verses quoted in sermon rows


def test_v4a_mix_materializes(tmp_path):
    v4 = json.loads((CONFIGS / "sft_v4a_mix.json").read_text())
    for comp in v4["components"]:
        f = tmp_path / f"{comp['name']}.jsonl"
        f.write_text(json.dumps(_row("a", "b")) + "\n")
        comp.update(path=str(f), sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        comp.pop("records", None)
    v4["guard"]["require_approved"] = []  # the approval check has its own tests
    m = tmp_path / "mix.json"
    m.write_text(json.dumps(v4))
    res = mm.materialize(m, tmp_path / "out")
    assert sorted(res["components"]) == ["glossary_pairs_v3", "sermon_pairs_train_v3"]


def test_chain_disk_check_uses_the_run_root_filesystem(tmp_path):
    r = chain("e4b_sft_v3", tmp_path, {"RUN_ROOT": str(tmp_path / "not" / "yet")})
    assert f"free disk >= 45 GB on {tmp_path}" in r.stdout
    assert "df -BG --output=avail /mnt/e" not in CHAIN.read_text()


def test_chain_stop_after_ends_the_chain_at_the_named_step(tmp_path):
    r = chain("e4b_sft_v4a", tmp_path, {"STOP_AFTER": "cleanup"})
    assert r.returncode == 0, r.stderr
    for name in ("preflight", "data", "train", "export", "cleanup"):
        assert f"step {name}" in r.stdout
    for name in ("gen", "screen", "summary"):
        assert f"step {name}" not in r.stdout
    assert "stopping after step cleanup" in r.stdout
    assert "step gen" in chain("e4b_sft_v4a", tmp_path).stdout


def test_chain_rejects_an_unknown_stop_after(tmp_path):
    assert chain("e4b_sft_v4a", tmp_path, {"STOP_AFTER": "nope"}).returncode == 2
