"""The W17 CT2 screen script (plan mode only) and the seen/unseen helpers. No GPU, no model."""

import json
import os
import subprocess
from pathlib import Path

from evals import seen_report as sr
from evals import splits as sp

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "cuda" / "screen_w17_ct2.sh"


def plan(tmp_path, **env):
    e = {**os.environ, "DRY": "1", "OUT": str(tmp_path / "run"), **env}
    return subprocess.run(["bash", str(SCRIPT)], env=e, capture_output=True, text=True, check=False)


def test_script_parses_and_never_names_llama_server():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], check=False).returncode == 0
    assert "llama-server" not in SCRIPT.read_text()


def test_dry_plan_runs_both_arms_on_three_sets_then_gates(tmp_path):
    r = plan(tmp_path)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert out.count("-m evals.run_stt_screen") == 6 and out.count("--latency-n 100") == 6
    assert out.count("--candidate w16-ct2-live") == 3 and out.count("--candidate w17-ct2-live") == 3
    assert "STARK_W17_CT2=" in out
    assert out.count("-m evals.run --tier screen --task stt") == 3
    assert "--system-summary" in out and "w17-ct2-live__dev_fresh_dev.summary.json" in out
    assert out.count("evals.seen_report identity") == 3 and "evals.seen_report seen" in out
    assert "--quantization" not in out and "int8_float16" in out
    assert not (tmp_path / "run").exists()  # plan mode writes nothing


def test_refuses_an_existing_arm_dir_even_in_plan_mode(tmp_path):
    (tmp_path / "run" / "w17-ct2-live").mkdir(parents=True)
    r = plan(tmp_path)
    assert r.returncode == 2 and "refusing to overwrite" in r.stderr


def test_limit_smoke_has_no_gate_and_no_aa(tmp_path):
    r = plan(tmp_path, LIMIT="20")
    assert r.returncode == 0, r.stderr
    assert "--limit 20" in r.stdout and "--latency-n 5" in r.stdout
    assert "evals.run --tier" not in r.stdout and "A/A" not in r.stdout


def test_strict_plan_dies_on_a_missing_input(tmp_path):
    r = plan(tmp_path, STRICT="1", W17_ADAPTER=str(tmp_path / "nope"))
    assert r.returncode == 2 and "missing" in r.stderr


def test_a_wrong_adapter_hash_stops_the_run(tmp_path):
    ad = tmp_path / "ad"
    ad.mkdir()
    (ad / "adapter_model.safetensors").write_bytes(b"not the adapter")
    (ad / "adapter_config.json").write_text("{}")
    r = plan(tmp_path, W17_ADAPTER=str(ad))
    assert r.returncode == 2 and "differs from the expected" in r.stderr


def _registry():
    sermons = [
        {"id": "AAAAAAAAAAA", "split": "train", "seen_in": ["whisper_w16_mixed"]},
        {"id": "BBBBBBBBBBB", "split": "train", "seen_in": ["whisper_w17_mixed"]},
        {"id": "CCCCCCCCCCC", "split": "dev", "seen_in": ["whisper_deepgram_eval"]},
        {"id": "DDDDDDDDDDD", "split": "dev", "seen_in": []},
    ]
    corpora = {n: {"kind": "whisper"} for n in ("whisper_w16_mixed", "whisper_w17_mixed", "whisper_deepgram_eval")}
    data = {"sermons": sermons, "corpus_files": corpora}
    return sp.SermonRegistry(data=data, by_id={s["id"]: s for s in sermons})


def test_seen_split_counts_per_model_and_keeps_public_rows_as_no_sermon():
    rows = [
        {"id": f"x{i}", "group": g}
        for i, g in enumerate(["AAAAAAAAAAA", "BBBBBBBBBBB", "CCCCCCCCCCC", "DDDDDDDDDDD", "fleurs_1"])
    ]
    c = sr.classify(rows, _registry())
    assert (c["seen_w16"], c["seen_w17"], c["seen_either"], c["no_sermon"]) == (1, 2, 2, 1)
    assert c["unseen_ids"] == ["x2", "x3", "x4"]  # deepgram_eval is an eval set, not training
    assert c["seen_sermons"] == {"AAAAAAAAAAA": 1, "BBBBBBBBBBB": 1}


def test_identity_filter_and_cli(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text('{"id": "1", "hyp": "x"}\n{"id": "2", "hyp": "y"}\n')
    b.write_text('{"id": "1", "hyp": "x"}\n{"id": "2", "hyp": "z"}\n')
    r = sr.identity(a, b)
    assert r["identical"] == 1 and r["differing_ids"] == ["2"] and not r["identical_all"]
    assert sr.identity(a, a)["identical_all"]
    (tmp_path / "ids.txt").write_text("2\n")
    assert (
        sr.main(["filter", "--in", str(a), "--ids", str(tmp_path / "ids.txt"), "--out", str(tmp_path / "o.jsonl")]) == 0
    )
    assert json.loads((tmp_path / "o.jsonl").read_text())["id"] == "2"
