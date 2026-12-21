"""The MT screen scripts use the dev v2 sermon set and the full term subset. Dry runs only: no GPU, no model."""

import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "scripts" / "cuda" / "gen_dev_v2_and_terms.sh"
RIVA = (ROOT / "scripts" / "cuda" / "run_riva_translate_screen.sh").read_text()
CHAIN = (ROOT / "scripts" / "cuda" / "overnight_sft_chain.sh").read_text()


def gen(tmp_path, **env):
    e = {**os.environ, "DRY": "1", "OUT": str(tmp_path / "run"), **env}
    return subprocess.run(["bash", str(GEN)], env=e, capture_output=True, text=True, check=False)


def test_gen_script_parses():
    assert subprocess.run(["bash", "-n", str(GEN)], check=False).returncode == 0


def test_gen_dry_run_lists_every_arm_with_dev_v2_and_full_terms(tmp_path):
    r = gen(tmp_path)
    assert r.returncode == 0, r.stderr
    for arm in ("control_e4b_q4km_b9022", "riva4b_q4km_us", "riva4b_q8_0_es", "e4b_sft_v3", "e2b_sft_v3"):
        assert arm in r.stdout
    assert r.stdout.count(" --serve ") == 5  # one llama-server per arm, one after the other
    assert "dev_v2.jsonl" in r.stdout and "terms_full.jsonl" in r.stdout
    assert "--smoke-terms" not in r.stdout and "--subset full" in r.stdout
    assert "STARK_MT_DEV_FILES=sermon_en_es=dev_v2.jsonl" in r.stdout
    assert not (tmp_path / "run").exists()  # a dry run writes nothing


def test_gen_refuses_an_existing_arm_dir(tmp_path):
    (tmp_path / "run" / "riva4b_q4km_us").mkdir(parents=True)
    r = gen(tmp_path, ARMS="riva4b_q4km_us", SCORE="0")
    assert r.returncode == 2 and "exists" in r.stderr


def test_gen_dev_set_is_overridable(tmp_path):
    r = gen(tmp_path, ARMS="e2b_sft_v3", SCORE="0", EN_ES_DEV="dev.jsonl")
    assert "dev_v2.jsonl" not in r.stdout and "mt_sermon_en_es/dev.jsonl" in r.stdout


def test_gen_rejects_an_unknown_arm(tmp_path):
    assert gen(tmp_path, ARMS="nope").returncode == 2


def test_old_screens_use_dev_v2_and_the_full_term_subset():
    for text in (RIVA, CHAIN):
        assert "dev_v2.jsonl" in text and "EN_ES_DEV" in text
        assert "--smoke-terms" not in text and "terms_smoke" not in text
        assert "--term-subset full" in text and "terms_full.jsonl" in text


NEW_ARMS = ("e4b_qat_v120", "e2b_qat_v120", "e4b_q4km_spike_v120", "e4b_q4km_imatrix_v120")


def test_gen_dry_run_knows_the_qat_spike_and_imatrix_arms(tmp_path):
    r = gen(tmp_path, ARMS=" ".join(NEW_ARMS), SCORE="0")
    assert r.returncode == 0, r.stderr
    assert r.stdout.count(" --serve ") == 4 and r.stdout.count("llama.cpp-v1.2.0") == 4
    assert "gemma-4-E4B_q4_0-it.gguf" in r.stdout and "gemma-4-e4b-it-q4km-imatrix.gguf" in r.stdout


def test_gen_adds_arms_to_an_existing_root_with_its_control(tmp_path):
    ctl = tmp_path / "run" / "control_e4b_q4km_b9022"
    ctl.mkdir(parents=True)
    r = gen(tmp_path, ARMS="e4b_qat_v120")  # SCORE=1, control neither in ARMS nor scored yet
    assert r.returncode == 2 and "control" in r.stderr
    (ctl / "meta.json").write_text("{}")
    r = gen(tmp_path, ARMS="e4b_qat_v120")
    assert r.returncode == 0, r.stderr
    assert r.stdout.count(" --serve ") == 1 and "--label control_e4b_q4km_b9022" not in r.stdout


def test_gen_scripture_set_is_opt_in(tmp_path):
    arms = {"ARMS": "e2b_sft_v3 riva4b_q4km_us", "SCORE": "0"}
    assert "scripture.jsonl" not in gen(tmp_path, **arms).stdout
    r = gen(tmp_path, SETS_EXTRA="scripture", **arms)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("mt_scripture/dev.jsonl") == 2 and r.stdout.count("scripture.jsonl") == 2
    assert r.stdout.count("--set") == 6 and r.stdout.count("--out") == 6  # three sets per arm, paired


def test_gen_es_en_set_is_opt_in_and_combines_with_scripture(tmp_path):
    arms = {"ARMS": "e2b_sft_v3 riva4b_q4km_us", "SCORE": "0"}
    assert "sermon_es_en.jsonl" not in gen(tmp_path, **arms).stdout
    r = gen(tmp_path, SETS_EXTRA="sermon_es_en", **arms)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("mt_sermon_es_en/dev.jsonl") == 2 and "scripture.jsonl" not in r.stdout
    r = gen(tmp_path, SETS_EXTRA="scripture sermon_es_en", **arms)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("--set") == 8  # four sets per arm


def test_gen_adds_es_en_to_an_arm_that_has_scripture(tmp_path):
    arm = tmp_path / "run" / "e2b_sft_v3"
    arm.mkdir(parents=True)
    for f in (
        "sermon_en_es.jsonl",
        "terms_full.jsonl",
        "scripture.jsonl",
        "server.log",
        "server_scripture.log",
        "meta.json",
    ):
        (arm / f).write_text("{}")
    r = gen(tmp_path, ARMS="e2b_sft_v3", SCORE="0", SETS_EXTRA="sermon_es_en")
    assert r.returncode == 0, r.stderr  # the scripture server log does not block a later extra set
    assert r.stdout.count(" --serve ") == 1 and "server_sermon_es_en.log" in r.stdout
    assert "scripture.jsonl" not in r.stdout


def test_gen_rejects_an_unknown_extra_set(tmp_path):
    assert gen(tmp_path, ARMS="e2b_sft_v3", SCORE="0", SETS_EXTRA="nope").returncode == 2


def test_gen_adds_scripture_to_an_existing_arm_dir(tmp_path):
    arm = tmp_path / "run" / "e2b_sft_v3"
    arm.mkdir(parents=True)
    for f in ("sermon_en_es.jsonl", "terms_full.jsonl", "meta.json"):
        (arm / f).write_text("{}")
    r = gen(tmp_path, ARMS="e2b_sft_v3", SCORE="0", SETS_EXTRA="scripture")
    assert r.returncode == 0, r.stderr
    assert r.stdout.count(" --serve ") == 1 and "scripture.jsonl" in r.stdout
    assert "sermon_en_es.jsonl" not in r.stdout and "terms_full.jsonl" not in r.stdout  # present: never regenerated
    assert gen(tmp_path, ARMS="e2b_sft_v3", SCORE="0").returncode == 2  # without the flag the dir is still refused


def test_gen_skips_an_arm_that_already_has_every_set(tmp_path):
    arm = tmp_path / "run" / "e2b_sft_v3"
    arm.mkdir(parents=True)
    for f in ("sermon_en_es.jsonl", "terms_full.jsonl", "scripture.jsonl"):
        (arm / f).write_text("{}")
    r = gen(tmp_path, ARMS="e2b_sft_v3", SCORE="0", SETS_EXTRA="scripture")
    assert r.returncode == 0 and " --serve " not in r.stdout and "nothing to generate" in r.stdout


LOCK = json.loads((ROOT / "models.lock.json").read_text())["models"]
EVAL_ONLY = {
    "xlm-roberta-xl": "facebook/xlm-roberta-xl",
    "gemma-4-e4b-it-qat-q4_0-gguf": "google/gemma-4-E4B-it-qat-q4_0-gguf",
    "gemma-4-e2b-it-qat-q4_0-gguf": "google/gemma-4-E2B-it-qat-q4_0-gguf",
}


def test_eval_only_models_are_pinned_in_the_lock():
    for key, repo in EVAL_ONLY.items():
        e = LOCK[key]
        assert e["repo_id"] == repo and len(e["revision"]) == 40
        assert e["screen_only"] is True and e["required_for"] == []


def test_gen_script_qat_paths_use_the_locked_revisions():
    text = GEN.read_text()
    for key in ("gemma-4-e4b-it-qat-q4_0-gguf", "gemma-4-e2b-it-qat-q4_0-gguf"):
        assert f"snapshots/{LOCK[key]['revision']}/" in text


def test_gen_src_field_reaches_only_the_sermon_set(tmp_path):
    arms = {"ARMS": "e2b_sft_v3 riva4b_q4km_us", "SCORE": "0", "SETS_EXTRA": "scripture"}
    assert "--src-field" not in gen(tmp_path, **arms).stdout
    r = gen(tmp_path, SRC_FIELD="src_asr", **arms)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("--src-field") == 2  # one per arm, none for terms or scripture
    assert r.stdout.count("mt_sermon_en_es/dev_v2.jsonl=src_asr") == 2


def test_gen_skip_terms_drops_the_term_set_and_its_report(tmp_path):
    """A cascade run changes only the sermon source; SKIP_TERMS=1 does not regenerate terms_full (Carbon 0657 F2)."""
    arms = {"ARMS": "control_e4b_q4km_b9022 e2b_sft_v3"}
    assert "terms_full" in gen(tmp_path, **arms).stdout
    r = gen(tmp_path, SKIP_TERMS="1", **arms)
    assert r.returncode == 0, r.stderr
    assert "terms_full" not in r.stdout
    assert r.stdout.count("sermon_en_es.jsonl") == 2


def test_gen_knows_the_b10883_product_control(tmp_path):
    # start_server.sh pins b10883; the dev_v2 control ran on b9022, so the product build needs its own arm
    r = gen(tmp_path, ARMS="control_e4b_q4km_b10883", SCORE="0")
    assert r.returncode == 0, r.stderr
    assert r.stdout.count(" --serve ") == 1 and "llama.cpp-b10883/build/bin/llama-server" in r.stdout
    assert "gemma-4-e4b-it-q4km.gguf" in r.stdout and "--label control_e4b_q4km_b10883" in r.stdout


def test_gen_knows_the_v4a_arm_on_the_product_build(tmp_path):
    r = gen(tmp_path, ARMS="control_e4b_q4km_b10883 e4b_sft_v4a", SCORE="0", CONTROL="control_e4b_q4km_b10883")
    assert r.returncode == 0, r.stderr
    assert r.stdout.count(" --serve ") == 2 and "--label e4b_sft_v4a" in r.stdout
    assert "20261222_e4b_sft_v4a/model-q4_k_m.gguf" in r.stdout
    assert r.stdout.count("llama.cpp-b10883/build/bin/llama-server") == 2
    r = gen(tmp_path, ARMS="e4b_sft_v4a", SCORE="0", CONTROL="e4b_sft_v4a", SFT_V4A_GGUF="/elsewhere/v4a.gguf")
    assert "/elsewhere/v4a.gguf" in r.stdout


SCREEN = ROOT / "scripts" / "cuda" / "screen_opus_mt_tc_big.sh"


def test_tc_big_screen_pins_match_the_lock_and_uses_the_dev_v2_sets():
    text = SCREEN.read_text()
    entry = json.loads((ROOT / "models.lock.json").read_text())["models"]["marian-tcbig-en-es"]
    assert entry["repo_id"] == "Helsinki-NLP/opus-mt-tc-big-en-es" and entry["required_for"] == []
    assert f'REV="{entry["revision"]}"' in text and f'REPO_ID="{entry["repo_id"]}"' in text
    assert 'QUANT="int8_float16"' in text  # the base preview's quantization
    for token in ("marian_ct2_base", "marian_ct2_tcbig", "sermon_en_es.jsonl", "terms_full.jsonl", "scripture.jsonl"):
        assert token in text
    assert "mt_sermon_en_es/$EN_ES_DEV" in text and "mt_scripture/dev.jsonl" in text
    assert "/mnt/e/code/stark-translate/adapters/marian_ct2" in text
    assert "llama-server" not in text  # the queue runner pgreps for it
    assert "--release" not in text and "--include-test" not in text


def test_tc_big_screen_parses_and_is_shellcheck_clean():
    assert subprocess.run(["bash", "-n", str(SCREEN)], check=False).returncode == 0
    if shutil.which("shellcheck"):
        assert subprocess.run(["shellcheck", "-e", "SC1091", str(SCREEN)], check=False).returncode == 0
