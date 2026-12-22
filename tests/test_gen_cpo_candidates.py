"""CPO candidate planning: exclusion, strata, dedupe and the queue script in DRY mode. No model, no server."""

import json
import os
import subprocess
from pathlib import Path

from evals import terms
from training import gen_cpo_candidates as g

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "cuda" / "gen_cpo_candidates.sh"

TEMPLATE = "Could someone please unlock the side door of the church early tomorrow so the delivery driver can bring in the chairs?"
MT_SEG = "We remember that the apostle tells us that Christ also hath once suffered for sin, the just for the unjust."
GOOD = {
    "sacrament": "Brethren, we gather each week for the breaking of bread to remember the Lord together.",
    "james": "Then James stood up in the meeting and spoke to all the brothers who had come.",
    "other": "We came together for prayer on Thursday evening and again on Saturday before the meeting.",
}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fixtures(tmp):
    pool = [{"en": t, "es": "x", "direction": "en2es", "segment_id": f"s{i}"} for i, t in enumerate(GOOD.values())]
    pool += [
        {"en": TEMPLATE.replace("church", "church building") + " Amen", "direction": "en2es", "segment_id": "tpl"},
        {"en": MT_SEG + " Prayer.", "direction": "en2es", "segment_id": "mt"},
        {"en": GOOD["other"].upper(), "direction": "en2es", "segment_id": "dupe"},  # same normalized text
        {"en": "A sentence with no flagged term at all in this one.", "direction": "en2es", "segment_id": "none"},
        {"en": "Brethren, the covenant of grace stands.", "direction": "es2en", "segment_id": "es"},
    ]
    write(tmp / "pool.jsonl", pool)
    write(tmp / "terms.jsonl", [{"src": TEMPLATE, "doc": None, "id": "t1"}])
    write(tmp / "data" / "mt_sermon_en_es" / "dev.jsonl", [{"id": "a", "src": MT_SEG}])
    return tmp / "pool.jsonl", tmp / "terms.jsonl", tmp / "data"


def test_plan_drops_eval_overlap_and_assigns_strata(tmp_path):
    pool, terms_path, mt = fixtures(tmp_path)
    src, rep = g.plan(g.iter_jsonl(pool), terms_path, mt, terms.load_table())
    texts = {s["src"]: s for s in src}
    assert not any("delivery driver" in t or "once suffered" in t for t in texts)  # template and MT segment out
    assert rep["dropped_eval_overlap"] == 2
    assert {s["stratum"] for s in src} == {"sacrament", "james", "other"}
    assert texts[GOOD["sacrament"]]["terms"] == ["breaking of bread"]
    assert len(src) == 3  # the duplicate, the unflagged row and the es2en row are out


def test_plan_applies_the_decontam_check(tmp_path):
    pool, terms_path, mt = fixtures(tmp_path)
    src, rep = g.plan(g.iter_jsonl(pool), terms_path, mt, terms.load_table(), leak=lambda r: r["segment_id"] == "s0")
    assert rep["dropped_decontam"] == 1 and all(s["id"] != "s0" for s in src)


def test_plan_quota_and_seed_are_stable(tmp_path):
    pool, terms_path, mt = fixtures(tmp_path)
    q = {**g.QUOTAS, "other": 0}
    a, _ = g.plan(g.iter_jsonl(pool), terms_path, mt, terms.load_table(), quotas=q)
    b, _ = g.plan(g.iter_jsonl(pool), terms_path, mt, terms.load_table(), quotas=q)
    assert a == b and "other" not in {s["stratum"] for s in a}


def test_candidate_row_dedupes_samples():
    src = {"id": "x", "src": "s", "stratum": "other", "terms": ["prayer"]}
    row = g.candidate_row(src, "uno", ["uno", "dos", "dos", "", "tres"], 7, {"model_sha256": "abc"})
    assert row["samples"] == ["uno", "dos", "tres"] and row["n_unique_samples"] == 3
    assert row["n_samples_requested"] == 5 and row["n_samples_equal_greedy"] == 1 and row["seed"] == 7


def dry(tmp, **env):
    pool, terms_path, mt = fixtures(tmp)
    e = {
        **os.environ,
        "DRY": "1",
        "OUT": str(tmp / "out"),
        "POOL": str(pool),
        "TERMS": str(terms_path),
        "MT_DIR": str(mt),
    }
    e.update(env)
    return subprocess.run(["bash", str(SCRIPT)], env=e, capture_output=True, text=True, check=False)


def test_script_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], check=False).returncode == 0


def test_script_dry_run_plans_writes_nothing_and_hides_the_server_name(tmp_path):
    r = dry(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "sources 3;" in r.stdout and "estimated GPU time" in r.stdout
    assert "training.gen_cpo_candidates generate" in r.stdout and "--samples 4 --temperature 0.8" in r.stdout
    assert not (tmp_path / "out").exists()
    cmd_lines = [x for x in r.stdout.splitlines() if x.startswith("    $")]
    assert cmd_lines and not any("llama-server" in x for x in cmd_lines)
    code = [x for x in SCRIPT.read_text().splitlines() if not x.lstrip().startswith("#")]
    assert not any("llama-server" in x for x in code)  # the literal is split in the script


def test_script_limit_lowers_the_estimate_and_refuses_an_existing_out(tmp_path):
    assert "sources 2;" in dry(tmp_path, LIMIT="2").stdout
    (tmp_path / "out").mkdir()
    r = dry(tmp_path)
    assert r.returncode == 2 and "refusing to overwrite" in r.stderr
