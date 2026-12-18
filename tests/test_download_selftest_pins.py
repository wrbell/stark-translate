"""The metric download script pins every Hugging Face repo to a locked revision. No network, no model."""

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "evals" / "gpu" / "download_and_selftest.sh"
MODELS = json.loads((ROOT / "models.lock.json").read_text())["models"]
METRICS = {k: v for k, v in json.loads((ROOT / "evals" / "metric_models.lock.json").read_text()).items() if "/" in k}


def locked_revision(repo):
    if repo in METRICS:
        return METRICS[repo]
    revs = {e["revision"] for e in MODELS.values() if e.get("repo_id") == repo}
    return revs.pop() if len(revs) == 1 else None


def downloaded_repos():
    block = SCRIPT.read_text().split("<<'PY'")[1].split("\nPY\n")[0]
    return re.findall(r'\("([\w.-]+(?:/[\w.-]+)?)", (?:None|TOK)\)', block)


def test_script_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], check=False).returncode == 0


def test_every_downloaded_repo_has_a_locked_revision():
    repos = downloaded_repos()
    assert len(repos) == 9
    for repo in repos:
        rev = locked_revision(repo)
        assert rev and re.fullmatch(r"[0-9a-f]{40}", rev), repo


def test_script_passes_the_locked_revision_to_snapshot_download():
    block = SCRIPT.read_text().split("<<'PY'")[1]
    assert "revision=" in block and "revision=None" not in block
    assert "metric_models.lock.json" in block and "models.lock.json" in block


def test_gguf_entries_record_file_sha256():
    for key in ("gemma-4-e4b-it-qat-q4_0-gguf", "gemma-4-e2b-it-qat-q4_0-gguf", "riva-translate-4b-instruct-v2"):
        shas = MODELS[key]["file_sha256"]
        assert shas and all(re.fullmatch(r"[0-9a-f]{64}", s) for s in shas.values()), key
    for key in ("gemma-4-e4b-it-qat-q4_0-gguf", "gemma-4-e2b-it-qat-q4_0-gguf"):
        assert set(MODELS[key]["file_sha256"]) == set(MODELS[key]["required_files"])
