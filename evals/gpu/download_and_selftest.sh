#!/usr/bin/env bash
# GPU job for the orchestrator. Run from the repo root.
#   bash evals/gpu/download_and_selftest.sh download   # CPU/disk only, safe anywhere
#   bash evals/gpu/download_and_selftest.sh selftest   # uses CUDA: orchestrator only
set -euo pipefail
source /mnt/e/code/stark-env.sh
VENV=/mnt/e/venvs/stark-eval
PY="$VENV/bin/python"
MODE="${1:-download}"

if [ ! -x "$PY" ]; then
    uv venv --python 3.12 "$VENV"
fi
# unbabel-comet pins protobuf<5. sentencepiece 0.2.3 needs protobuf>=5, so pin 0.2.0.
# comet still imports pkg_resources, which setuptools 81 removed.
uv pip install --python "$PY" -q sacrebleu jiwer scipy numpy pyyaml whisper-normalizer \
    unbabel-comet transformers 'sentencepiece==0.2.0' 'protobuf<5' 'setuptools<81' torch huggingface_hub

if [ "$MODE" = "download" ]; then
    cd "$(git rev-parse --show-toplevel)"
    "$PY" - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
# Every revision comes from a lock file: metric_models.lock.json, else models.lock.json.
METRIC = {k: v for k, v in json.loads(Path("evals/metric_models.lock.json").read_text()).items() if "/" in k}
MODELS = {e["repo_id"]: e["revision"] for e in
          json.loads(Path("models.lock.json").read_text())["models"].values() if e.get("repo_id")}
# MetricX needs only the mT5 tokenizer; a full mT5 snapshot is tens of GB.
TOK = ["*.json", "*.model", "*.txt"]
JOBS = [("Unbabel/wmt22-comet-da", None), ("Unbabel/XCOMET-XL", None),
        ("Unbabel/wmt23-cometkiwi-da-xl", None),
        ("google/metricx-24-hybrid-large-v2p6", None),
        ("google/metricx-24-hybrid-xl-v2p6-bfloat16", None),
        ("google/mt5-large", TOK), ("google/mt5-xl", TOK),
        ("xlm-roberta-large", TOK), ("facebook/xlm-roberta-xl", TOK)]
failed = []
for m, pat in JOBS:
    try:
        snapshot_download(m, revision=METRIC.get(m) or MODELS[m], allow_patterns=pat)
        print("OK", m, flush=True)
    except Exception as e:  # gated repos need an accepted licence and a token
        failed.append(m)
        print("FAIL", m, type(e).__name__, str(e)[:160], flush=True)
raise SystemExit(1 if failed else 0)
PY
    exit 0
fi

cd "$(git rev-parse --show-toplevel)"
PYTHONPATH=. "$PY" - <<'PY'
import sys, time, torch
from evals import metrics_mt

# A correct and a wrong translation of the same source. Every scorer must rank
# the correct one higher (MetricX is lower-is-better). Gated models report ERROR.
src = ["In the beginning was the Word."] * 10 + ["Grace and peace to you."] * 10
good = ["En el principio era el Verbo."] * 10 + ["Gracia y paz a ustedes."] * 10
bad = ["Al final no había palabra."] * 10 + ["Guerra y odio para ellos."] * 10
refs = [["En el principio era el Verbo."]] * 10 + [["Gracia y paz a ustedes."]] * 10
broken = []
for name in ["chrf", "bleu", "comet22", "xcomet-xl", "cometkiwi",
             "metricx-large-ref", "metricx-large-qe", "metricx-xl-ref", "metricx-xl-qe"]:
    try:
        sc = metrics_mt.build_scorer(name, "cuda")
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        g = sum(sc.score(src, good, refs)) / len(src)
        b = sum(sc.score(src, bad, refs)) / len(src)
        dt = time.time() - t
        ok = g < b if name.startswith("metricx") else g > b
        print(f"{'OK  ' if ok else 'BAD '}{name:18s} good={g:8.3f} bad={b:8.3f} time={dt:6.1f}s "
              f"vram_peak={torch.cuda.max_memory_allocated()/2**30:5.2f} GiB", flush=True)
        if not ok:
            broken.append(name)
        del sc
        torch.cuda.empty_cache()
    except Exception as e:  # a gated model is not downloaded
        broken.append(name)
        print(f"ERROR {name:18s} {type(e).__name__}: {str(e)[:160]}", flush=True)
sys.exit(1 if broken else 0)
PY
