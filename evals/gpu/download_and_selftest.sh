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
uv pip install --python "$PY" -q sacrebleu jiwer scipy numpy pyyaml whisper-normalizer \
    unbabel-comet transformers sentencepiece protobuf torch huggingface_hub

if [ "$MODE" = "download" ]; then
    "$PY" - <<'PY'
from huggingface_hub import snapshot_download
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
        snapshot_download(m, allow_patterns=pat)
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
import time, torch
from evals import metrics_mt

src = ["In the beginning was the Word."] * 10 + ["Grace and peace to you."] * 10
hyp = ["Al principio era el Verbo."] * 10 + ["Gracia y paz a vosotros."] * 10
refs = [["En el principio era el Verbo."]] * 10 + [["Gracia y paz a ustedes."]] * 10
for name in ["chrf", "bleu", "comet22", "xcomet-xl", "cometkiwi",
             "metricx-large-ref", "metricx-large-qe", "metricx-xl-ref", "metricx-xl-qe"]:
    sc = metrics_mt.build_scorer(name, "cuda")
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    vals = sc.score(src, hyp, refs)
    dt = time.time() - t
    print(f"{name:20s} mean={sum(vals)/len(vals):8.3f} n={len(vals)} "
          f"time={dt:6.1f}s vram_peak={torch.cuda.max_memory_allocated()/2**30:5.2f} GiB", flush=True)
    del sc
    torch.cuda.empty_cache()
PY
