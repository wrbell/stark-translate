#!/usr/bin/env bash
# Generate candidate translations for a future CPO preference set. Data preparation: no training, no score, no claim.
# GPU job: the orchestrator runs it through the queue, with no other GPU job active. Not run on hardware yet.
#
# Source pool: training-split sermon sentences (sermon_pairs_train_v3, the v4a corpus) in the classes the term suite
# flags, minus anything that overlaps the term suite or a dev/test MT segment (training/gen_cpo_candidates.py).
# Per source: 1 greedy output and SAMPLES (4) samples at TEMP (0.8) from the SFT v4a GGUF, seeded (SEED).
# Output: $OUT/sources.jsonl (plan) and $OUT/candidates.jsonl (+ .meta.json). The judges label chosen/rejected later.
#
# Usage:  DRY=1 scripts/cuda/gen_cpo_candidates.sh    plan on the CPU, print the commands and the GPU time, write nothing
#         LIMIT=20 scripts/cuda/gen_cpo_candidates.sh smoke: 20 sources, to a new OUT
#         scripts/cuda/gen_cpo_candidates.sh          full run
# Settings: RUN_DATE, OUT (new dir; an existing dir is refused), MODEL, STARK_LLAMA_BIN (server binary, passed by
#   environment, never in argv: the queue runner pgreps for the server name), POOL, TERMS, MT_DIR, SAMPLES, TEMP,
#   SEED, PORT, LIMIT, GEN_PY, SEC_PER_REQUEST (estimate, default 0.65 from the v4a dev_v2 run meta, p50 0.61 s).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck source=/dev/null
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh

DRY="${DRY:-0}"
OUT="${OUT:-/mnt/d/Data/cpo_candidates/${RUN_DATE:-$(date +%Y%m%d)}}"
MODEL="${MODEL:-/mnt/d/Data/sft_runs/20261221_e4b_sft_v4a/model-q4_k_m.gguf}"
POOL="${POOL:-/mnt/e/data/sft_v3_dev2b/sermon_pairs_train_v3.jsonl}"
DATA="${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}"
TERMS="${TERMS:-$DATA/terms/terms_v1.1.jsonl}"
MT_DIR="${MT_DIR:-$DATA}"
SAMPLES="${SAMPLES:-4}"; TEMP="${TEMP:-0.8}"; SEED="${SEED:-20261222}"; PORT="${PORT:-8095}"
SEC_PER_REQUEST="${SEC_PER_REQUEST:-0.65}"
GEN_PY="${GEN_PY:-${STARK_DEV_VENV:-/mnt/e/venvs/stark-dev312}/bin/python}"
# the binary path goes through the environment, split so that no command line holds the server name
STARK_LLAMA_BIN="${STARK_LLAMA_BIN:-/mnt/e/build/llama.cpp-b10883/build/bin/llama-ser""ver}"; export STARK_LLAMA_BIN
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1

die() { echo "$*" >&2; exit 2; }
run() { if [ "$DRY" = 1 ]; then printf '    $'; printf ' %q' "$@"; printf '\n'; else "$@"; fi; }

# Preflight: every check runs before any GPU work.
[ -e "$OUT" ] && die "refusing to overwrite: $OUT exists; set OUT to a new dir"
for f in "$POOL" "$TERMS"; do [ -e "$f" ] || die "missing $f"; done
[ -d "$MT_DIR" ] || die "missing $MT_DIR"
[ -e "$GEN_PY" ] || die "missing $GEN_PY"
if [ "$DRY" != 1 ]; then
    for f in "$MODEL" "$STARK_LLAMA_BIN"; do [ -e "$f" ] || die "missing $f"; done
    [ -z "$(pgrep -x llama-ser""ver || true)" ] || die "a llama server is running"
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ] || die "GPU not idle"
fi

# Plan on the CPU. A dry run prints the counts and writes nothing; otherwise it writes $OUT/sources.jsonl.
plan=("$GEN_PY" -m training.gen_cpo_candidates plan --pool "$POOL" --terms "$TERMS" --mt-dir "$MT_DIR" --seed "$SEED")
if [ "$DRY" = 1 ]; then
    n=$("${plan[@]}" | tee /dev/stderr | "$GEN_PY" -c 'import json,sys; print(json.load(sys.stdin)["total"])')
else
    mkdir -p "$OUT"
    n=$("${plan[@]}" --out "$OUT/sources.jsonl" | tee "$OUT/plan.json" | "$GEN_PY" -c 'import json,sys; print(json.load(sys.stdin)["total"])')
fi
[ -z "${LIMIT:-}" ] || [ "$LIMIT" -ge "$n" ] || n="$LIMIT"
est=$("$GEN_PY" -c "print(round($n * (1 + $SAMPLES) * $SEC_PER_REQUEST / 60 + 2))")
echo "sources $n; requests $((n * (1 + SAMPLES))); estimated GPU time ${est} min (server load included)"

limit=(); [ -z "${LIMIT:-}" ] || limit=(--limit "$LIMIT")
run "$GEN_PY" -m training.gen_cpo_candidates generate --sources "$OUT/sources.jsonl" --model "$MODEL" \
    --out "$OUT/candidates.jsonl" --samples "$SAMPLES" --temperature "$TEMP" --seed "$SEED" --port "$PORT" "${limit[@]}"
echo "outputs: $OUT"
