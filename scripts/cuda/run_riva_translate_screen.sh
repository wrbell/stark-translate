#!/usr/bin/env bash
# Riva-Translate-4B-Instruct-v2 MT screen. GPU job: the orchestrator runs it, with no other GPU job active.
#
# NOT YET EXECUTED ON HARDWARE. For each arm, this script
#   1. starts llama-server on the GGUF (start_server.sh flags, -c 1024), one request at a time, greedy;
#   2. translates the dev sets mt_sermon_en_es, mt_scripture, mt_sermon_es_en and the smoke term items
#      ($STARK_EVAL_DATA/terms/terms.jsonl; dev rows only: the test split is never read);
#   3. scores each set with `python -m evals.run --tier screen --device cuda` against the control
#      outputs, and scores the term items against the control with --terms-system/--terms-control.
# Default arms (GGUF quantization : Spanish tag): q4km:es q4km:us q8_0:es
#   es = the card's European Spanish tag (en-es, es-en). us = Latin American tag (en-es-us, es-us-en).
#
# Usage:
#   scripts/cuda/run_riva_translate_screen.sh
#   ARMS="q4km:us" scripts/cuda/run_riva_translate_screen.sh
#   SCORE=0 scripts/cuda/run_riva_translate_screen.sh      # generate only
#   LIMIT=20 SCORE=0 ...                                    # quick test: 20 items per set (do not score)
#
# Settings (environment):
#   STARK_EVAL_DATA  Eval v2 data root   (default /mnt/e/data/eval_v2)
#   CONTROL          control outputs     (default $STARK_EVAL_DATA/runs/rebaseline_20261216/control_e4b_q4km_b9022)
#   OUT              output root         (default $STARK_EVAL_DATA/runs/riva_translate_<date>)
#   GGUF_DIR         GGUF directory      (default /mnt/e/models/riva-translate-4b-v2)
#   LLAMA            llama.cpp build bin (default /mnt/e/build/llama.cpp-v1.2.0/build/bin)
#   VENV_ROOT        venv directory      (default /mnt/e/venvs; uses stark-eval)
#   PORT             server port         (default 8091)
# Expected: peak VRAM about 3.5 GB (Q4_K_M) or 5.5 GB (Q8_0) above idle; about 6 to 10 min per arm to
# translate (about 600 segments at about 0.5 s) plus scoring (COMET and MetricX load one at a time).
# Output: $OUT/<arm>/{sermon_en_es,scripture,sermon_es_en,terms_smoke}.jsonl, meta.json and scores/.

set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh

DATA="${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}"
CONTROL="${CONTROL:-$DATA/runs/rebaseline_20261216/control_e4b_q4km_b9022}"
OUT="${OUT:-$DATA/runs/riva_translate_$(date +%Y%m%d)}"
GGUF_DIR="${GGUF_DIR:-/mnt/e/models/riva-translate-4b-v2}"
LLAMA="${LLAMA:-/mnt/e/build/llama.cpp-v1.2.0/build/bin}"
VENV_ROOT="${VENV_ROOT:-/mnt/e/venvs}"
PY="${EVAL_PY:-$VENV_ROOT/stark-eval/bin/python}"
ARMS="${ARMS:-q4km:es q4km:us q8_0:es}"
PORT="${PORT:-8091}"
SCORE="${SCORE:-1}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1   # pinned snapshots only; no live downloads

for f in "$DATA/mt_sermon_en_es/dev.jsonl" "$DATA/mt_scripture/dev.jsonl" "$DATA/mt_sermon_es_en/dev.jsonl" \
         "$DATA/terms/terms.jsonl" "$CONTROL/sermon_en_es.jsonl" "$CONTROL/terms_smoke.jsonl" \
         "$LLAMA/llama-server" "$PY"; do
    [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }
done
mkdir -p "$OUT"
status=0
for arm_spec in $ARMS; do
    quant="${arm_spec%%:*}"; variant="${arm_spec##*:}"
    case "$quant" in q4km) file="riva-translate-4b-v2-Q4_K_M.gguf" ;; q8_0) file="riva-translate-4b-v2-Q8_0.gguf" ;;
        *) echo "unknown quantization $quant" >&2; status=1; continue ;; esac
    model="$GGUF_DIR/$file"
    [ -f "$model" ] || { echo "SKIP $arm_spec: $model is missing"; status=1; continue; }
    arm="riva4b_${quant}_${variant}"
    d="$OUT/$arm"
    mkdir -p "$d"
    echo "=== $arm ($(date +%H:%M:%S))"
    limit=(); [ -n "${LIMIT:-}" ] && limit=(--limit "$LIMIT")
    STARK_SERVER_LOG="$d/server.log" "$PY" -m evals.mt_candidates.riva_translate \
        --serve --server-bin "$LLAMA/llama-server" --model "$model" --port "$PORT" \
        --es-variant "$variant" --label "$arm" --smoke-terms "${limit[@]}" \
        --set "$DATA/mt_sermon_en_es/dev.jsonl" --out "$d/sermon_en_es.jsonl" \
        --set "$DATA/mt_scripture/dev.jsonl" --out "$d/scripture.jsonl" \
        --set "$DATA/mt_sermon_es_en/dev.jsonl" --out "$d/sermon_es_en.jsonl" \
        --set "$DATA/terms/terms.jsonl" --out "$d/terms_smoke.jsonl" 2>&1 | tee "$d/gen.log"
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "FAIL generation for $arm"; status=1; continue; }
    nvidia-smi --query-gpu=memory.used --format=csv,noheader   # must fall back before the next job
    [ "$SCORE" = 1 ] || continue
    for s in sermon_en_es:mt_sermon_en_es scripture:mt_scripture sermon_es_en:mt_sermon_es_en; do
        name="${s%%:*}"; dir="${s##*:}"
        extra=()
        if [ "$name" = sermon_en_es ]; then   # the term check runs once, with the first set
            extra=(--terms-system "$d/terms_smoke.jsonl" --terms-control "$CONTROL/terms_smoke.jsonl"
                   --terms-items "$DATA/terms/terms.jsonl" --term-subset smoke)
        fi
        "$PY" -m evals.run --tier screen --task mt --device cuda --set "$DATA/$dir/dev.jsonl" \
            --system "$d/$name.jsonl" --control "$CONTROL/$name.jsonl" --out "$d/scores/$name" "${extra[@]}" \
            || { echo "FAIL scoring $arm on $name"; status=1; }
    done
done
echo "outputs: $OUT"
exit "$status"
