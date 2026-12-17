#!/usr/bin/env bash
# Riva-Translate-4B-Instruct-v2 MT screen. GPU job: the orchestrator runs it, with no other GPU job active.
#
# NOT YET EXECUTED ON HARDWARE. For each arm, this script
#   1. starts llama-server on the GGUF (start_server.sh flags, -c 1024), one request at a time, greedy;
#   2. translates the sets mt_sermon_en_es ($EN_ES_DEV, default dev_v2.jsonl), mt_scripture and mt_sermon_es_en
#      (dev.jsonl) and every non-test term item ($TERMS: the full subset; the test split is never read);
#   3. scores each set with `python -m evals.run --tier screen --device cuda` against the control
#      outputs, and scores the term items against the control with --terms-system/--terms-control
#      --term-subset full. The en-es set and the terms need a control made on the same sets
#      (CONTROL_V2, from scripts/cuda/gen_dev_v2_and_terms.sh); scripture and es-en use CONTROL.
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
#   CONTROL_V2       control for dev v2 and the full terms (default $STARK_EVAL_DATA/runs/dev_v2_20261217/control_e4b_q4km_b9022)
#   EN_ES_DEV        sermon en-es set file (default dev_v2.jsonl; dev.jsonl for the old 269 segments)
#   TERMS            term items          (default $STARK_EVAL_DATA/terms/terms_v1.1.jsonl)
#   OUT              output root         (default $STARK_EVAL_DATA/runs/riva_translate_<date>)
#   GGUF_DIR         GGUF directory      (default /mnt/e/models/riva-translate-4b-v2)
#   LLAMA            llama.cpp build bin (default /mnt/e/build/llama.cpp-v1.2.0/build/bin)
#   VENV_ROOT        venv directory      (default /mnt/e/venvs; uses stark-eval)
#   PORT             server port         (default 8091)
# Expected: peak VRAM about 3.5 GB (Q4_K_M) or 5.5 GB (Q8_0) above idle; about 6 to 10 min per arm to
# translate (about 3300 items at about 0.5 s) plus scoring (COMET and MetricX load one at a time).
# Output: $OUT/<arm>/{sermon_en_es,scripture,sermon_es_en,terms_full}.jsonl, meta.json and scores/.

set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh

DATA="${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}"
CONTROL="${CONTROL:-$DATA/runs/rebaseline_20261216/control_e4b_q4km_b9022}"
CONTROL_V2="${CONTROL_V2:-$DATA/runs/dev_v2_20261217/control_e4b_q4km_b9022}"
EN_ES_DEV="${EN_ES_DEV:-dev_v2.jsonl}"
TERMS="${TERMS:-$DATA/terms/terms_v1.1.jsonl}"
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

for f in "$DATA/mt_sermon_en_es/$EN_ES_DEV" "$DATA/mt_scripture/dev.jsonl" "$DATA/mt_sermon_es_en/dev.jsonl" \
         "$TERMS" "$CONTROL/scripture.jsonl" "$CONTROL_V2/sermon_en_es.jsonl" "$CONTROL_V2/terms_full.jsonl" \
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
        --es-variant "$variant" --label "$arm" "${limit[@]}" \
        --set "$DATA/mt_sermon_en_es/$EN_ES_DEV" --out "$d/sermon_en_es.jsonl" \
        --set "$DATA/mt_scripture/dev.jsonl" --out "$d/scripture.jsonl" \
        --set "$DATA/mt_sermon_es_en/dev.jsonl" --out "$d/sermon_es_en.jsonl" \
        --set "$TERMS" --out "$d/terms_full.jsonl" 2>&1 | tee "$d/gen.log"
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "FAIL generation for $arm"; status=1; continue; }
    nvidia-smi --query-gpu=memory.used --format=csv,noheader   # must fall back before the next job
    [ "$SCORE" = 1 ] || continue
    for s in sermon_en_es:mt_sermon_en_es scripture:mt_scripture sermon_es_en:mt_sermon_es_en; do
        name="${s%%:*}"; dir="${s##*:}"
        extra=(); devf=dev.jsonl; ctl="$CONTROL"
        if [ "$name" = sermon_en_es ]; then   # the term check runs once, with the first set
            devf="$EN_ES_DEV"; ctl="$CONTROL_V2"
            extra=(--terms-system "$d/terms_full.jsonl" --terms-control "$CONTROL_V2/terms_full.jsonl"
                   --terms-items "$TERMS" --term-subset full)
        fi
        "$PY" -m evals.run --tier screen --task mt --device cuda --set "$DATA/$dir/$devf" \
            --system "$d/$name.jsonl" --control "$ctl/$name.jsonl" --out "$d/scores/$name" "${extra[@]}" \
            || { echo "FAIL scoring $arm on $name"; status=1; }
    done
done
echo "outputs: $OUT"
exit "$status"
