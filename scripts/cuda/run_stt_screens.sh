#!/usr/bin/env bash
# STT candidate screens (Phase 2). GPU job: the orchestrator runs it, with no other GPU job active.
#
# NOT YET EXECUTED ON HARDWARE. Runs one model at a time, in sequence:
#   control   w16-ct2   (W16 CTranslate2 Whisper turbo, the CUDA STT default; venv stark-cuda312)
#   candidates nemotron-3.5, cohere, cohere-nano, granite-2b, granite-nar   (venv stark-hfasr)
#              parakeet-v3, canary-v2                                      (venv stark-nemo)
# Each candidate runs on one EN set and one or more ES sets. Nemotron also runs the
# simulated live stream at 80, 320, 560 and 1120 ms chunks (stability, flicker, final latency).
#
# Usage:
#   scripts/cuda/run_stt_screens.sh                 # all candidates
#   CANDIDATES="w16-ct2 cohere-nano" scripts/cuda/run_stt_screens.sh
#   STRIDE=10 scripts/cuda/run_stt_screens.sh       # smaller subset (every 10th row)
#   SCORE=1 scripts/cuda/run_stt_screens.sh         # also score each candidate against the control
#                                                   # (python: $EVAL_PY, default $VENV_ROOT/stark-eval/bin/python)
#
# Settings (environment):
#   STARK_EVAL_DATA  Eval v2 data root                   (default /mnt/e/data/eval_v2)
#   EN_SET           English set                         (default $STARK_EVAL_DATA/stt_en/test/test_chunks.jsonl)
#   ES_SETS          Spanish sets, space separated       (default $STARK_EVAL_DATA/stt_es/common_voice_test.jsonl)
#                    fleurs_test.jsonl repeats ids (908 rows, 348 ids); the runner stops on it.
#   STRIDE           take every Nth row                  (default 5; 2706 EN chunks -> 542)
#   OUT              output root                         (default /mnt/e/data/stt_screen/<date>)
#   BATCH            batch size for the accuracy pass    (default 8; use 1 for clean latency)
#   VENV_ROOT        venv directory                      (default /mnt/e/venvs)
#
# Needs the venvs from scripts/cuda/make_stt_screen_venvs.sh, plus stark-cuda312 for the control.

set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh

DATA="${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}"
EN_SET="${EN_SET:-$DATA/stt_en/test/test_chunks.jsonl}"
ES_SETS="${ES_SETS:-$DATA/stt_es/common_voice_test.jsonl}"
STRIDE="${STRIDE:-5}"
BATCH="${BATCH:-8}"
VENV_ROOT="${VENV_ROOT:-/mnt/e/venvs}"
OUT="${OUT:-/mnt/e/data/stt_screen/$(date +%Y%m%d)}"
CANDIDATES="${CANDIDATES:-w16-ct2 nemotron-3.5 cohere cohere-nano granite-2b granite-nar parakeet-v3 canary-v2}"
SCORE="${SCORE:-0}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1   # pinned snapshots only; no live downloads

venv_for() {
    case "$1" in
        w16-ct2) echo stark-cuda312 ;;
        parakeet-v3|canary-v2) echo stark-nemo ;;
        *) echo stark-hfasr ;;
    esac
}

mkdir -p "$OUT"
status=0
for cand in $CANDIDATES; do
    py="$VENV_ROOT/$(venv_for "$cand")/bin/python"
    [ -x "$py" ] || { echo "SKIP $cand: $py is missing"; status=1; continue; }
    for set in "$EN_SET" $ES_SETS; do
        [ -f "$set" ] || { echo "SKIP $cand: set $set is missing"; status=1; continue; }
        name="$(basename "$(dirname "$set")")_$(basename "$set" .jsonl)"
        extra=()
        if [ "$cand" = "nemotron-3.5" ]; then
            extra=(--stream-ms 80 320 560 1120 --stream-limit 40)
        fi
        echo "=== $cand on $name ($(date +%H:%M:%S))"
        "$py" -m evals.run_stt_screen --candidate "$cand" --set "$set" --name "$name" \
            --out "$OUT/$cand" --device cuda --batch-size "$BATCH" --stride "$STRIDE" "${extra[@]}" \
            || { echo "FAIL $cand on $name"; status=1; }
        nvidia-smi --query-gpu=memory.used --format=csv,noheader   # must fall back before the next model
    done
done

if [ "$SCORE" = "1" ]; then
    DEV="${EVAL_PY:-$VENV_ROOT/stark-eval/bin/python}"   # needs whisper-normalizer
    for dir in "$OUT"/*/; do
        cand="$(basename "$dir")"
        [ "$cand" = "w16-ct2" ] && continue
        for sysf in "$dir"/*__*.jsonl; do
            case "$sysf" in *.clips.jsonl|*.set.jsonl|*.events.jsonl) continue ;; esac
            tag="$(basename "$sysf" .jsonl)"          # <cand>__<set>
            case "$tag" in *@*) continue ;; esac      # stream runs: a subset; score with evals.metrics_stream
            setname="${tag#*__}"
            ctl="$OUT/w16-ct2/w16-ct2__${setname}.jsonl"
            [ -f "$ctl" ] || continue
            "$DEV" -m evals.run --tier screen --task stt --set "$OUT/w16-ct2/w16-ct2__${setname}.set.jsonl" \
                --system "$sysf" --control "$ctl" --out "$OUT/scores/$tag" || true
        done
    done
fi
echo "outputs: $OUT"
exit "$status"
