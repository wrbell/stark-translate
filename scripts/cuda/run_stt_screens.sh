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
#   ONLY="nemotron-3.5 parakeet-v3 canary-v2" scripts/cuda/run_stt_screens.sh   # run only these (space separated)
#   DRY=1 scripts/cuda/run_stt_screens.sh           # print the commands; run nothing
#   STRIDE=10 scripts/cuda/run_stt_screens.sh       # smoke run only (every 10th row); warns, not a screen result
#   SCORE=1 scripts/cuda/run_stt_screens.sh         # also score each candidate against the control
#                                                   # (python: $EVAL_PY, default $VENV_ROOT/stark-eval/bin/python)
#
# Settings (environment):
#   STARK_EVAL_DATA  Eval v2 data root                   (default /mnt/e/data/eval_v2)
#   EN_SET           English set                         (default $STARK_EVAL_DATA/stt_en/dev_fresh/dev.jsonl)
#   ES_SETS          Spanish sets, space separated       (default fleurs_dev.jsonl and common_voice_dev.jsonl)
#                    Screens use dev sets only (docs/evaluation/eval_v2/DESIGN.md). The E1 dev
#                    sermons are in the Whisper training data, so the EN dev set is the clean
#                    post-2026-03-29 half (fresh_2026h2). Test sets run only at release.
#   STRIDE           take every Nth row                  (default 1 = the full dev set; above 1 is a smoke run)
#   LATENCY_N        clips in the batch-1 latency pass   (default 100, seeded; the same clips for every candidate)
#   OUT              output root                         (default /mnt/e/data/stt_screen/<date>)
#   CONTROL_DIR      folder with the w16-ct2 control outputs (default $OUT/w16-ct2). Set it when you rerun a
#                    subset (ONLY=...) or after midnight, when the dated $OUT has no control.
#   BATCH            batch size for the accuracy pass    (default 8; quality only. Latency is always measured at batch 1)
#   VENV_ROOT        venv directory                      (default /mnt/e/venvs)
#   NVIDIA_SMI       the nvidia-smi command              (default nvidia-smi; tests set a stub)
#
# Needs the venvs from scripts/cuda/make_stt_screen_venvs.sh, plus stark-cuda312 for the control.

set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh

DATA="${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}"
EN_SET="${EN_SET:-$DATA/stt_en/dev_fresh/dev.jsonl}"
ES_SETS="${ES_SETS:-$DATA/stt_es/fleurs_dev.jsonl $DATA/stt_es/common_voice_dev.jsonl}"
for f in $EN_SET $ES_SETS; do
  case "$f" in
    */test/* | *test*.jsonl)
      [ "${ALLOW_TEST:-0}" = 1 ] || { echo "refusing test set $f: screens run on dev (set ALLOW_TEST=1 at release)" >&2; exit 2; } ;;
  esac
  [ -f "$f" ] || { echo "missing set $f (built by evals/build_stt_sets.py)" >&2; exit 2; }
done
STRIDE="${STRIDE:-1}"
LATENCY_N="${LATENCY_N:-100}"
if [ "$STRIDE" != 1 ]; then
    echo "WARNING: STRIDE=$STRIDE uses every ${STRIDE}th clip. This is a smoke run, not a screen result." >&2
fi
BATCH="${BATCH:-8}"
VENV_ROOT="${VENV_ROOT:-/mnt/e/venvs}"
OUT="${OUT:-/mnt/e/data/stt_screen/$(date +%Y%m%d)}"
CANDIDATES="${CANDIDATES:-w16-ct2 nemotron-3.5 cohere cohere-nano granite-2b granite-nar parakeet-v3 canary-v2}"
SCORE="${SCORE:-0}"
DRY="${DRY:-0}"
NVIDIA_SMI="${NVIDIA_SMI:-nvidia-smi}"   # tests set a stub: a stalled driver blocks the real one
if [ -n "${ONLY:-}" ]; then   # keep the list order of CANDIDATES; skip the rest; an unknown name is an error
    for want in $ONLY; do
        case " $CANDIDATES " in *" $want "*) ;; *) echo "ONLY names unknown candidate $want (known: $CANDIDATES)" >&2; exit 2 ;; esac
    done
    picked=""
    for cand in $CANDIDATES; do
        case " $ONLY " in *" $cand "*) picked="$picked $cand" ;; esac
    done
    CANDIDATES="${picked# }"
fi
CONTROL_DIR="${CONTROL_DIR:-$OUT/w16-ct2}"
if [ -n "${ONLY:-}" ] && [ "$SCORE" = 1 ] && [ ! -d "$CONTROL_DIR" ] && [ "${CANDIDATES#*w16-ct2}" = "$CANDIDATES" ]; then
    echo "ONLY is set and the control folder $CONTROL_DIR is missing: scoring would skip every candidate." >&2
    echo "Set CONTROL_DIR to the folder with the w16-ct2 outputs (for example CONTROL_DIR=/mnt/e/data/stt_screen/<date>/w16-ct2)." >&2
    exit 2
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1   # pinned snapshots only; no live downloads

venv_for() {
    case "$1" in
        w16-ct2) echo stark-cuda312 ;;
        parakeet-v3|canary-v2) echo stark-nemo ;;
        *) echo stark-hfasr ;;
    esac
}

[ "$DRY" = 1 ] || mkdir -p "$OUT"
status=0
for cand in $CANDIDATES; do
    py="$VENV_ROOT/$(venv_for "$cand")/bin/python"
    [ "$DRY" = 1 ] || [ -x "$py" ] || { echo "SKIP $cand: $py is missing"; status=1; continue; }
    for set in "$EN_SET" $ES_SETS; do
        [ -f "$set" ] || { echo "SKIP $cand: set $set is missing"; status=1; continue; }
        name="$(basename "$(dirname "$set")")_$(basename "$set" .jsonl)"
        extra=()
        if [ "$cand" = "nemotron-3.5" ]; then
            extra=(--stream-ms 80 320 560 1120 --stream-limit 40)
        fi
        if [ "$DRY" = 1 ]; then
            echo "$py -m evals.run_stt_screen --candidate $cand --set $set --name $name --out $OUT/$cand" \
                "--device cuda --batch-size $BATCH --stride $STRIDE --latency-n $LATENCY_N ${extra[*]:-}"
            continue
        fi
        echo "=== $cand on $name ($(date +%H:%M:%S))"
        "$py" -m evals.run_stt_screen --candidate "$cand" --set "$set" --name "$name" \
            --out "$OUT/$cand" --device cuda --batch-size "$BATCH" --stride "$STRIDE" --latency-n "$LATENCY_N" "${extra[@]}" \
            || { echo "FAIL $cand on $name"; status=1; }
        "$NVIDIA_SMI" --query-gpu=memory.used --format=csv,noheader   # must fall back before the next model
    done
done

if [ "$SCORE" = "1" ] && [ "$DRY" != 1 ]; then
    DEV="${EVAL_PY:-$VENV_ROOT/stark-eval/bin/python}"   # needs whisper-normalizer
    for dir in "$OUT"/*/; do
        cand="$(basename "$dir")"
        [ "$cand" = "w16-ct2" ] && continue
        for sysf in "$dir"/*__*.jsonl; do
            case "$sysf" in *.clips.jsonl|*.set.jsonl|*.events.jsonl|*.latency_b1.jsonl) continue ;; esac
            tag="$(basename "$sysf" .jsonl)"          # <cand>__<set>
            case "$tag" in *@*) continue ;; esac      # stream runs: a subset; score with evals.metrics_stream
            setname="${tag#*__}"
            ctl="$CONTROL_DIR/w16-ct2__${setname}.jsonl"
            [ -f "$ctl" ] || continue
            "$DEV" -m evals.run --tier screen --task stt --set "$CONTROL_DIR/w16-ct2__${setname}.set.jsonl" \
                --system "$sysf" --control "$ctl" --out "$OUT/scores/$tag" || true
        done
    done
fi
echo "outputs: $OUT"
exit "$status"
