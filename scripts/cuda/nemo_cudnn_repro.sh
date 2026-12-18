#!/usr/bin/env bash
# Queue line: echo 'cd /mnt/e/code/stark-translate && git pull -q --ff-only && bash scripts/cuda/nemo_cudnn_repro.sh' >> /mnt/e/tmp/gpu_queue/queue.txt
#
# GPU job (the orchestrator runs it alone). One clip, two NeMo models, cuDNN on and off: 4 runs,
# each in its own process. It tells whether cuDNN causes the conv2d crash in the STT screen.
# Env: OUT (default /mnt/e/data/stt_screen/nemo_repro_<date>), CLIP_ID, SET, VENV_ROOT, DRY=1 (print only),
# CUDNN_MODES (default "on off"), EXPANDABLE=off (NeMo's expandable segments off; files get __exp-off).
# Output per run: <model>__cudnn-<on|off>[__exp-off].json and .log. An existing file stops the run (no overwrite).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
DRY="${DRY:-0}"
[ "$DRY" = 1 ] || { [ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh; }
OUT="${OUT:-/mnt/e/data/stt_screen/nemo_repro_$(date +%Y%m%d)}"
PY="${VENV_ROOT:-/mnt/e/venvs}/stark-nemo/bin/python"
extra=()
[ -n "${SET:-}" ] && extra+=(--set "$SET")
[ -n "${CLIP_ID:-}" ] && extra+=(--clip-id "$CLIP_ID")
MODES="${CUDNN_MODES:-on off}"
sfx=""
[ "${EXPANDABLE:-}" = off ] && { extra+=(--expandable off); sfx="__exp-off"; }
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1  # pinned snapshots only

# Refuse first, so a half-finished earlier run is never mixed with a new one.
for model in parakeet-v3 canary-v2; do
  for mode in $MODES; do
    f="$OUT/${model}__cudnn-${mode}${sfx}"
    for p in "$f.json" "$f.log"; do
      [ -e "$p" ] && { echo "refusing to overwrite $p" >&2; exit 2; }
    done
  done
done
[ "$DRY" = 1 ] || { mkdir -p "$OUT" || exit 2; [ -x "$PY" ] || { echo "missing $PY" >&2; exit 2; }; }

rc=0
for model in parakeet-v3 canary-v2; do
  for mode in $MODES; do
    f="$OUT/${model}__cudnn-${mode}${sfx}"
    cmd=("$PY" -m evals.nemo_repro --candidate "$model" --cudnn "$mode" --out-file "$f.json" "${extra[@]}")
    if [ "$DRY" = 1 ]; then echo "${cmd[*]}"; continue; fi
    echo "=== $model cudnn=$mode ($(date +%T))"
    "${cmd[@]}" > "$f.log" 2>&1
    code=$?
    if [ ! -e "$f.json" ]; then  # hard crash (no Python exception): keep the exit status
      printf '{"candidate": "%s", "cudnn_requested": "%s", "status": "no_json", "exit_code": %s}\n' "$model" "$mode" "$code" > "$f.json"
      rc=1
    fi
    tail -n 1 "$f.log"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader  # must fall back before the next run
  done
done
[ "$DRY" = 1 ] || echo "outputs: $OUT"
exit "$rc"
