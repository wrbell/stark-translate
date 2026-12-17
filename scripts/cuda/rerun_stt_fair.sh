#!/usr/bin/env bash
# Fair rerun of the STT screens for the W16 CT2 control, Cohere 2.0 and Cohere Nano. GPU job: queue it, do not run
# it with another GPU job active. NOT YET EXECUTED ON HARDWARE.
#
# New defaults (see scripts/cuda/run_stt_screens.sh): full dev sets (STRIDE=1: EN dev_fresh, FLEURS dev, Common
# Voice dev) and a batch-1 latency pass on the same seeded 100 clips for every model. Quality may batch (BATCH=8).
# Output goes to a NEW folder, so the 20261216 results stay as they are.
#
# Queue line:  bash /mnt/e/code/stark-translate/scripts/cuda/rerun_stt_fair.sh   (after merge)
# Estimate: about 75 to 90 minutes of GPU time (see the PR for the numbers).
#   OUT=/mnt/e/data/stt_screen/<name> bash .../rerun_stt_fair.sh   # another output folder
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${OUT:-/mnt/e/data/stt_screen/fair_$(date +%Y%m%d)}"
if [ -e "$OUT" ] && [ "${ALLOW_EXISTING:-0}" != 1 ]; then
    echo "refusing $OUT: it exists; evidence folders are not overwritten (set OUT to a new folder)" >&2
    exit 2
fi
unset STRIDE   # the full dev set; a leftover STRIDE in the queue environment must not shrink it
OUT="$OUT" CONTROL_DIR="$OUT/w16-ct2" ONLY="w16-ct2 cohere cohere-nano" BATCH=8 LATENCY_N=100 SCORE=1 \
    exec bash "$ROOT/scripts/cuda/run_stt_screens.sh"
