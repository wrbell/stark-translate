#!/usr/bin/env bash
# replay_identity.sh <checkout> <OUT>: identity screen replay of one checkout (main for the A/A, then the PR worktree).
# Moves the checkout's earlier baseline_20261216 session files to an archive (each earlier run already copied
# them into its own OUT), then runs freeze_baseline.sh there. A worktree lacks main's untracked adapters/
# (W16 CT2 whisper, Marian CT2): link each missing entry, and exit 6 if a replay log shows a fallback model,
# so an identity screen never compares two stacks. Compare the two OUT folders with tools/replay_identity_compare.py.
# Settings (environment): STARK_MAIN_CHECKOUT (default: repo root of this script), MODELS_DIR,
# REPLAY_HF_HUB_CACHE (hub cache with the pinned Whisper/Marian snapshots; default the D: cache. Not HF_HUB_CACHE:
# stark-env.sh exports that as the E: screen cache, which lacks the pins), AUDIO_EN, AUDIO_ES, ARCHIVE_ROOT.
set -u
CO="${1:?usage: replay_identity.sh <checkout> <OUT>}"; OUT="${2:?usage: replay_identity.sh <checkout> <OUT>}"
R="${STARK_MAIN_CHECKOUT:-$(cd "$(dirname "$0")/../.." && pwd)}"
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh
mkdir -p "$CO/adapters"
for a in "$R"/adapters/*; do
    [ -e "$CO/adapters/$(basename "$a")" ] || ln -s "$a" "$CO/adapters/$(basename "$a")"
done
A="${ARCHIVE_ROOT:-/mnt/e/data/replay_session_archive}/$(date +%Y%m%d_%H%M%S)_$(basename "$CO")"
mkdir -p "$A"
shopt -s nullglob
for f in "$CO"/metrics/*baseline_20261216_* "$CO"/stark_data/live_sessions/baseline_20261216_*; do mv "$f" "$A"/; done
echo "archived $(find "$A" -type f | wc -l) files to $A"
cd "$CO" || exit 1
STARK_MODELS_DIR="${MODELS_DIR:-$R/models}" MODELS_DIR="${MODELS_DIR:-$R/models}" \
HF_HUB_CACHE="${REPLAY_HF_HUB_CACHE:-/mnt/d/Data/stt-data/cache/hub}" \
AUDIO_EN="${AUDIO_EN:-/mnt/e/data/baseline_inputs/en_teaching_3_22_26_from900s.wav}" \
AUDIO_ES="${AUDIO_ES:-/mnt/e/data/baseline_inputs/es_fleurs_dev_concat.wav}" CLIP_OFFSET=0 OUT="$OUT" \
bash scripts/cuda/freeze_baseline.sh; rc=$?
for l in "$OUT"/replay/replay_*.log; do
    grep -q 'Loading adapters/whisper_turbo_ct2/active' "$l" || { echo "STACK MISMATCH: $l did not load the W16 CT2 adapter"; rc=6; }
    grep -q 'Marian ready (ct2' "$l" || { echo "STACK MISMATCH: $l did not load Marian CT2"; rc=6; }
done
exit "$rc"
