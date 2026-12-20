#!/usr/bin/env bash
# Confidence-band evidence run. GPU job: the orchestrator runs it, with no other GPU job active.
#
# Runs the live-matched Whisper arm (w16-ct2-live: greedy, sermon prompt) over the EN dev set (never the test set).
# It records avg_logprob, stt_confidence, no_speech_prob and compression_ratio per clip. Then it runs
# tools/stt_conf_bands.py (CPU only) on the outputs. Numbers only: the report gives no verdict.
#
# Usage:   scripts/cuda/stt_conf_band_dev.sh /mnt/e/data/stt_screen/<name>     (OUT must not exist)
# Settings (environment): VENV_ROOT (default /mnt/e/venvs), SET (default the EN dev_fresh dev.jsonl),
#   EVAL_PY (default $VENV_ROOT/stark-eval/bin/python; needs whisper_normalizer), LATENCY_N (default 0).

set -euo pipefail

OUT="${1:?usage: $0 OUT   (a new folder; it must not exist)}"
if [ -e "$OUT" ]; then
    echo "refusing: $OUT already exists" >&2
    exit 2
fi
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV_ROOT="${VENV_ROOT:-/mnt/e/venvs}"
SET="${SET:-/mnt/e/data/eval_v2/stt_en/dev_fresh/dev.jsonl}"
EVAL_PY="${EVAL_PY:-$VENV_ROOT/stark-eval/bin/python}"
TAG="w16-ct2-live__$(basename "${SET%.jsonl}")"

cd "$ROOT"
"$VENV_ROOT/stark-cuda312/bin/python" -m evals.run_stt_screen --candidate w16-ct2-live \
    --set "$SET" --out "$OUT" --batch-size 1 --latency-n "${LATENCY_N:-0}"
"$EVAL_PY" tools/stt_conf_bands.py --clips "$OUT/$TAG.clips.jsonl" --system "$OUT/$TAG.jsonl" \
    --set "$OUT/$TAG.set.jsonl" --out "$OUT/conf_bands"
echo "report: $OUT/conf_bands/report.md"
