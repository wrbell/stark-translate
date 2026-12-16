#!/usr/bin/env bash
# Nightly full test suite on main. Never a merge gate (see scripts/ci_local.sh).
# Writes /mnt/e/logs/nightly/<date>.txt (override with NIGHTLY_LOG_DIR).
set -uo pipefail
ROOT="$(git rev-parse --show-toplevel)"; cd "$ROOT" || exit 2
PY="${PYTHON:-${STARK_DEV_VENV:+$STARK_DEV_VENV/bin/python}}"; PY="${PY:-python3}"
LOG_DIR="${NIGHTLY_LOG_DIR:-/mnt/e/logs/nightly}"; mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/$(date +%F).txt"
{
  echo "nightly: $(date -Is) head $(git rev-parse --short HEAD)"
  "$PY" -m pytest tests/ -q -n auto -p no:cacheprovider --timeout 300 \
    --cov=engines --cov=tools --cov=features --cov-report=term --cov-fail-under=65
  echo "exit=$?"
} >"$LOG" 2>&1
tail -3 "$LOG"
