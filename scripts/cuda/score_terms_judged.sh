#!/usr/bin/env bash
# Score the full term outputs of every arm with the hydrogen judge. CPU only, no GPU, no model load.
# It calls `agy` (Gemini) through the cached judge, so run it from an attended or networked shell.
#
# Usage: scripts/cuda/score_terms_judged.sh <run_root> <control_arm>
# Reads  <run_root>/<arm>/terms_full.jsonl  (the control's file is <run_root>/<control_arm>/terms_full.jsonl)
# Writes <run_root>/<arm>/terms_judged.json (never overwrites an existing file).

set -uo pipefail

[ $# -eq 2 ] || { echo "usage: $0 <run_root> <control_arm>" >&2; exit 2; }
RUN_ROOT="$1"
CONTROL="$2"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh
PY="${EVAL_PY:-${VENV_ROOT:-/mnt/e/venvs}/stark-eval/bin/python}"  # stark-eval has spaCy es_core_news_md
ITEMS="${TERMS_ITEMS:-${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}/terms/terms_v1.1.jsonl}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

ctl="$RUN_ROOT/$CONTROL/terms_full.jsonl"
[ -f "$ctl" ] || { echo "missing control file: $ctl" >&2; exit 2; }

rc=0
for f in "$RUN_ROOT"/*/terms_full.jsonl; do
    [ -f "$f" ] || continue
    arm="$(basename "$(dirname "$f")")"
    out="$RUN_ROOT/$arm/terms_judged.json"
    if [ -e "$out" ]; then
        echo "skip $arm: $out exists"
        continue
    fi
    echo "score $arm"
    "$PY" -m evals.terms --items "$ITEMS" --system "$f" --control "$ctl" --terms-judge --out "$out" || rc=1
done
exit "$rc"
