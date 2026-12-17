#!/usr/bin/env bash
# Re-score saved MT outputs with MEAN aggregation over references (DESIGN "Reference protocol").
# GPU job: the orchestrator runs it through gpu_queue.sh. Not run on hardware yet. No generation happens.
#
# Inputs (read only):  runs/rebaseline_20261216/*  and  runs/riva_translate_20261217/*
# Outputs (new dirs):  $OUT/rebaseline/scores/<arm>__<set>.json  and  $OUT/riva/scores/<arm>__<set>.json
# Each file keeps the old format plus `ref_scores` (per reference), so a later re-gate can compute mean or
# best without a GPU. Old score files are never touched: arm dirs are linked into $OUT, scores/ is new.
# Metrics: the reference-based neural ones (comet22, xcomet-xl, metricx-xl-ref). chrF/BLEU and the QE metrics do
# not depend on the aggregation, and the old files stay valid for them.
#
# Usage:  scripts/cuda/rescore_ref_mean.sh
#         METRICS="comet22" REF_AGG=best OUT=... scripts/cuda/rescore_ref_mean.sh   # reproduce old numbers
# One metric model is in memory at a time (Scorer.close runs after each metric).

set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh

DATA="${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}"
OLD_REBASE="${OLD_REBASE:-$DATA/runs/rebaseline_20261216}"
OLD_RIVA="${OLD_RIVA:-$DATA/runs/riva_translate_20261217}"
CONTROL="${CONTROL:-control_e4b_q4km_b9022}"
OUT="${OUT:-$DATA/runs/rescore_refmean_$(date +%Y%m%d)}"
REF_AGG="${REF_AGG:-mean}"
METRICS="${METRICS:-comet22 xcomet-xl metricx-xl-ref}"
PY="${EVAL_PY:-${VENV_ROOT:-/mnt/e/venvs}/stark-eval/bin/python}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1   # pinned snapshots only (evals/metric_models.lock.json)
export STARK_EVAL_DATA="$DATA"

for f in "$OLD_REBASE/$CONTROL/meta.json" "$OLD_RIVA" "$PY"; do
    [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }
done
if [ -e "$OUT/rebaseline/scores" ] || [ -e "$OUT/riva/scores" ]; then
    echo "refusing to overwrite $OUT (scores/ exists); set OUT to a new dir" >&2
    exit 2
fi

link_arms() {   # link_arms <old root> <new root>: link every arm dir that has a meta.json
    mkdir -p "$2"
    for d in "$1"/*/; do
        [ -f "$d/meta.json" ] && ln -sfn "$(cd "$d" && pwd)" "$2/$(basename "$d")"
    done
}
link_arms "$OLD_REBASE" "$OUT/rebaseline"
link_arms "$OLD_RIVA" "$OUT/riva"
ln -sfn "$OLD_REBASE/$CONTROL" "$OUT/riva/$CONTROL"   # the riva arms are compared with this control

status=0
for run in rebaseline riva; do
    echo "=== $run ($(date +%H:%M:%S)) ref_agg=$REF_AGG"
    # shellcheck disable=SC2086
    "$PY" -m evals.rebaseline score --root "$OUT/$run" --control "$CONTROL" --device cuda \
        --ref-agg "$REF_AGG" --metrics $METRICS || { echo "FAIL $run"; status=1; }
    nvidia-smi --query-gpu=memory.used --format=csv,noheader   # must fall back before the next job
done
echo "outputs: $OUT"
exit "$status"
