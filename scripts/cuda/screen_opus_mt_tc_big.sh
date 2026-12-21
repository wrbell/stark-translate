#!/usr/bin/env bash
# Screen Helsinki-NLP/opus-mt-tc-big-en-es against the base opus-mt-en-es Marian CT2 preview (plan item: MT previews).
# GPU job: the orchestrator runs it through the queue, alone on the GPU, in a detached worktree of main. Not run yet.
#
# Steps (one run root, both arms paired on the same sets):
#   1. download the pinned tc-big revision (models.lock.json: marian-tcbig-en-es) into $HF_HOME, then convert it to CT2
#      with scripts/convert_marian_ct2.py: the converter and options of the base preview (ctranslate2 converter,
#      int8_float16, tokenizer files copied, 6/8 canary gate). The result is $CT2_TCBIG/en-es/active.
#   2. generate with evals.gen_mt --engine marian-ct2, greedy as the engine default, one segment at a time:
#        $OUT/marian_ct2_base   --ct2-root $CT2_BASE  (the main checkout's untracked adapters/marian_ct2, absolute path)
#        $OUT/marian_ct2_tcbig  --ct2-root $CT2_TCBIG
#      sets: sermon_en_es ($EN_ES_DEV, default dev_v2.jsonl), terms_full (en-es items of $TERMS), scripture (dev).
#      gen_mt writes latency_ms per segment and p50/p95/mean in meta.json: that is the CT2 latency record.
#   3. score both arms: evals.rebaseline score, 6 metrics, mean over references (as gen_dev_v2_and_terms.sh).
#   4. term reports (evals.terms, unjudged) tcbig vs base, and a CPU paired compare JSON ($OUT/scores/paired_tcbig.json).
# No es-en tc-big repo exists (checked 2026-12-21: only tc-big-es-zle and the tc-bible family), so es-en is not screened.
# The terms file holds both directions; the screen keeps its en-es items ($OUT/terms_en_es.jsonl) so each arm runs one
# engine and the term report has a hypothesis for every item.
#
# Venv: $PY = /mnt/e/venvs/stark-cuda312 (ctranslate2 4.9.3, transformers, torch 2.10) converts and generates;
# $EVAL_PY = /mnt/e/venvs/stark-eval scores. Mixed-arm risk: none, each arm has its own output dir.
#
# Usage:  scripts/cuda/screen_opus_mt_tc_big.sh
#         DRY=1 scripts/cuda/screen_opus_mt_tc_big.sh     # print the plan, write and download nothing
#         LIMIT=20 OUT=/mnt/e/data/eval_v2/runs/preview_tcbig_smoke scripts/cuda/screen_opus_mt_tc_big.sh  # smoke, no score
# Settings: OUT, LIMIT (smoke: converts, generates LIMIT items per set, does not score), EN_ES_DEV, TERMS, METRICS,
#   CT2_BASE, CT2_TCBIG, PY, EVAL_PY, SCORE=0 (generate only).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh

DATA="${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}"
OUT="${OUT:-$DATA/runs/preview_tcbig_${RUN_DATE:-$(date +%Y%m%d)}}"
EN_ES_DEV="${EN_ES_DEV:-dev_v2.jsonl}"
TERMS="${TERMS:-$DATA/terms/terms_v1.1.jsonl}"
METRICS="${METRICS:-chrf comet22 xcomet-xl metricx-xl-ref metricx-xl-qe cometkiwi}"
CT2_BASE="${CT2_BASE:-/mnt/e/code/stark-translate/adapters/marian_ct2}"
CT2_TCBIG="${CT2_TCBIG:-$DATA/models/marian_ct2_tcbig}"
PY="${PY:-/mnt/e/venvs/stark-cuda312/bin/python}"
EVAL_PY="${EVAL_PY:-/mnt/e/venvs/stark-eval/bin/python}"
REPO_ID="Helsinki-NLP/opus-mt-tc-big-en-es"
REV="8f4d4924189681076e9c642b2fd85278d793fd4d"   # pinned in models.lock.json (marian-tcbig-en-es), CC-BY-4.0
QUANT="int8_float16"                             # the base preview's quantization (export_manifest.json)
DRY="${DRY:-0}"; SCORE="${SCORE:-1}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

die() { echo "$*" >&2; exit 2; }
run() { if [ "$DRY" = 1 ]; then printf '    $'; printf ' %q' "$@"; printf '\n'; else "$@"; fi; }

SERMON="$DATA/mt_sermon_en_es/$EN_ES_DEV"
SCRIPT="$DATA/mt_scripture/dev.jsonl"
TERMS_EN="$OUT/terms_en_es.jsonl"

# Preflight: every check runs before any GPU work.
for f in "$SERMON" "$SCRIPT" "$TERMS" "$CT2_BASE/en-es/active/model.bin"; do [ -e "$f" ] || die "missing $f"; done
[ -e "$OUT/marian_ct2_base" ] || [ -e "$OUT/marian_ct2_tcbig" ] && die "refusing to overwrite: $OUT has an arm dir; set OUT to a new dir"
if [ "$DRY" != 1 ]; then
    for f in "$PY" "$EVAL_PY"; do [ -e "$f" ] || die "missing $f"; done
    "$PY" -c "import ctranslate2, transformers, sentencepiece, evals.gen_mt" || die "$PY lacks the CT2 converter or generator imports"
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 1500 ] || die "the GPU is in use (${used} MiB): run this job alone"
fi
echo "run root $OUT; sermon $EN_ES_DEV; tc-big $REPO_ID@$REV; quantization $QUANT"
[ "$DRY" = 1 ] || mkdir -p "$OUT"

# 1. download the pinned revision and convert (the base conversion options; see tools/marian_ct2_setup.py).
tcbig_dir="$CT2_TCBIG/en-es/active"
if [ -e "$tcbig_dir/model.bin" ]; then
    echo "keep converted $tcbig_dir"
else
    run hf download "$REPO_ID" --revision "$REV"
    run env HF_HUB_OFFLINE=1 "$PY" scripts/convert_marian_ct2.py --model-id "$REPO_ID" --revision "$REV" \
        --direction en-es --quantization "$QUANT" --output "$tcbig_dir" --sanity-min-canary 0  # canary = smoke, logged, never a gate
fi

# 2. generate both arms on the same sets.
if [ "$DRY" = 1 ]; then echo "    (would write the en-es terms to $TERMS_EN)"; else
    "$PY" - "$TERMS" "$TERMS_EN" <<'PY'
import json, sys
rows = [r for r in map(json.loads, open(sys.argv[1], encoding="utf-8")) if r["dir"] == "en-es"]
open(sys.argv[2], "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(len(rows), "en-es term items")
PY
fi
limit=(); [ -n "${LIMIT:-}" ] && limit=(--limit "$LIMIT")
for arm in marian_ct2_base marian_ct2_tcbig; do
    root="$CT2_BASE"; [ "$arm" = marian_ct2_tcbig ] && root="$CT2_TCBIG"
    d="$OUT/$arm"; [ "$DRY" = 1 ] || mkdir -p "$d"
    echo "=== $arm ($(date +%H:%M:%S)) ct2 root $root"
    log="$d/gen.log"; [ "$DRY" = 1 ] && log=/dev/null
    run "$PY" -m evals.gen_mt --engine marian-ct2 --ct2-root "$root" --lang-pair en-es --label "$arm" "${limit[@]}" \
        --set "$SERMON" --out "$d/sermon_en_es.jsonl" \
        --set "$TERMS_EN" --out "$d/terms_full.jsonl" \
        --set "$SCRIPT" --out "$d/scripture.jsonl" 2>&1 | tee -a "$log"
done
if [ "$SCORE" != 1 ] || [ -n "${LIMIT:-}" ]; then echo "outputs: $OUT"; exit 0; fi

# 3. score both arms (same call and metrics as gen_dev_v2_and_terms.sh); the base arm is the control.
echo "=== scoring ($(date +%H:%M:%S)) mean over references"
# shellcheck disable=SC2086
run env STARK_MT_DEV_FILES="sermon_en_es=$EN_ES_DEV" "$EVAL_PY" -m evals.rebaseline score --root "$OUT" \
    --control marian_ct2_base --device cuda --ref-agg mean --metrics $METRICS || { echo "FAIL scoring"; exit 1; }
[ "$DRY" = 1 ] || nvidia-smi --query-gpu=memory.used --format=csv,noheader

# 4. term report (unjudged) and CPU paired compare, tcbig vs base.
run env CUDA_VISIBLE_DEVICES='' "$EVAL_PY" -m evals.terms --items "$TERMS_EN" \
    --system "$OUT/marian_ct2_tcbig/terms_full.jsonl" --control "$OUT/marian_ct2_base/terms_full.jsonl" \
    --subset full --out "$OUT/marian_ct2_tcbig/terms_vs_base.json" || { echo "FAIL term report"; exit 1; }
if [ "$DRY" = 1 ]; then echo "    (would write $OUT/scores/paired_tcbig.json)"; else
CUDA_VISIBLE_DEVICES='' STARK_MT_DEV_FILES="sermon_en_es=$EN_ES_DEV" "$EVAL_PY" - "$OUT" <<'PY' || { echo "FAIL compare"; exit 1; }
import json, sys
from pathlib import Path
from evals import rebaseline as rb, run, schema
root = Path(sys.argv[1])
arm, control = "marian_ct2_tcbig", "marian_ct2_base"
names = ["chrf", "comet22", "xcomet-xl", "metricx-xl-ref", "metricx-xl-qe", "cometkiwi"]
out = {"arm": arm, "control": control, "delta_sign": "positive = arm better", "resamples": rb.RESAMPLES, "sets": {}}
for s in ("sermon_en_es", "scripture"):
    segs = schema.load_dataset(rb.data_path(s))
    ho = schema.load_outputs(root / arm / f"{s}.jsonl")
    co = schema.load_outputs(root / control / f"{s}.jsonl")
    same = sum(ho[x.id] == co[x.id] for x in segs)
    res = run.compare("mt", names, segs, rb.load_scores(str(root), arm, s), rb.load_scores(str(root), control, s), rb.RESAMPLES)
    out["sets"][s] = {"n": len(segs), "identical_hyps": same, "paired": {m: res[m]["overall"] for m in names}}
    print(s, "identical", same, "/", len(segs))
    for m in names:
        o = res[m]["overall"]
        print(f"  {m}: {o['delta']:+.4f} [{o['ci_low']:+.4f}, {o['ci_high']:+.4f}] p_holm {o.get('p_holm', float('nan')):.4f}")
lat = {a: json.loads((root / a / "meta.json").read_text()).get("sets") for a in (arm, control)}
out["latency_ms"] = {a: {k: {q: v.get(q) for q in ("latency_ms_p50", "latency_ms_p95", "latency_ms_mean")} for k, v in (st or {}).items()} for a, st in lat.items()}
Path(root, "scores").mkdir(exist_ok=True)
Path(root, "scores", "paired_tcbig.json").write_text(json.dumps(out, indent=1, default=float))
PY
fi
echo "outputs: $OUT"; echo "done $(date +%T)"
