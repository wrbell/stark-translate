#!/usr/bin/env bash
# Generate sermon en-es dev v2 outputs and full term outputs for each MT arm, then score them.
# GPU job: the orchestrator runs it through gpu_queue.sh, with no other GPU job active. Not run on hardware yet.
#
# For each arm, one llama-server at a time (stopped by PID before the next arm), greedy, one request at a time:
#   $OUT/<arm>/sermon_en_es.jsonl   $EN_ES_DEV (default dev_v2.jsonl: 866 segments, 25 sermons)
#   $OUT/<arm>/terms_full.jsonl     every non-test item of $TERMS (the test split is never read)
# Then, with every server stopped:
#   python -m evals.rebaseline score   mean over references; one metric model in memory at a time
#   python -m evals.terms              term report per arm against the control (--subset full, no neural metric)
# Scripture (en-es, $DATA/mt_scripture/dev.jsonl, 200 verses) is opt-in: SETS_EXTRA=scripture also writes
#   $OUT/<arm>/scripture.jsonl. es-en ($DATA/mt_sermon_es_en/dev.jsonl) is opt-in the same way: SETS_EXTRA=sermon_es_en
#   (both: SETS_EXTRA="scripture sermon_es_en") writes $OUT/<arm>/sermon_es_en.jsonl. Score covers every set that has an output file
#   (rebaseline score_arms picks sets by the presence of <arm>/<set>.jsonl); it keeps metrics already scored.
#
# Arms (ARMS, space separated; the control must be one of them):
#   control_e4b_q4km_b9022  models/gemma-4-e4b-it-q4km.gguf, llama.cpp b9022 (the dev_v2 control; older pin)
#   control_e4b_q4km_b10883 the same model on llama.cpp b10883 (the start_server.sh pin; gen_mt adds --cache-ram 0)
#   riva4b_q4km_us          Riva-Translate-4B Q4_K_M, Latin American tag, llama.cpp v1.2.0
#   riva4b_q8_0_es          Riva-Translate-4B Q8_0, card Spanish tag, llama.cpp v1.2.0
#   e4b_sft_v3, e2b_sft_v3  merged SFT v3 GGUFs in /mnt/e/data/sft_runs/20261217_*  (trained on sft_v3_dev2b)
#   e4b_sft_v4a  SFT v4a (v3 recipe without the verse rows) GGUF, on llama.cpp b10883 (the product build); SFT_V4A_GGUF
#     overrides the path [/mnt/d/Data/sft_runs/20261222_e4b_sft_v4a/model-q4_k_m.gguf]; control = control_e4b_q4km_b10883
#   e4b_q4km_v120, e2b_q4km_v120  stock Q4_K_M on v1.2.0: the controls of overnight_sft_chain.sh (not in the default)
#   e4b_qat_v120, e2b_qat_v120  Google QAT q4_0 GGUFs (HF cache snapshots), v1.2.0
#   riva4b_q4km_us_gloss, e4b_q4km_v120_gloss, e4b_qat_v120_gloss  the same configs with --prompt-variant glossary
#     (only the glossary terms found in each sentence, plus fixed examples; evals/glossary_prompt.py)
#   e4b_q4km_spike_v120, e4b_q4km_imatrix_v120  E4B Q4_K_M spike and imatrix builds, v1.2.0
# Add arms to an existing run root: set OUT to it. An existing ARM dir is refused, unless SETS_EXTRA is set: then
# only the sets whose output file is absent are generated (a file is never overwritten; an arm with none left is
# skipped). meta.json is merged by the generators. The control is not generated again when $OUT/$CONTROL/meta.json
# exists; score then covers every arm in the root. A term report that exists is kept.
#
# Usage:  scripts/cuda/gen_dev_v2_and_terms.sh
#         DRY=1 scripts/cuda/gen_dev_v2_and_terms.sh          # print the plan, write nothing
#         ARMS="control_e4b_q4km_b9022 e4b_q4km_v120 e2b_q4km_v120" OUT=... scripts/cuda/gen_dev_v2_and_terms.sh
#         SETS_EXTRA=scripture OUT=<run root> ARMS="<existing arms>" CONTROL=<control> scripture only, then score
# Settings: STARK_EVAL_DATA, OUT (new dir; the script refuses an existing arm dir), SETS_EXTRA, EN_ES_DEV, TERMS, CONTROL,
#   SRC_FIELD (default src: the row field the generator translates for the sermon_en_es set only, passed as
#   --src-field <file>=<field>; terms and extra sets keep src; use src_asr on a cascade set; scoring keeps gold src),
#   SKIP_TERMS=1 (no terms_full set and no term report: a cascade run changes only the sermon source),
#   METRICS, SCORE=0 (generate only), LIMIT (quick test, do not score), PORT, LLAMA_B9022, LLAMA_V120, EVAL_PY, GEN_PY.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 2
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh

DATA="${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}"
OUT="${OUT:-$DATA/runs/dev_v2_${RUN_DATE:-$(date +%Y%m%d)}}"
EN_ES_DEV="${EN_ES_DEV:-dev_v2.jsonl}"
TERMS="${TERMS:-$DATA/terms/terms_v1.1.jsonl}"
CONTROL="${CONTROL:-control_e4b_q4km_b9022}"
ARMS="${ARMS:-control_e4b_q4km_b9022 riva4b_q4km_us riva4b_q8_0_es e4b_sft_v3 e2b_sft_v3}"
METRICS="${METRICS:-chrf comet22 xcomet-xl metricx-xl-ref metricx-xl-qe cometkiwi}"
PORT="${PORT:-8094}"
SRC_FIELD="${SRC_FIELD:-src}"
SKIP_TERMS="${SKIP_TERMS:-0}"
DRY="${DRY:-0}"; SCORE="${SCORE:-1}"; SETS_EXTRA="${SETS_EXTRA:-}"
LLAMA_B9022="${LLAMA_B9022:-/home/wbell/llama.cpp/build/bin/llama-server}"
LLAMA_V120="${LLAMA_V120:-/mnt/e/build/llama.cpp-v1.2.0/build/bin/llama-server}"
LLAMA_B10883="${LLAMA_B10883:-/mnt/e/build/llama.cpp-b10883/build/bin/llama-server}"  # the start_server.sh pin
EVAL_PY="${EVAL_PY:-/mnt/e/venvs/stark-eval/bin/python}"
GEN_PY="${GEN_PY:-${STARK_DEV_VENV:-/mnt/e/venvs/stark-dev312}/bin/python}"
HUB="${HF_HUB_CACHE:-${HF_HOME:-/mnt/e/cache/hf}/hub}"
M=/mnt/e/code/stark-translate/models; R=/mnt/e/models/riva-translate-4b-v2; S=/mnt/e/data/sft_runs
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1   # pinned snapshots only

die() { echo "$*" >&2; exit 2; }
run() { if [ "$DRY" = 1 ]; then printf '    $'; printf ' %q' "$@"; printf '\n'; else "$@"; fi; }

# arm_cfg <arm>: set KIND (gen = evals.gen_mt, riva = riva_translate), MODEL, SERVER, VARIANT,
# PROMPT (base or glossary). An arm named <arm>_gloss is <arm> with PROMPT=glossary. <arm>_gloss2 is the
# same after the block moved before the instruction (the first E4B _gloss arms are void: prompt echo).
arm_cfg() {
    KIND=gen; SERVER="$LLAMA_V120"; VARIANT=""; PROMPT=base
    case "$1" in
        *_gloss) PROMPT=glossary; arm_cfg "${1%_gloss}"; PROMPT=glossary; return ;;
        *_gloss2) arm_cfg "${1%_gloss2}"; PROMPT=glossary; return ;;
        control_e4b_q4km_b9022) MODEL=$M/gemma-4-e4b-it-q4km.gguf; SERVER="$LLAMA_B9022" ;;
        control_e4b_q4km_b10883) MODEL=$M/gemma-4-e4b-it-q4km.gguf; SERVER="$LLAMA_B10883" ;;
        e4b_q4km_v120) MODEL=$M/gemma-4-e4b-it-q4km.gguf ;;
        e2b_q4km_v120) MODEL=$M/gemma-4-e2b-it-q4km.gguf ;;
        # QAT revisions are pinned in models.lock.json (gemma-4-e4b/e2b-it-qat-q4_0-gguf).
        e4b_qat_v120) MODEL=$HUB/models--google--gemma-4-E4B-it-qat-q4_0-gguf/snapshots/4b4a2c1d584be7264f87aac328a1bc739ce81b6c/gemma-4-E4B_q4_0-it.gguf ;;
        e2b_qat_v120) MODEL=$HUB/models--google--gemma-4-E2B-it-qat-q4_0-gguf/snapshots/675cff42a74c774d6cb76f76d8eacb49b48c9b93/gemma-4-E2B_q4_0-it.gguf ;;
        e4b_q4km_spike_v120) MODEL=$M/gemma-4-e4b-it-q4km-spike.gguf ;;
        e4b_q4km_imatrix_v120) MODEL=$M/gemma-4-e4b-it-q4km-imatrix.gguf ;;
        riva4b_q4km_us) KIND=riva; VARIANT=us; MODEL=$R/riva-translate-4b-v2-Q4_K_M.gguf ;;
        riva4b_q8_0_es) KIND=riva; VARIANT=es; MODEL=$R/riva-translate-4b-v2-Q8_0.gguf ;;
        e4b_sft_v3) MODEL=$S/20261217_e4b_sft_v3/model-q4_k_m.gguf ;;
        e2b_sft_v3) MODEL=$S/20261217_e2b_sft_v3/model-q4_k_m.gguf ;;
        e4b_sft_v4a) MODEL="${SFT_V4A_GGUF:-/mnt/d/Data/sft_runs/20261222_e4b_sft_v4a/model-q4_k_m.gguf}"; SERVER="$LLAMA_B10883" ;;
        *) return 1 ;;
    esac
}

# extra_file <name>: the dev file of an opt-in set (SETS_EXTRA entry); fails for an unknown name.
extra_file() {
    case "$1" in
        scripture) echo "$DATA/mt_scripture/dev.jsonl" ;;
        sermon_es_en) echo "$DATA/mt_sermon_es_en/dev.jsonl" ;;
        *) return 1 ;;
    esac
}
XLOG="server_${SETS_EXTRA// /_}.log"   # server log of a later extra-set pass in an existing arm dir

# arm_sets <arm>: SETS = "--set <file> --out <file>" words for the sets of this arm whose output is absent.
# With SETS_EXTRA, an existing arm dir keeps its files; without it the preflight refuses an existing dir.
arm_sets() {
    local d="$OUT/$1" name f
    SETS=(); PENDING=()
    local x specs=("sermon_en_es:$DATA/mt_sermon_en_es/$EN_ES_DEV")
    [ "$SKIP_TERMS" = 1 ] || specs+=("terms_full:$TERMS")
    for x in $SETS_EXTRA; do specs+=("$x:$(extra_file "$x")"); done
    for spec in "${specs[@]}"; do
        name=${spec%%:*}; f=${spec#*:}
        [ -e "$d/$name.jsonl" ] && continue
        SETS+=(--set "$f" --out "$d/$name.jsonl"); PENDING+=("$name")
        if [ "$name" = sermon_en_es ] && [ "$SRC_FIELD" != src ]; then SETS+=(--src-field "$f=$SRC_FIELD"); fi
    done
}

# Preflight: every check runs before any GPU work.
# The control is an ARM, or an earlier arm already in the run root (then it is not generated again).
[ "$SCORE" = 1 ] && case " $ARMS " in *" $CONTROL "*) ;; *) [ -e "$OUT/$CONTROL/meta.json" ] || die "the control $CONTROL must be one of ARMS or have $OUT/$CONTROL/meta.json (or set SCORE=0)" ;; esac
for x in $SETS_EXTRA; do extra_file "$x" >/dev/null || die "unknown SETS_EXTRA entry $x (scripture, sermon_es_en)"; done
for f in "$DATA/mt_sermon_en_es/$EN_ES_DEV" "$TERMS"; do [ -e "$f" ] || die "missing $f"; done
for x in $SETS_EXTRA; do f=$(extra_file "$x"); [ -e "$f" ] || die "missing $f"; done
for arm in $ARMS; do
    arm_cfg "$arm" || die "unknown arm $arm"
    [ -e "$OUT/$arm" ] && [ -z "$SETS_EXTRA" ] && die "refusing to overwrite: $OUT/$arm exists; set OUT to a new dir"
    [ -e "$OUT/$arm/$XLOG" ] && die "refusing to overwrite: $OUT/$arm/$XLOG exists"
    [ "$DRY" = 1 ] && continue
    for f in "$MODEL" "$SERVER"; do [ -e "$f" ] || die "missing $f (arm $arm)"; done
done
[ "$DRY" = 1 ] || for f in "$EVAL_PY" "$GEN_PY"; do [ -e "$f" ] || die "missing $f"; done
[ "$DRY" = 1 ] || [ -z "$(pgrep -f llama-server)" ] || die "a llama-server is running"
echo "run root $OUT; dev set $EN_ES_DEV; terms $TERMS; arms: $ARMS"
[ "$DRY" = 1 ] || mkdir -p "$OUT"

status=0
for arm in $ARMS; do
    arm_cfg "$arm"; d="$OUT/$arm"; arm_sets "$arm"
    echo "=== $arm ($(date +%H:%M:%S)) sets: ${PENDING[*]:-none}"
    [ "${#SETS[@]}" -gt 0 ] || { echo "nothing to generate for $arm: every output exists"; continue; }
    slog="$d/server.log"; [ -e "$slog" ] && slog="$d/$XLOG"
    [ "$DRY" = 1 ] || mkdir -p "$d"
    limit=(); [ -n "${LIMIT:-}" ] && limit=(--limit "$LIMIT")
    if [ "$KIND" = riva ]; then
        cmd=("$EVAL_PY" -m evals.mt_candidates.riva_translate --es-variant "$VARIANT")
    else
        cmd=("$GEN_PY" -m evals.gen_mt)
    fi
    [ "$PROMPT" = base ] || cmd+=(--prompt-variant "$PROMPT")
    log="$d/gen.log"; [ "$DRY" = 1 ] && log=/dev/null
    run env STARK_SERVER_LOG="$slog" "${cmd[@]}" --serve --server-bin "$SERVER" --model "$MODEL" \
        --port "$PORT" --label "$arm" "${limit[@]}" "${SETS[@]}" 2>&1 | tee -a "$log"
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "FAIL generation for $arm"; status=1; }
    [ "$DRY" = 1 ] && continue
    for _ in $(seq 30); do   # the server is stopped by PID in the generator; wait for the VRAM to fall
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ] && break
        sleep 2
    done
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
done

[ "$SCORE" = 1 ] || { echo "outputs: $OUT"; exit "$status"; }
echo "=== scoring ($(date +%H:%M:%S)) mean over references"
# shellcheck disable=SC2086
run env STARK_MT_DEV_FILES="sermon_en_es=$EN_ES_DEV" "$EVAL_PY" -m evals.rebaseline score --root "$OUT" \
    --control "$CONTROL" --device cuda --ref-agg mean --metrics $METRICS || { echo "FAIL scoring"; status=1; }
[ "$DRY" = 1 ] || nvidia-smi --query-gpu=memory.used --format=csv,noheader   # must fall back before the next job
for arm in $ARMS; do
    [ "$arm" = "$CONTROL" ] || [ "$SKIP_TERMS" = 1 ] && continue
    [ -e "$OUT/$arm/terms_full_report.json" ] && { echo "keep $OUT/$arm/terms_full_report.json"; continue; }
    run "$EVAL_PY" -m evals.terms --items "$TERMS" --system "$OUT/$arm/terms_full.jsonl" \
        --control "$OUT/$CONTROL/terms_full.jsonl" --subset full --out "$OUT/$arm/terms_full_report.json" \
        || { echo "FAIL term report for $arm"; status=1; }
done
echo "outputs: $OUT"
exit "$status"
