#!/usr/bin/env bash
# Screen the existing W17 Whisper adapter (whisper_ablation/W17_mixed_w16) as CT2 under the live decode, paired with
# the production control w16-ct2-live, on the three Eval v2 STT dev sets of the 2026-12-19 re-gate. Not run yet.
# GPU job: the orchestrator runs it through the queue, alone on the GPU. No default changes by this screen.
#
# Steps:
#   1. merge the adapter into the bf16 turbo base and convert to CT2 int8_float16 with the W16 recipe
#      (training/export_ct2.py: merge_adapter_to_bf16, run_ct2_converter, same copy files). Skipped when
#      $W17_CT2/model.bin exists; the sha256 of model.bin and of the source adapter are recorded either way.
#      The merge runs in $TRAIN_PY (peft, no ctranslate2); the converter binary comes from $CUDA_PY's venv.
#   2. run w16-ct2-live (control, re-run) and w17-ct2-live on the same sets and settings as job 100
#      (stride 1, batch 1, --latency-n 100) into one new root, so both arms are paired and the control is re-run.
#   3. A/A: w16 transcripts of this run against the 12-19 root ($AA_ROOT), by id.
#   4. seen/unseen report (evals/seen_report.py, sermon registry): items from sermons that W16 or W17 trained on.
#   5. gate: evals.run --tier screen --task stt, system w17-ct2-live, control w16-ct2-live (the job 100 command).
#      Primary gate: all items. If any item is seen, a second gate on the items unseen by both models is run and is
#      the primary one (the all-items gate is then report-only).
#
# Usage:  scripts/cuda/screen_w17_ct2.sh
#         DRY=1 scripts/cuda/screen_w17_ct2.sh               # print the plan; write and load nothing
#         LIMIT=20 OUT=<new dir> scripts/cuda/screen_w17_ct2.sh   # smoke: LIMIT rows per set, latency-n 5, no gate
# Settings: OUT, LIMIT, W17_CT2, W17_ADAPTER, W17_ADAPTER_SHA, BASE_ID, BASE_CACHE, W16_CT2, AA_ROOT, EVAL_DATA,
#   CUDA_PY, TRAIN_PY, EVAL_PY, STRICT=1 (in DRY mode, die on a missing input instead of warning).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
[ -f /mnt/e/code/stark-env.sh ] && source /mnt/e/code/stark-env.sh

MAIN="${STARK_MAIN:-/mnt/e/code/stark-translate}"          # the checkout with the untracked adapters
VENVS="${VENV_ROOT:-/mnt/e/venvs}"
CUDA_PY="${CUDA_PY:-$VENVS/stark-cuda312/bin/python}"
TRAIN_PY="${TRAIN_PY:-$VENVS/stark-train312/bin/python}"
EVAL_PY="${EVAL_PY:-$VENVS/stark-eval/bin/python}"
EVAL_DATA="${EVAL_DATA:-${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}}"
STT_ROOT="${STT_ROOT:-/mnt/e/data/stt_screen}"
OUT="${OUT:-$STT_ROOT/w17live_${RUN_DATE:-$(date +%Y%m%d)}}"
W17_CT2="${W17_CT2:-$STT_ROOT/models/w17_ct2}"
W17_ADAPTER="${W17_ADAPTER:-$MAIN/whisper_ablation/W17_mixed_w16}"
W17_ADAPTER_SHA="${W17_ADAPTER_SHA:-18d7d19fdf31a80e1bfe72b7758e6ed6668b0a9e64a1580cac382a74bae9988e}"
W16_CT2="${W16_CT2:-${STARK_W16_CT2:-$MAIN/adapters/whisper_turbo_ct2/active}}"
AA_ROOT="${AA_ROOT:-$STT_ROOT/w16live_20261219/w16-ct2-live}"
BASE_ID="${BASE_ID:-openai/whisper-large-v3-turbo}"
BASE_CACHE="${BASE_CACHE:-/mnt/d/Data/stt-data/cache/hub}"   # holds models--openai--whisper-large-v3-turbo (offline)
QUANT="int8_float16"                                         # export_manifest.json of W16_mixed_w7
LATENCY_N=100
DRY="${DRY:-0}"; LIMIT="${LIMIT:-}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# name:set path (the names job 100 used: <set dir>_<set stem>)
SETS=("dev_fresh_dev:$EVAL_DATA/stt_en/dev_fresh/dev.jsonl"
      "stt_es_fleurs_dev:$EVAL_DATA/stt_es/fleurs_dev.jsonl"
      "stt_es_common_voice_dev:$EVAL_DATA/stt_es/common_voice_dev.jsonl")

die() { echo "$*" >&2; exit 2; }
run() { if [ "$DRY" = 1 ]; then printf '    $'; printf ' %q' "$@"; printf '\n'; else "$@"; fi; }
need() {  # preflight: a missing input is fatal, or only a warning in a DRY plan (STRICT=1 makes it fatal)
    if [ -e "$1" ]; then return 0; fi
    if [ "$DRY" = 1 ] && [ "${STRICT:-0}" != 1 ]; then echo "WARN missing (would fail the real run): $1"; else die "missing $1"; fi
}

# Preflight: every check runs before any GPU work.
if [ -e "$OUT/w17-ct2-live" ] || [ -e "$OUT/w16-ct2-live" ]; then die "refusing to overwrite: $OUT has an arm dir; set OUT to a new dir"; fi
need "$W17_ADAPTER/adapter_model.safetensors"; need "$W17_ADAPTER/adapter_config.json"
need "$BASE_CACHE/models--${BASE_ID//\//--}/snapshots"
need "$W16_CT2/model.bin"
for kv in "${SETS[@]}"; do need "${kv#*:}"; done
for kv in "${SETS[@]}"; do need "$AA_ROOT/w16-ct2-live__${kv%%:*}.jsonl"; done
if [ -e "$W17_ADAPTER/adapter_model.safetensors" ]; then
    got=$(sha256sum "$W17_ADAPTER/adapter_model.safetensors" | cut -d' ' -f1)
    [ "$got" = "$W17_ADAPTER_SHA" ] || die "adapter sha256 $got differs from the expected $W17_ADAPTER_SHA"
fi
if [ "$DRY" != 1 ]; then
    for f in "$CUDA_PY" "$TRAIN_PY" "$EVAL_PY"; do [ -x "$f" ] || die "missing $f"; done
    [ -x "$(dirname "$CUDA_PY")/ct2-transformers-converter" ] || die "no ct2-transformers-converter next to $CUDA_PY"
    "$TRAIN_PY" -c "import peft, transformers, accelerate" || die "$TRAIN_PY lacks peft/transformers/accelerate"
    "$CUDA_PY" -c "import ctranslate2, faster_whisper" || die "$CUDA_PY lacks ctranslate2/faster_whisper"
    free_gb=$(df -BG --output=avail "$STT_ROOT" | tail -1 | tr -dc 0-9)
    [ "$free_gb" -ge 8 ] || die "only ${free_gb} GB free on $STT_ROOT (the merge and conversion need about 5)"
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 1500 ] || die "the GPU is in use (${used} MiB): run this job alone"
    mkdir -p "$OUT"
fi
echo "run root $OUT; W17 adapter $W17_ADAPTER; W17 CT2 $W17_CT2; W16 CT2 $W16_CT2; quantization $QUANT; limit ${LIMIT:-none}"

# 1. merge and convert (the W16 recipe), or reuse; always record the hashes.
if [ -e "$W17_CT2/model.bin" ]; then
    echo "keep converted $W17_CT2"
else
    run env HF_HUB_OFFLINE=1 HF_HUB_CACHE="$BASE_CACHE" PATH="$(dirname "$CUDA_PY"):$PATH" \
        "$TRAIN_PY" - "$BASE_ID" "$W17_ADAPTER" "$W17_CT2" "$QUANT" <<'PY'
import sys
import tempfile
from pathlib import Path

from training import export_ct2 as ex

base, adapter, out, quant = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
out.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix="w17_merged_", dir=str(out.parent)) as tmp:
    ex.merge_adapter_to_bf16(base, adapter, Path(tmp))
    ex.run_ct2_converter(Path(tmp), out, quant, ex.WHISPER_COPY_FILES)
ex.write_manifest(out, base, adapter, quant, None)
PY
fi
if [ "$DRY" = 1 ]; then echo "    (would record sha256 of $W17_CT2/model.bin and $W17_ADAPTER/adapter_model.safetensors in $OUT/build.json)"; else
    [ -e "$W17_CT2/model.bin" ] || die "conversion left no model.bin"
    snap=$(find "$BASE_CACHE/models--${BASE_ID//\//--}/snapshots" -mindepth 1 -maxdepth 1 -printf "%f\n" | head -1)
    printf '{"w17_model_bin_sha256": "%s", "w17_adapter_sha256": "%s", "w16_model_bin_sha256": "%s", "base_id": "%s", "base_snapshot": "%s", "quantization": "%s"}\n' \
        "$(sha256sum "$W17_CT2/model.bin" | cut -d' ' -f1)" "$W17_ADAPTER_SHA" "$(sha256sum "$W16_CT2/model.bin" | cut -d' ' -f1)" \
        "$BASE_ID" "$snap" "$QUANT" | tee "$OUT/build.json"
fi

# 1b. toolchain check (report only): re-export W16 from its adapter with this same merge path and compare model.bin.
#     If the sha differs from production, the W17-vs-W16 comparison carries a toolchain confound; the read-out says so.
W16_ADAPTER="${W16_ADAPTER:-$MAIN/whisper_ablation/W16_mixed_w7}"
W16_RE="${W16_RE:-$STT_ROOT/models/w16_ct2_reexport}"
if [ -n "$LIMIT" ]; then echo "smoke: no W16 re-export"; elif [ -e "$W16_RE/model.bin" ]; then echo "keep $W16_RE"; else
    run env HF_HUB_OFFLINE=1 HF_HUB_CACHE="$BASE_CACHE" PATH="$(dirname "$CUDA_PY"):$PATH" \
        "$TRAIN_PY" - "$BASE_ID" "$W16_ADAPTER" "$W16_RE" "$QUANT" <<'PY2'
import sys
import tempfile
from pathlib import Path

from training import export_ct2 as ex

base, adapter, out, quant = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
out.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix="w16_merged_", dir=str(out.parent)) as tmp:
    ex.merge_adapter_to_bf16(base, adapter, Path(tmp))
    ex.run_ct2_converter(Path(tmp), out, quant, ex.WHISPER_COPY_FILES)
PY2
fi
if [ "$DRY" != 1 ] && [ -z "$LIMIT" ]; then
    a=$(sha256sum "$W16_RE/model.bin" | cut -d' ' -f1); b=$(sha256sum "$W16_CT2/model.bin" | cut -d' ' -f1)
    if [ "$a" = "$b" ]; then echo "TOOLCHAIN W16 re-export model.bin identical ($a)"; else echo "TOOLCHAIN W16 re-export model.bin DIFFERS ($a vs production $b)"; fi
fi

# 2. both arms, same sets and settings as job 100.
lim=(); lat=(--latency-n "$LATENCY_N")
if [ -n "$LIMIT" ]; then lim=(--limit "$LIMIT"); lat=(--latency-n 5); fi
for arm in w16-ct2-live w17-ct2-live; do
    path="$W16_CT2"; var=STARK_W16_CT2; [ "$arm" = w17-ct2-live ] && { path="$W17_CT2"; var=STARK_W17_CT2; }
    for kv in "${SETS[@]}"; do
        name="${kv%%:*}"; set="${kv#*:}"
        echo "=== $arm $name $(date +%T)"
        run env "$var=$path" "$CUDA_PY" -m evals.run_stt_screen --candidate "$arm" --set "$set" --name "$name" \
            --out "$OUT/$arm" --device cuda "${lat[@]}" "${lim[@]}" || echo "FAIL $arm $name"
    done
done

# 3. A/A: the re-run control against the 12-19 transcripts (a mismatch is reported, not fatal).
for kv in "${SETS[@]}"; do
    name="${kv%%:*}"
    [ -z "$LIMIT" ] || break  # a smoke run covers LIMIT rows only: no A/A
    echo "=== A/A w16-ct2-live $name"
    run env CUDA_VISIBLE_DEVICES= "$EVAL_PY" -m evals.seen_report identity \
        "$OUT/w16-ct2-live/w16-ct2-live__$name.jsonl" "$AA_ROOT/w16-ct2-live__$name.jsonl" || echo "A/A DIFFERS $name"
done

# 4. seen/unseen per set.
args=(); for kv in "${SETS[@]}"; do args+=(--set "${kv%%:*}=${kv#*:}"); done
run env CUDA_VISIBLE_DEVICES= "$EVAL_PY" -m evals.seen_report seen "${args[@]}" --out "$OUT/seen_unseen.json" \
    --ids-dir "$OUT/seen"

# 5. gates (CPU).
if [ -n "$LIMIT" ]; then echo "smoke: no gate. outputs: $OUT"; exit 0; fi
gate() {  # name, set file, system jsonl, control jsonl, scores dir
    run env CUDA_VISIBLE_DEVICES= "$EVAL_PY" -m evals.run --tier screen --task stt --set "$2" \
        --system "$3" --control "$4" \
        --system-summary "$OUT/w17-ct2-live/w17-ct2-live__$1.summary.json" \
        --control-summary "$OUT/w16-ct2-live/w16-ct2-live__$1.summary.json" --out "$5" || echo "FAIL gate $1"
}
any_seen=0
for kv in "${SETS[@]}"; do
    name="${kv%%:*}"; w16="$OUT/w16-ct2-live"
    gate "$name" "$w16/w16-ct2-live__$name.set.jsonl" "$OUT/w17-ct2-live/w17-ct2-live__$name.jsonl" \
        "$w16/w16-ct2-live__$name.jsonl" "$OUT/scores/w17-ct2-live__$name"
    if [ "$DRY" = 1 ]; then echo "    (if the set has seen items: gate on the unseen items to $OUT/scores/w17-ct2-live__${name}__unseen)"; continue; fi
    seen_n=$("$EVAL_PY" -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]]['seen_either'])" "$OUT/seen_unseen.json" "$name")
    [ "$seen_n" -gt 0 ] || continue
    any_seen=1
    ids="$OUT/seen/$name.unseen_ids.txt"; sub="$OUT/unseen/$name"; mkdir -p "$sub"
    for f in "$w16/w16-ct2-live__$name.set.jsonl" "$OUT/w17-ct2-live/w17-ct2-live__$name.jsonl" "$w16/w16-ct2-live__$name.jsonl"; do
        "$EVAL_PY" -m evals.seen_report filter --in "$f" --ids "$ids" --out "$sub/$(basename "$f")"
    done
    gate "$name" "$sub/w16-ct2-live__$name.set.jsonl" "$sub/w17-ct2-live__$name.jsonl" "$sub/w16-ct2-live__$name.jsonl" \
        "$OUT/scores/w17-ct2-live__${name}__unseen"
done
if [ "$DRY" = 1 ]; then echo "primary gate: decided after the seen report (all items when no item is seen, else the unseen-by-both gate)"
elif [ "$any_seen" = 1 ]; then echo "PRIMARY: the __unseen gates (some items come from sermons W16 or W17 trained on); the all-items gates are report-only"
else echo "PRIMARY: the all-items gates (no item comes from a sermon W16 or W17 trained on; see seen_unseen.json)"; fi
echo "outputs: $OUT"; echo "done $(date +%T)"
