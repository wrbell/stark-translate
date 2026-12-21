#!/usr/bin/env bash
# One overnight Gemma 4 SFT arm, end to end: train, merge, GGUF, Q4, generate, screen, judge.
#
#   scripts/cuda/overnight_sft_chain.sh <arm> [--dry-run]
#
# Arms:
#   e4b_sft_v3      google/gemma-4-E4B-it, SFT v3 mix, Q4_K_M, control = e4b_q4km_v120
#   e2b_sft_v3      google/gemma-4-E2B-it, SFT v3 mix, Q4_K_M, control = e2b_q4km_v120
#   e4b_qat_sft_v3  google/gemma-4-E4B-it-qat-q4_0-unquantized, Q4_0, control = e4b_qat_v120
#   e2b_qat_sft_v3  google/gemma-4-E2B-it-qat-q4_0-unquantized, Q4_0, control = e2b_qat_v120
#   e4b_sft_v4a     the e4b_sft_v3 recipe without the verse rows (sft_v4a_mix.json), Q4_K_M, control = e4b_q4km_v120
#
# Steps (each one writes a marker in $RUN/.done, so a rerun skips finished steps):
#   preflight  venvs, tools, weights, free disk, GPU free
#   data       training.materialize_mix: sha256, two-judge approval check, verse sample
#   train      training/train_gemma4.py (Unsloth QLoRA, --require-approved)
#   export     training/export_gguf.py: merge to bf16, GGUF f16, quantize (v1.2.0 tools)
#   cleanup    delete the merged bf16 checkpoint and the f16 GGUF
#   gen        python -m evals.gen_mt through llama-server v1.2.0 (the script stops it by PID)
#   screen     python -m evals.run --tier screen --run-judges against the base arm
#   summary    $RUN/summary.json
#
# Environment (all optional):
#   RUN_DATE     date in the run directory name          [today, YYYYMMDD]
#   RUN_ROOT     parent of the run directory             [/mnt/e/data/sft_runs]
#   JUDGE_ARGS   extra arguments for evals.run, for example
#                "--judge-split gemini,terra --judge-overlap 0.2". The default judges are
#                used when it is empty. The script never names a judge.
#   TRAIN_PY     training venv python                    [/mnt/e/venvs/stark-train312/bin/python]
#   EVAL_PY      scoring python (evals.run)              [/mnt/e/venvs/stark-eval/bin/python]
#   GEN_PY       python for evals.gen_mt                 [$STARK_DEV_VENV/bin/python]
#   LLAMA_DIR    llama.cpp v1.2.0 tree                   [/mnt/e/build/llama.cpp-v1.2.0]
#   MIN_FREE_GB  least free disk on the RUN_ROOT filesystem [45]
#   STOP_AFTER   stop with exit 0 after this step (preflight|data|train|export|cleanup|gen|screen);
#                for example cleanup stops once the GGUF exists, before gen and screen   [run all steps]
#   MIX          mix manifest                            [training/configs/sft_v3_mix.json; v4a: sft_v4a_mix.json]
#   SKIP_GPU_CHECK=1  skip the "no other GPU process" check (the queue runner already did it)
#   EPOCHS, LR, LORA_R, LORA_ALPHA, PDBS, GRAD_ACCUM, MAX_SEQ   training settings (defaults below)
#
# The script loads a model only in the train, export and gen/screen steps. --dry-run loads none.
# It exits non-zero at the first error and prints "FAILED step=<name>".

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ARM="${1:-}"
DRY=0
[ "${2:-}" = "--dry-run" ] && DRY=1

usage() { echo "usage: $0 <e4b_sft_v3|e2b_sft_v3|e4b_qat_sft_v3|e2b_qat_sft_v3|e4b_sft_v4a> [--dry-run]" >&2; }

HUB="${HF_HUB_CACHE:-/mnt/e/cache/hf/hub}"
EVAL_DATA="${STARK_EVAL_DATA:-/mnt/e/data/eval_v2}"
RUNS_ROOT="$EVAL_DATA/runs/rebaseline_20261216"
# Sermon en-es is screened on dev v2 (EN_ES_DEV) and the terms on the full non-test subset. Those controls come
# from scripts/cuda/gen_dev_v2_and_terms.sh; scripture keeps the old controls.
RUNS_V2="${RUNS_V2:-$EVAL_DATA/runs/dev_v2_20261217}"
EN_ES_DEV="${EN_ES_DEV:-dev_v2.jsonl}"
TERMS="${TERMS:-$EVAL_DATA/terms/terms_v1.1.jsonl}"
# Pinned revisions (checked 2026-12-16).
REV_E4B=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c
REV_E2B=4adf15748de9e1a0097b6274cee9c15836c41c37
REV_E4B_QAT=476025a01dbf99361c062bbeca3d6a76bb4c4566
REV_E2B_QAT=6befbaca7398925921802abd1f277b495b78b738

case "$ARM" in
    e4b_sft_v3)     REPO_ID=google/gemma-4-E4B-it; REV=$REV_E4B; QTYPE=Q4_K_M; CONTROL=e4b_q4km_v120 ;;
    e2b_sft_v3)     REPO_ID=google/gemma-4-E2B-it; REV=$REV_E2B; QTYPE=Q4_K_M; CONTROL=e2b_q4km_v120 ;;
    e4b_qat_sft_v3) REPO_ID=google/gemma-4-E4B-it-qat-q4_0-unquantized; REV=$REV_E4B_QAT; QTYPE=Q4_0; CONTROL=e4b_qat_v120 ;;
    e2b_qat_sft_v3) REPO_ID=google/gemma-4-E2B-it-qat-q4_0-unquantized; REV=$REV_E2B_QAT; QTYPE=Q4_0; CONTROL=e2b_qat_v120 ;;
    e4b_sft_v4a)    REPO_ID=google/gemma-4-E4B-it; REV=$REV_E4B; QTYPE=Q4_K_M; CONTROL=e4b_q4km_v120; MIX_DEFAULT=sft_v4a_mix.json ;;
    *) usage; exit 2 ;;
esac
STOP_AFTER="${STOP_AFTER:-}"
case "$STOP_AFTER" in
    ""|preflight|data|train|export|cleanup|gen|screen) ;;
    *) echo "ERROR: STOP_AFTER=$STOP_AFTER is not a step (preflight data train export cleanup gen screen)" >&2; exit 2 ;;
esac
# The E4B Q4_K_M arm is also screened (without judges) against the old pin control.
EXTRA_CONTROL=""
case "$ARM" in e4b_sft_v3|e4b_sft_v4a) EXTRA_CONTROL=control_e4b_q4km_b9022 ;; esac

BASE_DIR="$HUB/models--${REPO_ID//\//--}/snapshots/$REV"
RUN_DATE="${RUN_DATE:-$(date +%Y%m%d)}"
RUN_ROOT="${RUN_ROOT:-/mnt/e/data/sft_runs}"
RUN="$RUN_ROOT/${RUN_DATE}_${ARM}"
# The disk check measures the filesystem of RUN_ROOT: its nearest existing parent while it is not made yet.
DISK_PATH="$RUN_ROOT"
while [ ! -d "$DISK_PATH" ] && [ "$DISK_PATH" != / ]; do DISK_PATH="$(dirname "$DISK_PATH")"; done
TRAIN_PY="${TRAIN_PY:-/mnt/e/venvs/stark-train312/bin/python}"
EVAL_PY="${EVAL_PY:-/mnt/e/venvs/stark-eval/bin/python}"
GEN_PY="${GEN_PY:-${STARK_DEV_VENV:-/mnt/e/venvs/stark-dev312}/bin/python}"
LLAMA_DIR="${LLAMA_DIR:-/mnt/e/build/llama.cpp-v1.2.0}"
MIN_FREE_GB="${MIN_FREE_GB:-45}"
JUDGE_ARGS="${JUDGE_ARGS:-}"
# QLoRA settings that fit 16 GB: the repo recipe (docs/agents/training.md, run_gemma4_e4b_domain_sft.sh).
EPOCHS="${EPOCHS:-2}"; LR="${LR:-2e-4}"; LORA_R="${LORA_R:-8}"; LORA_ALPHA="${LORA_ALPHA:-8}"
PDBS="${PDBS:-2}"; GRAD_ACCUM="${GRAD_ACCUM:-8}"; MAX_SEQ="${MAX_SEQ:-1024}"
GGUF="$RUN/model-${QTYPE,,}.gguf"
MIX="${MIX:-$REPO/training/configs/${MIX_DEFAULT:-sft_v3_mix.json}}"
PORT="${PORT:-8093}"

DONE="$RUN/.done"
LOGS="$RUN/logs"
FAILED_STEP=""

say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

# run: print the command in a dry run, run it otherwise.
run() {
    if [ "$DRY" = 1 ]; then printf '    $'; printf ' %q' "$@"; printf '\n'; return 0; fi
    "$@"
}

# Kill any llama-server of this run by PID. The model path is unique to the run.
kill_servers() {
    local pids
    pids="$(pgrep -f "llama-server.*$RUN" || true)"
    [ -n "$pids" ] && kill $pids 2>/dev/null
    return 0
}

write_summary() {
    local status="$1"
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$RUN"
    "$GEN_PY" -I - "$RUN" "$ARM" "$status" "$FAILED_STEP" "$REPO_ID" "$REV" "$QTYPE" "$CONTROL" "$GGUF" <<'PY' || true
import json, os, sys, time
from pathlib import Path

run, arm, status, failed, repo_id, rev, qtype, control, gguf = sys.argv[1:10]
r = Path(run)


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


summary = {"arm": arm, "status": status, "failed_step": failed or None, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "base": {"repo": repo_id, "revision": rev}, "qtype": qtype, "control": control, "run_dir": run}
steps = {}
tsv = r / "steps.tsv"
if tsv.exists():
    for line in tsv.read_text().splitlines():
        name, secs, rc = line.split("\t")
        steps[name] = {"seconds": int(secs), "exit": int(rc)}
summary["steps"] = steps
tm = load(r / "adapter" / "training_manifest.json")
if tm:
    summary["train"] = {"final_loss": tm["results"]["final_loss"], "config": tm["config"], "adapter_sha256": tm.get("adapter_sha256")}
g = Path(gguf)
if g.exists():
    summary["gguf"] = {"path": gguf, "bytes": g.stat().st_size}
gen = load(r / "gen" / "meta.json")
if gen:
    summary["gen"] = {"vram_peak_gb": gen.get("vram_peak_gb"), "server_build": gen.get("server_build"),
                      "model_sha256": gen.get("model_sha256"), "sets": gen.get("sets")}
screens = {}
for d in sorted((r / "screen").glob("*")) if (r / "screen").exists() else []:
    rep = load(d / "report.json")
    if rep:
        screens[d.name] = {"verdict": rep["gate"]["verdict"], "judge": rep.get("judge")}
summary["screen"] = screens
(r / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"wrote {r / 'summary.json'}")
PY
}

on_exit() {
    local rc=$?
    kill_servers
    if [ "$DRY" = 0 ] && [ -d "$RUN" ]; then
        if [ $rc -ne 0 ]; then
            echo "FAILED step=${FAILED_STEP:-unknown} arm=$ARM rc=$rc (log: $LOGS/${FAILED_STEP:-}.log)" >&2
            write_summary failed
        fi
    fi
}
trap on_exit EXIT
trap 'exit 130' INT TERM

# step <name> <function>: log to $LOGS/<name>.log, skip when the marker exists, stop on error.
step() {
    local name="$1" fn="$2" t0 rc
    if [ "$DRY" = 1 ]; then say "step $name"; "$fn"; stop_check "$name"; return 0; fi
    if [ -e "$DONE/$name" ]; then say "step $name: done earlier, skipped"; stop_check "$name"; return 0; fi
    say "step $name: start (log $LOGS/$name.log)"
    FAILED_STEP="$name"
    t0=$SECONDS
    "$fn" > "$LOGS/$name.log" 2>&1
    rc=$?
    printf '%s\t%s\t%s\n' "$name" "$((SECONDS - t0))" "$rc" >> "$RUN/steps.tsv"
    if [ $rc -ne 0 ]; then
        tail -n 15 "$LOGS/$name.log" >&2
        exit "$rc"
    fi
    touch "$DONE/$name"
    FAILED_STEP=""
    say "step $name: ok in $((SECONDS - t0)) s"
    stop_check "$name"
}

# stop_check <name>: STOP_AFTER=<name> ends the chain here with exit 0.
stop_check() {
    [ "$STOP_AFTER" = "$1" ] || return 0
    say "stopping after step $1 (STOP_AFTER=$STOP_AFTER)"
    [ "$DRY" = 1 ] || write_summary "stopped_after_$1"
    exit 0
}

die() { echo "ERROR: $*" >&2; exit 3; }

# ---------------------------------------------------------------- steps

s_preflight() {
    [ "$DRY" = 1 ] && { echo "    check: $TRAIN_PY $EVAL_PY $GEN_PY, $LLAMA_DIR/build/bin/{llama-server,llama-quantize}, $BASE_DIR, evals/gen_mt.py, controls $CONTROL ${EXTRA_CONTROL}, free disk >= $MIN_FREE_GB GB on $DISK_PATH, no other GPU process"; return 0; }
    local f
    for f in "$TRAIN_PY" "$EVAL_PY" "$GEN_PY" "$LLAMA_DIR/build/bin/llama-server" "$LLAMA_DIR/build/bin/llama-quantize" \
             "$LLAMA_DIR/convert_hf_to_gguf.py" "$MIX" "$REPO/evals/gen_mt.py" "$REPO/evals/run.py"; do
        [ -e "$f" ] || die "missing $f"
    done
    [ -f "$BASE_DIR/config.json" ] || die "base weights not in the HF cache: $BASE_DIR"
    local c
    for c in "$CONTROL" $EXTRA_CONTROL; do
        [ -f "$RUNS_ROOT/$c/scripture.jsonl" ] || die "control arm missing: $RUNS_ROOT/$c"
        [ -f "$RUNS_V2/$c/sermon_en_es.jsonl" ] && [ -f "$RUNS_V2/$c/terms_full.jsonl" ] \
            || die "control has no dev v2 or full-term outputs: $RUNS_V2/$c (run scripts/cuda/gen_dev_v2_and_terms.sh)"
    done
    local free
    free="$(df -BG --output=avail "$DISK_PATH" | tail -1 | tr -dc 0-9)"
    [ "$free" -ge "$MIN_FREE_GB" ] || die "only $free GB free on $DISK_PATH, need $MIN_FREE_GB"
    if [ "${SKIP_GPU_CHECK:-0}" != 1 ]; then
        [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || die "another GPU process is running"
        pgrep -f llama-server >/dev/null && die "a llama-server is running"
    fi
    "$TRAIN_PY" -c "import unsloth, trl, peft, bitsandbytes, datasets" 2>&1 | tail -n 3 || true
    echo "preflight ok: free=${free} GB"
}

s_data() {
    if [ "$DRY" = 1 ]; then run env -C "$REPO" "$TRAIN_PY" -m training.materialize_mix --mix "$MIX" --out-dir "$RUN/data"; return 0; fi
    env -C "$REPO" "$TRAIN_PY" -m training.materialize_mix --mix "$MIX" --out-dir "$RUN/data" > "$RUN/data/materialize.json" || return 1
    cat "$RUN/data/materialize.json"
}

data_json() { # data_json <component>
    "$TRAIN_PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["components"][sys.argv[2]]["path"])' "$RUN/data/materialize.json" "$1"
}

s_train() {
    local sermon verse gloss verse_args=()
    if [ "$DRY" = 1 ]; then sermon=SERMON.jsonl; verse=VERSE.jsonl; gloss=GLOSS.jsonl
    else sermon="$(data_json sermon_pairs_train_v3)"; gloss="$(data_json glossary_pairs_v3)"; fi
    # A mix without a verse component (v4a) trains without --verse-pairs.
    if python3 -I -c 'import json,sys; sys.exit(0 if any(c["name"] == "verse_pairs_train_v3" for c in json.load(open(sys.argv[1]))["components"]) else 1)' "$MIX"; then
        [ "$DRY" = 1 ] || verse="$(data_json verse_pairs_train_v3)"
        verse_args=(--verse-pairs "$verse")
    fi
    local records  # approval records come from the mix, so they always match the pairs
    records="$(python3 -I -c 'import json,sys; print(next(c["records"] for c in json.load(open(sys.argv[1]))["components"] if c["name"] == "sermon_pairs_train_v3"))' "$MIX")" || return 1
    run env -C "$REPO" "$TRAIN_PY" training/train_gemma4.py --base "$BASE_DIR" --output "$RUN/adapter" \
        --sermon-pairs "$sermon" --require-approved --approval-records "$records" \
        "${verse_args[@]}" --glossary-pairs "$gloss" \
        --epochs "$EPOCHS" --lr "$LR" --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" \
        --per-device-batch-size "$PDBS" --grad-accum "$GRAD_ACCUM" --max-seq-length "$MAX_SEQ" --packing
}

s_export() {
    run env -C "$REPO" "$TRAIN_PY" training/export_gguf.py --adapter "$RUN/adapter" --base "$BASE_DIR" \
        --output "$GGUF" --qtype "$QTYPE" --merged-dir "$RUN/merged" --llama-cpp-dir "$LLAMA_DIR"
}

s_cleanup() {
    [ -s "$GGUF" ] || [ "$DRY" = 1 ] || die "no GGUF at $GGUF; the merged checkpoint stays"
    run rm -rf "$RUN/merged" "${GGUF%.gguf}.f16.gguf"
}

s_gen() {
    [ "$DRY" = 1 ] || mkdir -p "$RUN/gen"
    STARK_SERVER_LOG="$RUN/logs/llama-server.log" run env -C "$REPO" PYTHONPATH="$REPO" "$GEN_PY" -m evals.gen_mt \
        --serve --server-bin "$LLAMA_DIR/build/bin/llama-server" --model "$GGUF" --port "$PORT" --label "$ARM" \
        --set "$EVAL_DATA/mt_sermon_en_es/$EN_ES_DEV" --out "$RUN/gen/sermon_en_es.jsonl" \
        --set "$EVAL_DATA/mt_scripture/dev.jsonl" --out "$RUN/gen/scripture.jsonl" \
        --set "$TERMS" --out "$RUN/gen/terms_full.jsonl"
    kill_servers
}

# screen_one <control> <set name> <data dir> <judges: yes|no> <terms: yes|no>
screen_one() {
    local ctrl="$1" set="$2" dir="$3" judges="$4" terms="$5" out args devf=dev.jsonl root="$RUNS_ROOT"
    [ "$set" = sermon_en_es ] && { devf="$EN_ES_DEV"; root="$RUNS_V2"; }
    out="$RUN/screen/${ctrl}__${set}"
    [ "$DRY" = 1 ] || mkdir -p "$out"
    args=(--tier screen --task mt --device cuda --set "$EVAL_DATA/$dir/$devf"
          --system "$RUN/gen/$set.jsonl" --control "$root/$ctrl/$set.jsonl" --out "$out")
    [ "$terms" = yes ] && args+=(--terms-system "$RUN/gen/terms_full.jsonl" --terms-control "$root/$ctrl/terms_full.jsonl"
                                 --terms-items "$TERMS" --term-subset full)
    # JUDGE_ARGS holds several words. No judge alias is named here.
    if [ "$judges" = yes ]; then
        local ja=()
        read -ra ja <<< "$JUDGE_ARGS"
        args+=(--run-judges "${ja[@]}")
    fi
    # A failed gate returns 1 too, so a missing report.json marks the real error.
    run env -C "$REPO" PYTHONPATH="$REPO" "$EVAL_PY" -m evals.run "${args[@]}" || true
    [ "$DRY" = 1 ] || [ -s "$out/report.json" ] || die "evals.run wrote no report for $ctrl $set"
}

s_screen() {
    screen_one "$CONTROL" sermon_en_es mt_sermon_en_es yes yes
    screen_one "$CONTROL" scripture mt_scripture yes no
    if [ -n "$EXTRA_CONTROL" ]; then
        screen_one "$EXTRA_CONTROL" sermon_en_es mt_sermon_en_es no yes
        screen_one "$EXTRA_CONTROL" scripture mt_scripture no no
    fi
}

s_summary() { write_summary ok; }

# ---------------------------------------------------------------- main

if [ "$DRY" = 1 ]; then
    say "DRY RUN arm=$ARM run_dir=$RUN base=$REPO_ID@$REV qtype=$QTYPE control=$CONTROL extra_control=${EXTRA_CONTROL:-none}"
    say "judge args: ${JUDGE_ARGS:-<default judges>}"
else
    mkdir -p "$DONE" "$LOGS" "$RUN/data"
    say "arm=$ARM run_dir=$RUN base=$REPO_ID@$REV qtype=$QTYPE control=$CONTROL"
fi
step preflight s_preflight
step data s_data
step train s_train
step export s_export
step cleanup s_cleanup
step gen s_gen
step screen s_screen
if [ "$DRY" = 1 ]; then say "step summary"; echo "    write $RUN/summary.json"; else s_summary; say "arm $ARM finished: $RUN/summary.json"; fi
