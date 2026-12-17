#!/usr/bin/env bash
# Sequential GPU queue runner. It never starts two GPU jobs at once.
#
#   scripts/cuda/gpu_queue.sh            # run until STOP file exists
#   ONCE=1 scripts/cuda/gpu_queue.sh     # leave when every line has a status (for tests)
#
# Queue file: one shell command per line (default /mnt/e/tmp/gpu_queue/queue.txt).
# Blank lines and lines that start with # are ignored. The runner reads the file again
# before each job, so you can append a line while it runs (use `echo "cmd" >> queue.txt`).
# Line numbers are the job numbers, so only append: do not edit or delete a line.
#
# For job n the runner writes in $LOG_DIR (default /mnt/e/logs/gpu_queue):
#   n.cmd      the command line
#   n.log      stdout and stderr of the command
#   n.running  while it runs (holds the start time)
#   n.done     the command exited 0 (holds the exit code and seconds)
#   n.failed   the command exited non-zero (holds the exit code and seconds)
# A line that has n.done or n.failed is not run again, so a restart of the runner is safe.
# A failed job does not stop the queue: the next line runs.
#
# Before each job the runner waits until the GPU is free: no llama-server, no training or
# evaluation process (pattern BUSY_PATTERN), no row in `nvidia-smi --query-compute-apps`
# (WSL often shows none), and GPU memory used at most IDLE_MAX_MIB (0 turns that check off).
# GPU_BUSY_CMD, when set, replaces the whole check: exit 0 means busy (used by the tests).
#
# Stop: `touch $QUEUE_DIR/STOP`. The runner leaves after the current job.

set -uo pipefail

QUEUE_DIR="${QUEUE_DIR:-/mnt/e/tmp/gpu_queue}"
QUEUE_FILE="${QUEUE_FILE:-$QUEUE_DIR/queue.txt}"
LOG_DIR="${LOG_DIR:-/mnt/e/logs/gpu_queue}"
POLL="${POLL:-20}"
IDLE_MAX_MIB="${IDLE_MAX_MIB:-2500}"
BUSY_PATTERN="${BUSY_PATTERN:-llama-server|train_gemma4|export_gguf|evals\.gen_mt|evals\.run|evals\.rebaseline|run_stt_screens}"
ONCE="${ONCE:-0}"

mkdir -p "$QUEUE_DIR" "$LOG_DIR"
touch "$QUEUE_FILE"

say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

gpu_busy() {
    if [ -n "${GPU_BUSY_CMD:-}" ]; then bash -c "$GPU_BUSY_CMD" >/dev/null 2>&1; return $?; fi
    [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && return 0
    pgrep -f "$BUSY_PATTERN" >/dev/null 2>&1 && return 0
    if [ "$IDLE_MAX_MIB" -gt 0 ]; then
        local used
        used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)"
        [ -n "$used" ] && [ "$used" -gt "$IDLE_MAX_MIB" ] && return 0
    fi
    return 1
}

# next_job: print "<n><TAB><command>" for the first line without a status file, else nothing.
next_job() {
    local n=0 line
    while IFS= read -r line || [ -n "$line" ]; do
        n=$((n + 1))
        case "$line" in ''|\#*|[[:space:]]*\#*) continue ;; esac
        [ -z "${line//[[:space:]]/}" ] && continue
        [ -e "$LOG_DIR/$n.done" ] || [ -e "$LOG_DIR/$n.failed" ] && continue
        printf '%s\t%s\n' "$n" "$line"
        return 0
    done < "$QUEUE_FILE"
    return 1
}

CHILD=""
on_term() { [ -n "$CHILD" ] && kill "$CHILD" 2>/dev/null; exit 143; }
trap on_term INT TERM

while :; do
    [ -e "$QUEUE_DIR/STOP" ] && { say "STOP file found, leaving"; break; }
    job="$(next_job)" || job=""
    if [ -z "$job" ]; then
        [ "$ONCE" = 1 ] && { say "queue empty, leaving (ONCE=1)"; break; }
        sleep "$POLL"; continue
    fi
    n="${job%%$'\t'*}"; cmd="${job#*$'\t'}"
    if gpu_busy; then
        say "job $n waits: GPU is busy"
        sleep "$POLL"; continue
    fi
    printf '%s\n' "$cmd" > "$LOG_DIR/$n.cmd"
    date -Is > "$LOG_DIR/$n.running"
    say "job $n start: $cmd"
    t0=$SECONDS
    bash -c "$cmd" > "$LOG_DIR/$n.log" 2>&1 &
    CHILD=$!
    wait "$CHILD"; rc=$?
    CHILD=""
    secs=$((SECONDS - t0))
    rm -f "$LOG_DIR/$n.running"
    if [ "$rc" -eq 0 ]; then
        printf 'exit=0 seconds=%s\n' "$secs" > "$LOG_DIR/$n.done"
        say "job $n done in ${secs} s"
    else
        printf 'exit=%s seconds=%s\n' "$rc" "$secs" > "$LOG_DIR/$n.failed"
        say "job $n FAILED (exit $rc) after ${secs} s; next line follows"
    fi
    sleep 2   # let the driver release the GPU memory before the next check
done
