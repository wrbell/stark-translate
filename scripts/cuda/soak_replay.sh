#!/usr/bin/env bash
# CUDA --audio-file replay soak (backlog soak-2h-replay): one WAV through dry_run_ab.py at 1x speed,
# with a background sampler (RSS, GPU memory, threads, fds) and --telemetry. Report it with
# `python tools/soak_report.py $OUT`.
#
# NOT YET EXECUTED ON HARDWARE. Uses the GPU for the whole run. Run it in the orchestrator's GPU
# window, from a repo checkout, with no other GPU job. It never builds audio:
# scripts/cuda/make_soak_audio.py builds SOAK_AUDIO from sources the orchestrator picks.
#
# Usage: SOAK_AUDIO=/path/soak.wav OUT=/mnt/e/data/soak_20261221 scripts/cuda/soak_replay.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${ROOT}"

VENV="${VENV:-/mnt/e/venvs/stark-cuda312}"
PY="${PYTHON:-$VENV/bin/python}"
SOAK_AUDIO="${SOAK_AUDIO:-}"
LANG_CODE="${LANG_CODE:-en}"   # not LANG: that is the shell locale variable
OUT="${OUT:-}"
SAMPLE_S="${SAMPLE_S:-10}"
TELEMETRY_INTERVAL="${TELEMETRY_INTERVAL:-60}"
MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
PORT="${PORT:-8090}"
HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-180}"
REPLAY_HF_HUB_CACHE="${REPLAY_HF_HUB_CACHE:-/mnt/d/Data/stt-data/cache/hub}"
STARK_MAIN_CHECKOUT="${STARK_MAIN_CHECKOUT:-$ROOT}"
FAULTS="${FAULTS:-}"
LLAMA_PID_FILE=""   # set below when FAULTS is not empty

usage() {
    cat <<USAGE
CUDA 2 h --audio-file replay soak with a resource sampler. NOT YET EXECUTED ON HARDWARE.

Env / defaults:
  SOAK_AUDIO           one WAV to replay (required)             [$SOAK_AUDIO]
  OUT                  output directory (required, must not exist) [$OUT]
  LANG_CODE            language, en or es  [$LANG_CODE]
  SAMPLE_S             seconds between sampler rows             [$SAMPLE_S]
  TELEMETRY_INTERVAL   seconds between --telemetry lines        [$TELEMETRY_INTERVAL]
  VENV / PYTHON        runtime venv / interpreter               [$PY]
  MODELS_DIR           GGUF directory for start_server          [$MODELS_DIR]
  LLAMA_DIR            llama.cpp checkout                       [$LLAMA_DIR]
  PORT                 llama-server port                        [$PORT]
  REPLAY_HF_HUB_CACHE  hub cache with the pinned snapshots      [$REPLAY_HF_HUB_CACHE]
  STARK_MAIN_CHECKOUT  checkout whose adapters/ is linked       [$STARK_MAIN_CHECKOUT]
  HEALTH_TIMEOUT_S     llama-server READY wait                  [$HEALTH_TIMEOUT_S]
  FAULTS               opt-in fault injection, empty = none     [$FAULTS]
                       ';'-separated, minutes count from the replay start:
                         llama_kill@<min>:<restart_after_s>
                         ws_clients=<N>[,slow][,stall][,drop@<min>:<s>|,drop1@<min>:<s>]
                       e.g. FAULTS='llama_kill@30:20;ws_clients=3,slow,drop@60:30'
                       Writes \$OUT/faults.jsonl and \$OUT/ws_clients/. See tools/soak_faults.py.

Output: \$OUT/{stack,replay,metrics}/, \$OUT/samples.csv, \$OUT/SHA256SUMS
(with FAULTS: also \$OUT/faults.jsonl, \$OUT/ws_clients/, \$OUT/replay/faults.log).
Exit 6 when the replay log shows a fallback model (STACK MISMATCH).
USAGE
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    "") ;;
    *) echo "Unknown arg: $1 (try --help)" >&2; exit 1 ;;
esac

if [ -z "$SOAK_AUDIO" ] || [ ! -f "$SOAK_AUDIO" ]; then echo "ERROR: set SOAK_AUDIO to an existing WAV" >&2; exit 1; fi
[ -n "$OUT" ] || { echo "ERROR: set OUT (a new directory)" >&2; exit 1; }
[ ! -e "$OUT" ] || { echo "ERROR: $OUT exists. A soak is never overwritten." >&2; exit 1; }
[ -x "$PY" ] || { echo "ERROR: interpreter not found: $PY" >&2; exit 1; }
FAULT_LINES=""
if [ -n "$FAULTS" ]; then
    FAULT_LINES="$("$PY" -I "$ROOT/tools/soak_faults.py" "$FAULTS")" || exit 1
fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q .; then
    echo "ERROR: another process uses the GPU. Stop it first." >&2
    exit 1
fi

# Link missing adapters/ entries (a worktree lacks main's untracked adapters), as replay_identity.sh does.
mkdir -p adapters
for a in "$STARK_MAIN_CHECKOUT"/adapters/*; do
    [ -e "$a" ] && [ ! -e "adapters/$(basename "$a")" ] && ln -s "$a" "adapters/$(basename "$a")"
done
export HF_HUB_CACHE="$REPLAY_HF_HUB_CACHE"   # stark-env.sh sets the E: cache, which lacks the pins

mkdir -p "$OUT"/{stack,replay,metrics}
SERVER_PID=""; REPLAY_PID=""; SAMPLER_PID=""
FAULT_PIDS=""   # pids of fault helpers (FAULTS only); the fault dir holds the current server wrapper pid
cleanup() {
    if [ -n "$FAULTS" ]; then
        for p in $FAULT_PIDS; do kill -TERM "$p" 2>/dev/null || true; done
        for p in $FAULT_PIDS; do wait "$p" 2>/dev/null || true; done
        FAULT_PIDS=""
        if [ -f "$OUT/stack/server_wrapper_pid.txt" ]; then   # the wrapper of a restarted llama-server
            kill -TERM "$(cat "$OUT/stack/server_wrapper_pid.txt")" 2>/dev/null || true
            for _ in 1 2 3 4 5 6 7 8 9 10; do
                kill -0 "$(cat "$OUT/stack/server_wrapper_pid.txt")" 2>/dev/null || break
                sleep 1
            done
        fi
    fi
    if [ -n "$SAMPLER_PID" ]; then kill "$SAMPLER_PID" 2>/dev/null || true; fi
    if [ -n "$REPLAY_PID" ]; then kill -TERM "$REPLAY_PID" 2>/dev/null || true; fi
    if [ -n "$SERVER_PID" ]; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# --- 1. Stack record ---------------------------------------------------------
git rev-parse HEAD > "$OUT/stack/git_commit.txt"
git status --porcelain > "$OUT/stack/git_status.txt"
nvidia-smi > "$OUT/stack/nvidia_smi.txt"
"$LLAMA_DIR/build/bin/llama-server" --version > "$OUT/stack/llama_server_version.txt" 2>&1 || true
sha256sum "$SOAK_AUDIO" > "$OUT/stack/audio_sha256.txt"
"$PY" -I -c 'import sys,wave; w=wave.open(sys.argv[1]); print(w.getnframes()/w.getframerate())' "$SOAK_AUDIO" \
    > "$OUT/stack/audio_seconds.txt"
[ -f "$SOAK_AUDIO.json" ] && cp "$SOAK_AUDIO.json" "$OUT/stack/audio_sources.json"

# --- 2. llama-server ---------------------------------------------------------
MODEL_DIR="$MODELS_DIR" LLAMA_DIR="$LLAMA_DIR" ./start_server.sh --no-draft --port "$PORT" \
    > "$OUT/replay/llama_server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 "$HEALTH_TIMEOUT_S"); do
    grep -q READY "$OUT/replay/llama_server.log" 2>/dev/null && break
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "ERROR: llama-server died; see $OUT/replay/llama_server.log" >&2; exit 3; }
    sleep 1
done
grep -q READY "$OUT/replay/llama_server.log" || { echo "ERROR: llama-server not ready in ${HEALTH_TIMEOUT_S}s" >&2; exit 4; }
LLAMA_PID="$(pgrep -f "llama-server.*--port $PORT" | head -1 || true)"
echo "$LLAMA_PID" > "$OUT/stack/llama_server_pid.txt"
if [ -n "$FAULTS" ]; then
    LLAMA_PID_FILE="$OUT/stack/llama_pid_current.txt"
    echo "$LLAMA_PID" > "$LLAMA_PID_FILE"
    echo "$SERVER_PID" > "$OUT/stack/server_wrapper_pid.txt"
fi

# --- 3. Replay and sampler ---------------------------------------------------
SESSION="soak_$(date +%Y%m%d_%H%M%S)"
echo "$SESSION" > "$OUT/stack/session_id.txt"
"$PY" dry_run_ab.py --backend cuda --engine llamacpp --llamacpp-url "http://127.0.0.1:$PORT" \
    --no-ab --lang "$LANG_CODE" --audio-file "$SOAK_AUDIO" --replay-speed 1 \
    --session-id "$SESSION" --ws-port 8865 --http-port 8866 \
    --telemetry --telemetry-interval "$TELEMETRY_INTERVAL" > "$OUT/replay/replay_$LANG_CODE.log" 2>&1 &
REPLAY_PID=$!
[ -n "$FAULTS" ] && START_EPOCH="$(date +%s)"   # FAULTS minutes count from here

rss_kib() { awk '/^VmRSS:/ {print $2}' "/proc/$1/status" 2>/dev/null || true; }
sampler() {
    echo "epoch,py_rss_kib,llama_rss_kib,gpu_used_mib,gpu_py_mib,gpu_llama_mib,threads,fds"
    while kill -0 "$REPLAY_PID" 2>/dev/null; do
        local apps gpu gp gl th fd
        [ -n "$FAULTS" ] && LLAMA_PID="$(cat "$LLAMA_PID_FILE" 2>/dev/null || true)"   # llama_kill: new pid after a restart
        apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)"
        gpu="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
        gp="$(echo "$apps" | awk -F', *' -v p="$REPLAY_PID" '$1==p {s+=$2} END {print s+0}')"
        gl="$(echo "$apps" | awk -F', *' -v p="$LLAMA_PID" '$1==p {s+=$2} END {print s+0}')"
        th="$(awk '/^Threads:/ {print $2}' "/proc/$REPLAY_PID/status" 2>/dev/null || true)"
        fd="$(find "/proc/$REPLAY_PID/fd" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l || true)"
        echo "$(date +%s),$(rss_kib "$REPLAY_PID"),$(rss_kib "${LLAMA_PID:-0}"),$gpu,$gp,$gl,$th,$fd"
        sleep "$SAMPLE_S"
    done
}
sampler > "$OUT/samples.csv" &
SAMPLER_PID=$!

# --- 3b. Fault injection (FAULTS only; see tools/soak_faults.py) --------------
fault_log() { printf '%s\n' "$1" >> "$OUT/faults.jsonl"; }
sleep_until() {   # sleep until epoch $1
    local now; now="$(date +%s)"
    [ "$1" -gt "$now" ] && sleep $(( $1 - now ))
    return 0
}
fault_llama_kill() {   # $1 index, $2 minute, $3 restart_after_s; runs as a background job
    local n="$1" pid ready=0
    sleep_until "$(awk -v m="$2" -v s="$START_EPOCH" 'BEGIN {printf "%d", s + m * 60}')"
    pid="$(cat "$LLAMA_PID_FILE")"
    kill -KILL "$pid" 2>/dev/null || true
    fault_log "{\"event\": \"kill\", \"n\": $n, \"epoch\": $(date +%s.%N), \"pid\": \"$pid\", \"signal\": \"KILL\"}"
    sleep "$3"
    fault_log "{\"event\": \"restart\", \"n\": $n, \"epoch\": $(date +%s.%N)}"
    MODEL_DIR="$MODELS_DIR" LLAMA_DIR="$LLAMA_DIR" ./start_server.sh --no-draft --port "$PORT" \
        > "$OUT/replay/llama_server_restart$n.log" 2>&1 &
    echo "$!" > "$OUT/stack/server_wrapper_pid.txt"
    for _ in $(seq 1 "$HEALTH_TIMEOUT_S"); do
        if grep -q READY "$OUT/replay/llama_server_restart$n.log" 2>/dev/null; then ready=1; break; fi
        sleep 1
    done
    if [ "$ready" = 1 ]; then
        pgrep -f "llama-server.*--port $PORT" | head -1 > "$LLAMA_PID_FILE" || true
        local alive=false
        kill -0 "$REPLAY_PID" 2>/dev/null && alive=true
        fault_log "{\"event\": \"ready\", \"n\": $n, \"epoch\": $(date +%s.%N), \"pid\": \"$(cat "$LLAMA_PID_FILE")\", \"pipeline_alive\": $alive}"
    else
        fault_log "{\"event\": \"ready_timeout\", \"n\": $n, \"epoch\": $(date +%s.%N)}"
    fi
}
start_faults() {
    local kind a b c d e i=0
    while read -r kind a b c d e; do
        case "$kind" in
            llama_kill) i=$((i + 1)); fault_llama_kill "$i" "$a" "$b" 2>> "$OUT/replay/faults.log" & FAULT_PIDS="$FAULT_PIDS $!" ;;
            ws_clients)
                local extra=()
                [ "$b" = 1 ] && extra+=(--slow-client 2)
                [ "$e" = 1 ] && extra+=(--stall-client)
                [ "$c" != "-" ] && extra+=(--drop-at "$c" --drop-scope "$d")
                "$PY" tools/soak_ws_clients.py --out "$OUT" --port 8865 --clients "$a" --t0 "$START_EPOCH" \
                    ${extra[@]+"${extra[@]}"} > "$OUT/replay/ws_clients.log" 2>&1 &
                FAULT_PIDS="$FAULT_PIDS $!" ;;
        esac
    done <<< "$FAULT_LINES"
}
if [ -n "$FAULTS" ]; then
    start_faults
fi

rc=0
wait "$REPLAY_PID" || rc=$?
REPLAY_PID=""
sleep 1; kill "$SAMPLER_PID" 2>/dev/null || true; wait "$SAMPLER_PID" 2>/dev/null || true; SAMPLER_PID=""

# --- 4. Metrics, stack checks, checksums -------------------------------------
cp metrics/*"$SESSION"* "$OUT/metrics/" 2>/dev/null || echo "WARN: no metrics files for $SESSION" >&2
log="$OUT/replay/replay_$LANG_CODE.log"
grep -q 'Loading adapters/whisper_turbo_ct2/active' "$log" || { echo "STACK MISMATCH: $log did not load the W16 CT2 adapter"; rc=6; }
grep -q 'Marian ready (ct2' "$log" || { echo "STACK MISMATCH: $log did not load Marian CT2"; rc=6; }
cleanup; SERVER_PID=""
( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
echo "Soak done in $OUT (exit $rc). Next: python tools/soak_report.py $OUT"
exit "$rc"
