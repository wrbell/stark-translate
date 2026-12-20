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

Output: \$OUT/{stack,replay,metrics}/, \$OUT/samples.csv, \$OUT/SHA256SUMS.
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
cleanup() {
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

# --- 3. Replay and sampler ---------------------------------------------------
SESSION="soak_$(date +%Y%m%d_%H%M%S)"
echo "$SESSION" > "$OUT/stack/session_id.txt"
"$PY" dry_run_ab.py --backend cuda --engine llamacpp --llamacpp-url "http://127.0.0.1:$PORT" \
    --no-ab --lang "$LANG_CODE" --audio-file "$SOAK_AUDIO" --replay-speed 1 \
    --session-id "$SESSION" --ws-port 8865 --http-port 8866 \
    --telemetry --telemetry-interval "$TELEMETRY_INTERVAL" > "$OUT/replay/replay_$LANG_CODE.log" 2>&1 &
REPLAY_PID=$!

rss_kib() { awk '/^VmRSS:/ {print $2}' "/proc/$1/status" 2>/dev/null || true; }
sampler() {
    echo "epoch,py_rss_kib,llama_rss_kib,gpu_used_mib,gpu_py_mib,gpu_llama_mib,threads,fds"
    while kill -0 "$REPLAY_PID" 2>/dev/null; do
        local apps gpu gp gl th fd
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
