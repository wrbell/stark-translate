#!/usr/bin/env bash
# Freeze the CUDA replay baseline on the CURRENT stack, before any model change.
#
# NOT YET EXECUTED ON HARDWARE. This script uses the GPU. Run it with the
# orchestrator's GPU window, from a repo checkout, with no other GPU job active.
#
# Steps:
#   1. Record the stack (git commit, pip freeze, nvidia-smi, model checksums).
#   2. Run `stark-translate setup` and `doctor` for EN and ES (CUDA backend).
#   3. Start llama-server (start_server.sh, E4B Q4_K_M, no draft) on PORT.
#   4. Cut a 150 s clip per language and replay it through dry_run_ab.py.
#   5. Copy the metrics files, write SHA256SUMS, stop the server.
#
# Usage:
#   AUDIO_ES=/path/to/spanish.wav scripts/cuda/freeze_baseline.sh
#   scripts/cuda/freeze_baseline.sh --help
#
# tools/replay_bench.py only accepts the mlx and cpu backends, so this script
# calls dry_run_ab.py directly with --backend cuda.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${ROOT}"

VENV="${VENV:-/mnt/e/venvs/stark-cuda312}"
PY="${PYTHON:-$VENV/bin/python}"
OUT="${OUT:-/mnt/e/data/baseline_20261216}"
MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
PORT="${PORT:-8090}"
CLIP_SECONDS="${CLIP_SECONDS:-150}"
# Per-language start offsets (seconds). CLIP_OFFSET sets both when the specific one is not set.
# EN default 900: the default EN file is digital silence for 0-161 s and a hymn for 161-480 s;
# teaching speech starts at 480 s, and 900 s is a dense span (80-100 words per 30 s by the Deepgram
# transcript). The ES file is only 165 s long, so its default offset is 0.
CLIP_OFFSET_EN="${CLIP_OFFSET_EN:-${CLIP_OFFSET:-900}}"
CLIP_OFFSET_ES="${CLIP_OFFSET_ES:-${CLIP_OFFSET:-0}}"
AUDIO_EN="${AUDIO_EN:-$ROOT/stark_data/raw/eval_fresh/Teaching_Message_(3_22_26)_FOVTvZednUQ.wav}"
AUDIO_ES="${AUDIO_ES:-}"
SETUP_OFFLINE="${SETUP_OFFLINE:-1}"   # 1 = never download; 0 = allow setup to download
HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-180}"

usage() {
    cat <<USAGE
Freeze the CUDA replay baseline (EN and ES) on the current stack.

NOT YET EXECUTED ON HARDWARE. Uses the GPU (E4B Q4_K_M, about 5 GB VRAM).

Env / defaults:
  VENV         runtime venv                     [$VENV]
  OUT          output directory                 [$OUT]
  MODELS_DIR   GGUF directory for start_server  [$MODELS_DIR]
  LLAMA_DIR    llama.cpp checkout               [$LLAMA_DIR]
  AUDIO_EN     English source WAV               [$AUDIO_EN]
  AUDIO_ES     Spanish source WAV (required, no default in the repo)
  CLIP_SECONDS clip length                      [$CLIP_SECONDS]
  CLIP_OFFSET_EN / CLIP_OFFSET_ES  start offsets (CLIP_OFFSET sets both) [$CLIP_OFFSET_EN / $CLIP_OFFSET_ES]
  A clip shorter than 0.9 x CLIP_SECONDS, or silent, stops the script (scripts/cuda/cut_clip.py).
  PORT         llama-server port                [$PORT]
  SETUP_OFFLINE 1 = setup --offline            [$SETUP_OFFLINE]

Output: \$OUT/{stack,setup_doctor,replay,metrics}/ and \$OUT/SHA256SUMS.
USAGE
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    "") ;;
    *) echo "Unknown arg: $1 (try --help)" >&2; exit 1 ;;
esac

[ -x "$PY" ] || { echo "ERROR: interpreter not found: $PY (build the venv from uv.lock first)" >&2; exit 1; }
[ -f "$AUDIO_EN" ] || { echo "ERROR: AUDIO_EN not found: $AUDIO_EN" >&2; exit 1; }
[ -n "$AUDIO_ES" ] && [ -f "$AUDIO_ES" ] || { echo "ERROR: set AUDIO_ES to a Spanish sermon WAV" >&2; exit 1; }
"$PY" -c "import sounddevice" 2>/dev/null || {
    echo "ERROR: PortAudio is missing (dry_run_ab.py imports sounddevice). Run: sudo apt install libportaudio2" >&2
    exit 1
}
if [ -e "$OUT/SHA256SUMS" ]; then
    echo "ERROR: $OUT already holds a baseline. Move it first; a baseline is never overwritten." >&2
    exit 1
fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q .; then
    echo "ERROR: another process uses the GPU. Stop it first." >&2
    exit 1
fi

mkdir -p "$OUT"/{stack,setup_doctor,replay,metrics}
SERVER_PID=""
cleanup() {
    if [ -n "$SERVER_PID" ]; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# --- 1. Stack record ---------------------------------------------------------
git rev-parse HEAD > "$OUT/stack/git_commit.txt"
git status --porcelain > "$OUT/stack/git_status.txt"
"$PY" --version > "$OUT/stack/python.txt" 2>&1
"$PY" -m pip freeze > "$OUT/stack/pip_freeze.txt" 2>/dev/null || uv pip freeze --python "$PY" > "$OUT/stack/pip_freeze.txt"
cp uv.lock "$OUT/stack/uv.lock"
nvidia-smi > "$OUT/stack/nvidia_smi.txt"
"$LLAMA_DIR/build/bin/llama-server" --version > "$OUT/stack/llama_server_version.txt" 2>&1 || true
( cd "$MODELS_DIR" && sha256sum gemma-4-e4b-it-q4km.gguf ) > "$OUT/stack/model_sha256.txt"

# --- 2. setup and doctor, EN and ES ------------------------------------------
SETUP_ARGS=(--backend cuda)
[ "$SETUP_OFFLINE" = 1 ] && SETUP_ARGS+=(--offline)
"$PY" -m operator_app.cli setup "${SETUP_ARGS[@]}" 2>&1 | tee "$OUT/setup_doctor/setup.log"
for lang in en es; do
    # doctor exits non-zero on a failed check; keep going so both reports exist.
    "$PY" -m operator_app.cli doctor --backend cuda --lang "$lang" --json \
        > "$OUT/setup_doctor/doctor_$lang.json" 2> "$OUT/setup_doctor/doctor_$lang.err" || \
        echo "WARN: doctor --lang $lang reported a failure (see doctor_$lang.json)" >&2
done

# --- 3. llama-server ---------------------------------------------------------
MODEL_DIR="$MODELS_DIR" LLAMA_DIR="$LLAMA_DIR" ./start_server.sh --no-draft --port "$PORT" \
    > "$OUT/replay/llama_server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 "$HEALTH_TIMEOUT_S"); do
    grep -q READY "$OUT/replay/llama_server.log" 2>/dev/null && break
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "ERROR: llama-server died; see $OUT/replay/llama_server.log" >&2; exit 3; }
    sleep 1
done
grep -q READY "$OUT/replay/llama_server.log" || { echo "ERROR: llama-server not ready in ${HEALTH_TIMEOUT_S}s" >&2; exit 4; }

# --- 4. Replay ---------------------------------------------------------------
cut_clip() {  # cut_clip SRC DST OFFSET; exits non-zero when the clip is short or silent
    "$PY" -I "$ROOT/scripts/cuda/cut_clip.py" "$1" "$2" "$CLIP_SECONDS" "$3"
}

i=0
for lang in en es; do
    src="$AUDIO_EN"; offset="$CLIP_OFFSET_EN"
    [ "$lang" = es ] && { src="$AUDIO_ES"; offset="$CLIP_OFFSET_ES"; }
    clip="$OUT/replay/clip_$lang.wav"
    cut_clip "$src" "$clip" "$offset" || { echo "ERROR: bad $lang clip; baseline stopped" >&2; exit 5; }
    session="baseline_20261216_$lang"
    ws=$((8865 + i * 2)); http=$((ws + 1)); i=$((i + 1))
    read -ra extra <<< "${REPLAY_EXTRA_ARGS:-}"  # opt-in replay flags (e.g. --telemetry); empty by default
    "$PY" dry_run_ab.py --backend cuda --engine llamacpp --llamacpp-url "http://127.0.0.1:$PORT" \
        --no-ab --lang "$lang" --audio-file "$clip" --replay-speed 1 \
        --session-id "$session" --ws-port "$ws" --http-port "$http" "${extra[@]}" \
        > "$OUT/replay/replay_$lang.log" 2>&1
    cp metrics/*"$session"* "$OUT/metrics/" 2>/dev/null || echo "WARN: no metrics files for $session" >&2
done

# --- 5. Checksums ------------------------------------------------------------
cleanup; SERVER_PID=""
( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
echo "Baseline frozen in $OUT ($(wc -l < "$OUT/SHA256SUMS") files)."
