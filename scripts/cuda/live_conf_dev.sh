#!/usr/bin/env bash
# Queue-job template (NOT queued): WER per live stt_confidence band on live finals of clean DEV sermons.
# Measurement only, no default change. Usage: bash live_conf_dev.sh /mnt/e/data/live_conf_dev_<date>
#   (a) build /mnt/e/data/soak_inputs/en_dev3_conf.wav from dev-split sermons (never in W16 training), whole
#       whole sermons, all three by default (the Breaking of Bread sermon has the hymns, where low-confidence
#       finals occur);
#   (b) replay it with scripts/cuda/soak_replay.sh (no FAULTS), same environment as the 2 h soak jobs;
#   (c) align the finals with Deepgram words: tools/live_conf_align.py.
set -u
OUT="${1:?usage: live_conf_dev.sh OUT}"
[ -n "${REPO:-}" ] || exec bash /mnt/e/tmp/gpu_queue/qrun.sh liveconfdev bash "$0" "$OUT"
PY=/mnt/e/venvs/stark-dev312/bin/python
STT=/mnt/d/Data/stt-data/sorted
SRC=("$STT/ministry/2022/general/Teaching_Message_(4_17_22)_7RKQg5nJK1A.wav"
     "$STT/gospel/2022/general/Gospel_Message_(9_18_22)_XKQoA8Gp0oU.wav"
     "$STT/conference/2022/general/Conference_2022_Breaking_of_Bread_(10_23_22)_8zsrY3l72Gc.wav")
WAV=/mnt/e/data/soak_inputs/en_dev3_conf.wav
SECONDS_IN="${SECONDS_IN:-14038}"   # 4144.8 + 2545.0 + 7346.2 s + two 1 s gaps (last trimmed < 1 s), about 3.9 h
[ -e "$OUT" ] && { echo "refusing: $OUT exists"; exit 2; }
[ -e "$WAV" ] && { echo "refusing: $WAV exists"; exit 2; }
# (a) check the format first. make_soak_audio.py also refuses a wrong format; nothing is converted.
for f in "${SRC[@]}"; do
  "$PY" -I -c 'import sys,wave; w=wave.open(sys.argv[1]); sys.exit(0 if (w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2) else 1)' "$f" \
    || { echo "not 16 kHz mono 16-bit: $f (stopping, no conversion)"; exit 3; }
done
"$PY" "$REPO/scripts/cuda/make_soak_audio.py" "$WAV" --seconds "$SECONDS_IN" --gap 1 "${SRC[@]}" || exit 4
git -C "$REPO" log --oneline -1
# (b) same call as soak_2h_en_cacheram0.sh, without FAULTS
SOAK_AUDIO="$WAV" OUT="$OUT" LANG_CODE=en SAMPLE_S=10 TELEMETRY_INTERVAL=60 \
  STARK_MAIN_CHECKOUT=/mnt/e/code/stark-translate MODELS_DIR=/mnt/e/code/stark-translate/models \
  timeout $((SECONDS_IN + 1800)) bash "$REPO/scripts/cuda/soak_replay.sh"
rc=$?
# (c) bands, floors and dropped finals; needs whisper_normalizer, so use the eval venv
/mnt/e/venvs/stark-eval/bin/python -I "$REPO/tools/live_conf_align.py" "$OUT" --sidecar "$WAV.json" \
  --json "$OUT/live_conf_align.json" | tee "$OUT/live_conf_align.txt"
arc=${PIPESTATUS[0]}
[ "$rc" -ne 0 ] && { echo "replay failed: rc=$rc"; exit "$rc"; }
[ "$arc" -ne 0 ] && { echo "alignment failed: rc=$arc"; exit 5; }
/mnt/e/venvs/stark-dev312/bin/python -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d else 1)' \
  "$OUT/live_conf_align.json" || { echo "alignment JSON missing or empty"; exit 6; }
exit 0
