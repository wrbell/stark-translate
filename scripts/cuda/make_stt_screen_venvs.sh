#!/usr/bin/env bash
# Build the two STT screen venvs on E:. Safe to run again: it reuses a venv that exists.
#
#   stark-nemo   NeMo toolkit (Parakeet TDT v3, Canary 1B v2)
#   stark-hfasr  transformers (Nemotron 3.5 streaming, Cohere Transcribe 2, Granite Speech 4.1)
#   stark-gemma-audio  the stark-hfasr pins + pillow + torchvision (Gemma 4 audio screen; its processor
#                loads image and video processors). Kept apart so the Cohere gate venv does not change.
#
# The two stacks stay apart so that their pinned dependencies do not clash.
# Torch is a CUDA 12.8 wheel (driver 596 supports it). This script does not load a model.
#
# Usage:
#   scripts/cuda/make_stt_screen_venvs.sh [nemo|hfasr|gemma|all] (default: all)
#   FLASH_ATTN=1 scripts/cuda/make_stt_screen_venvs.sh hfasr     (also build flash-attn;
#       only the Granite NAR model needs it, and the build needs nvcc)
#
# Output: pip freeze of each venv in $VENV_ROOT/<name>.freeze.txt

set -euo pipefail

VENV_ROOT="${VENV_ROOT:-/mnt/e/venvs}"
PYVER="${PYVER:-3.12}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
TORCH_VERSION="${TORCH_VERSION:-2.9.1}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.9.1}"
TRANSFORMERS_SPEC="${TRANSFORMERS_SPEC:-transformers>=5.27.0}"   # Cohere needs >= 5.27.0
export UV_CACHE_DIR="${UV_CACHE_DIR:-/mnt/e/cache/uv}"
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"   # the NVIDIA wheels are large

WHAT="${1:-all}"

make_venv() {
    local venv="$VENV_ROOT/$1"
    if [ ! -x "$venv/bin/python" ]; then
        uv venv --python "$PYVER" "$venv"
    fi
    uv pip install --python "$venv/bin/python" \
        "torch==$TORCH_VERSION" "torchaudio==$TORCHAUDIO_VERSION" --index-url "$TORCH_INDEX"
}

common() {
    # Scoring and the screen runner need these in every venv.
    uv pip install --python "$1/bin/python" numpy soundfile whisper-normalizer pyyaml
}

build_nemo() {
    make_venv stark-nemo
    local venv="$VENV_ROOT/stark-nemo"
    uv pip install --python "$venv/bin/python" Cython packaging
    uv pip install --python "$venv/bin/python" "nemo_toolkit[asr]"
    common "$venv"
    uv pip freeze --python "$venv/bin/python" > "$VENV_ROOT/stark-nemo.freeze.txt"
}

build_hfasr() {
    make_venv stark-hfasr
    local venv="$VENV_ROOT/stark-hfasr"
    uv pip install --python "$venv/bin/python" "$TRANSFORMERS_SPEC" accelerate safetensors \
        huggingface-hub tokenizers librosa
    common "$venv"
    if [ "${FLASH_ATTN:-0}" = "1" ]; then
        uv pip install --python "$venv/bin/python" "flash-attn==2.8.3" --no-build-isolation
    fi
    uv pip freeze --python "$venv/bin/python" > "$VENV_ROOT/stark-hfasr.freeze.txt"
}

build_gemma() {
    # Same pins as stark-hfasr (its freeze), plus pillow and the torchvision build that matches its torch.
    local freeze="$VENV_ROOT/stark-hfasr.freeze.txt" venv="$VENV_ROOT/stark-gemma-audio"
    [ -s "$freeze" ] || { echo "missing $freeze: build hfasr first" >&2; exit 2; }
    local torch_pin tv
    torch_pin="$(grep '^torch==' "$freeze")"
    case "$torch_pin" in
        torch==2.9.1+cu128) tv="torchvision==0.24.1+cu128" ;;
        *) echo "no torchvision pin for $torch_pin" >&2; exit 2 ;;
    esac
    make_venv stark-gemma-audio
    uv pip install --python "$venv/bin/python" --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu128 "$torch_pin" "$tv" "pillow==12.1.0" \
        -r <(grep -v '^torch==' "$freeze")
    uv pip freeze --python "$venv/bin/python" > "$VENV_ROOT/stark-gemma-audio.freeze.txt"
}

case "$WHAT" in
    nemo) build_nemo ;;
    hfasr) build_hfasr ;;
    gemma) build_gemma ;;
    all) build_hfasr; build_nemo ;;
    *) echo "usage: $0 [nemo|hfasr|gemma|all]" >&2; exit 2 ;;
esac
echo "done: $VENV_ROOT"
