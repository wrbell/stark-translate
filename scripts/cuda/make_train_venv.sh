#!/usr/bin/env bash
# Build the Gemma 4 QLoRA training venv on E:. Safe to run again: it reuses a venv that exists.
#
#   /mnt/e/venvs/stark-train312   Python 3.12, CUDA 12.8 torch, Unsloth + TRL + PEFT + bitsandbytes
#
# `training/train_gemma4.py` imports `unsloth` (FastModel), `trl`, `datasets`. The merge step
# (`training/export_gguf.py`) needs `peft`, `transformers` and the `gguf` package.
# This script does not load a model and does not use the GPU.
#
# Usage:
#   scripts/cuda/make_train_venv.sh
#
# Output: pip freeze in $VENV_ROOT/stark-train312.freeze.txt (copy: scripts/cuda/stark-train312.freeze.txt)

set -euo pipefail

VENV_ROOT="${VENV_ROOT:-/mnt/e/venvs}"
VENV="$VENV_ROOT/stark-train312"
PYVER="${PYVER:-3.12}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
TORCH_VERSION="${TORCH_VERSION:-2.9.1}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/mnt/e/cache/uv}"
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
HERE="$(cd "$(dirname "$0")" && pwd)"

[ -x "$VENV/bin/python" ] || uv venv --python "$PYVER" "$VENV"
uv pip install --python "$VENV/bin/python" "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$VENV/bin/python" \
    unsloth unsloth_zoo "trl>=0.29.1,<1.0" "peft>=0.20.0" bitsandbytes datasets accelerate \
    "transformers>=5.5" "torchao==0.14.1" sentencepiece protobuf safetensors huggingface-hub gguf numpy pyyaml

# torchao 0.18 needs a newer torch than 2.9.1 (ScalingType import fails), so it is pinned to 0.14.1.
# Import check on CPU only (no model, no CUDA call).
CUDA_VISIBLE_DEVICES="" "$VENV/bin/python" -c "
import torch, transformers, peft, trl, datasets, accelerate, gguf
print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'trl', trl.__version__)
"
uv pip freeze --python "$VENV/bin/python" > "$VENV_ROOT/stark-train312.freeze.txt"
cp "$VENV_ROOT/stark-train312.freeze.txt" "$HERE/stark-train312.freeze.txt"
echo "done: $VENV"
