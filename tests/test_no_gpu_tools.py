"""Unit tests must not reach the GPU driver: nvidia-smi can block in D state while a GPU job runs (2026-12-19)."""

import shutil


def test_nvidia_smi_is_hidden_from_unit_tests():
    assert shutil.which("nvidia-smi") is None
