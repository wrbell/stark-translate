"""Unit tests must not reach the GPU driver: nvidia-smi can block in D state while a GPU job runs (2026-12-19)."""

import shutil
import subprocess


def test_nvidia_smi_is_a_stub_in_unit_tests():
    tool = shutil.which("nvidia-smi")
    assert tool is not None and "fake_gpu_tools" in tool
    assert subprocess.run([tool], capture_output=True, text=True).stdout.strip() == "0"
