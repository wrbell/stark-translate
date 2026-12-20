"""`scripts/cuda/soak_replay.sh`: syntax and help only. No GPU, no model."""

from __future__ import annotations

import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cuda" / "soak_replay.sh"


def test_bash_syntax():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True).returncode == 0


def test_help_lists_env_vars():
    r = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True)
    assert r.returncode == 0
    for name in ("SOAK_AUDIO", "OUT", "SAMPLE_S", "TELEMETRY_INTERVAL", "REPLAY_HF_HUB_CACHE"):
        assert name in r.stdout


def test_requires_audio_and_out():
    r = subprocess.run(
        ["bash", str(SCRIPT)], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"}
    )
    assert r.returncode != 0 and "SOAK_AUDIO" in r.stderr
