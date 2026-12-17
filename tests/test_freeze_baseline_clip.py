"""`scripts/cuda/cut_clip.py` (clip cut and check for freeze_baseline.sh). No GPU, no model."""

from __future__ import annotations

import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

HELPER = Path(__file__).resolve().parents[1] / "scripts" / "cuda" / "cut_clip.py"
SCRIPT = HELPER.with_name("freeze_baseline.sh")
RATE = 8000


def _wav(path, parts):
    """parts: list of (seconds, amplitude); amplitude 0 is digital silence.

    Written with the stdlib `wave` module: tests/conftest.py mocks scipy and numpy in this process.
    """
    one = [int(32767 * math.sin(2 * math.pi * 220 * i / RATE)) for i in range(RATE)]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        for seconds, amp in parts:
            data = struct.pack(f"<{RATE}h", *[int(amp * v) for v in one])
            for _ in range(int(seconds)):
                w.writeframes(data)
    return str(path)


def _frames(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes()


def _cut(src, dst, seconds, offset):
    return subprocess.run(
        [sys.executable, str(HELPER), src, str(dst), str(seconds), str(offset)], capture_output=True, text=True
    )


def test_a_clip_with_sound_passes(tmp_path):
    src = _wav(tmp_path / "a.wav", [(20, 0.3)])
    r = _cut(src, tmp_path / "c.wav", 10, 5)
    assert r.returncode == 0, r.stderr
    assert _frames(tmp_path / "c.wav") == 10 * RATE


def test_a_silent_clip_fails_with_a_message(tmp_path):
    src = _wav(tmp_path / "a.wav", [(10, 0.0), (10, 0.3)])
    r = _cut(src, tmp_path / "c.wav", 8, 0)
    assert r.returncode == 1 and "silent" in r.stderr


def test_an_offset_past_the_end_fails_as_too_short(tmp_path):
    src = _wav(tmp_path / "a.wav", [(20, 0.3)])
    r = _cut(src, tmp_path / "c.wav", 10, 300)
    assert r.returncode == 1 and "long" in r.stderr


def test_a_clip_just_under_the_length_floor_fails(tmp_path):
    src = _wav(tmp_path / "a.wav", [(20, 0.3)])
    assert _cut(src, tmp_path / "c.wav", 10, 11.5).returncode == 1  # 8.5 s of 10 s
    assert _cut(src, tmp_path / "c.wav", 10, 10.5).returncode == 0  # 9.5 s of 10 s


def test_the_script_has_per_language_offsets_and_uses_the_helper():
    text = SCRIPT.read_text()
    assert 'CLIP_OFFSET_EN="${CLIP_OFFSET_EN:-${CLIP_OFFSET:-900}}"' in text
    assert 'CLIP_OFFSET_ES="${CLIP_OFFSET_ES:-${CLIP_OFFSET:-0}}"' in text
    assert "cut_clip.py" in text
