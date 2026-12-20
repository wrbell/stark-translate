"""`scripts/cuda/make_soak_audio.py`: concatenate WAVs to a target length. Synthetic audio only, stdlib."""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

HELPER = Path(__file__).resolve().parents[1] / "scripts" / "cuda" / "make_soak_audio.py"
RATE = 16000


def _wav(path, seconds, rate=RATE):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * int(rate * seconds))
    return str(path)


def _run(*args):
    return subprocess.run([sys.executable, str(HELPER), *map(str, args)], capture_output=True, text=True)


def _frames(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes()


def test_concatenates_cycles_and_trims_to_target(tmp_path):
    a, b = _wav(tmp_path / "a.wav", 3), _wav(tmp_path / "b.wav", 2)
    out = tmp_path / "soak.wav"
    r = _run(out, "--seconds", 12, "--gap", 1, a, b)
    assert r.returncode == 0, r.stderr
    assert _frames(out) == 12 * RATE
    side = json.loads(Path(str(out) + ".json").read_text())
    assert side["seconds"] == 12
    offsets = [(s["path"], s["offset_s"]) for s in side["sources"]]
    assert offsets[:3] == [(a, 0.0), (b, 4.0), (a, 7.0)]  # 3 s + 1 s gap, 2 s + 1 s gap
    assert side["sources"][-1]["used_s"] <= side["sources"][-1]["duration_s"]


def test_no_gap_and_exact_fit(tmp_path):
    a = _wav(tmp_path / "a.wav", 2)
    out = tmp_path / "s.wav"
    assert _run(out, "--seconds", 6, "--gap", 0, a).returncode == 0
    assert _frames(out) == 6 * RATE


def test_rejects_wrong_rate(tmp_path):
    a = _wav(tmp_path / "a.wav", 1, rate=8000)
    r = _run(tmp_path / "s.wav", "--seconds", 2, a)
    assert r.returncode != 0 and "16000" in r.stderr
    assert not (tmp_path / "s.wav").exists()


def test_refuses_to_overwrite(tmp_path):
    a = _wav(tmp_path / "a.wav", 1)
    out = tmp_path / "s.wav"
    out.write_bytes(b"x")
    assert _run(out, "--seconds", 1, a).returncode != 0
