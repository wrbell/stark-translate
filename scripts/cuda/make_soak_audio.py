#!/usr/bin/env python3
"""Concatenate 16 kHz mono 16-bit WAVs into one soak WAV of a target length (stdlib only).

Usage: make_soak_audio.py OUT.wav --seconds N [--gap 1] SRC.wav [SRC.wav ...]
Sources repeat in order until N seconds are filled; the last piece is trimmed. A silence gap
(default 1 s) follows each source. Writes OUT.wav.json (sources and offsets).
Refuses to overwrite OUT.wav. Choose the sources yourself (train-split sermons).
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

RATE = 16000


def _read(path: str) -> bytes:
    with wave.open(path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{path}: need {RATE} Hz mono 16-bit")
        return w.readframes(w.getnframes())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--gap", type=float, default=1.0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        print(f"ERROR: {out} exists", file=sys.stderr)
        return 1
    try:
        pcm = {p: _read(p) for p in a.sources}
    except (ValueError, wave.Error, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    target = round(a.seconds * RATE) * 2
    gap = b"\x00\x00" * round(a.gap * RATE)
    buf, sources, i = bytearray(), [], 0
    while len(buf) < target:
        p = a.sources[i % len(a.sources)]
        i += 1
        if not pcm[p]:
            print(f"ERROR: {p} is empty", file=sys.stderr)
            return 1
        room = target - len(buf)
        piece = pcm[p][:room]
        sources.append(
            {
                "path": p,
                "offset_s": len(buf) / 2 / RATE,
                "duration_s": len(pcm[p]) / 2 / RATE,
                "used_s": len(piece) / 2 / RATE,
            }
        )
        buf += piece + gap
        del buf[target:]
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(buf))
    Path(str(out) + ".json").write_text(
        json.dumps({"seconds": a.seconds, "gap_s": a.gap, "sources": sources}, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
