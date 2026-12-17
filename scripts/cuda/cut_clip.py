"""Cut a clip from a WAV file and check it (used by freeze_baseline.sh). No GPU, no model.

Usage: cut_clip.py SRC DST SECONDS OFFSET

Exit 0 when the clip is at least MIN_LENGTH_FRACTION of SECONDS long and its RMS is above MIN_RMS
(full scale = 1.0). Exit 1 with a message otherwise. The check stops a silent or empty clip from
becoming a baseline (an offset past the end of the file, or digital silence).
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.io import wavfile

MIN_LENGTH_FRACTION = 0.9
MIN_RMS = 1e-3  # about -60 dBFS: digital silence is 0, quiet speech is above 0.005


def _full_scale(samples: np.ndarray) -> np.ndarray:
    if samples.dtype.kind == "i":
        return samples.astype(np.float64) / float(np.iinfo(samples.dtype).max + 1)
    if samples.dtype.kind == "u":
        return (samples.astype(np.float64) - 2 ** (8 * samples.itemsize - 1)) / 2 ** (8 * samples.itemsize - 1)
    return samples.astype(np.float64)


def clip_problem(samples: np.ndarray, rate: int, seconds: float) -> str | None:
    """Return a message when the clip is too short or too quiet, else None."""
    have = len(samples) / rate if rate else 0.0
    if have < MIN_LENGTH_FRACTION * seconds:
        return f"clip is {have:.1f} s long; need at least {MIN_LENGTH_FRACTION * seconds:.1f} s (offset past the end?)"
    x = _full_scale(samples)
    rms = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
    if rms <= MIN_RMS:
        return f"clip is silent (RMS {rms:.2e} <= {MIN_RMS:.0e}); choose another offset"
    return None


def cut_clip(src: str, dst: str, seconds: float, offset: float) -> str | None:
    rate, samples = wavfile.read(src)
    start = min(int(offset * rate), len(samples))
    clip = samples[start : start + int(seconds * rate)]
    wavfile.write(dst, rate, clip)
    return clip_problem(clip, rate, seconds)


def main(argv: list[str]) -> int:
    src, dst, seconds, offset = argv[0], argv[1], float(argv[2]), float(argv[3])
    problem = cut_clip(src, dst, seconds, offset)
    if problem:
        print(f"ERROR: {src} at offset {offset:g} s: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
