"""Fill the ASR source of an MT dev set: run the live CUDA STT default on each row's audio span.

    python -m evals.fill_src_asr --set $D/mt_sermon_en_es/dev_v2.jsonl --out $D/mt_sermon_en_es/dev_v2_cascade.jsonl

For each row the source sentence is found in the sermon's Deepgram word list (the list that
``evals.build_mt_sets`` cut the segments from). The audio span runs from the first word start to the
last word end, plus ``MARGIN_S`` on each side, but never past the end of the previous Deepgram word or the
start of the next one (``MARGIN_BOUND``). The span is cut from the sermon WAV (16 kHz mono) and
transcribed by the ``w16-ct2-live`` screen candidate (greedy, sermon prompt, as live).
The output keeps every field of the input row,
except that ``src_asr`` is the ASR text. ``src`` stays the gold text, so source-aware metrics see clean text.
The input file is never edited. A row with no span is dropped and listed in the manifest. A row with a
Deepgram word gap above ``MAX_GAP_S`` inside its span is dropped and listed with the gap
(``rows_dropped_gap``): the ASR would transcribe speech that Deepgram skipped. The rule uses Deepgram times
only, never the ASR output. The segmentation is the oracle one (gold sentence spans from Deepgram word
times), not mwerSegmenter re-segmentation. Dev sets only.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from evals import test_ledger

MARGIN_S = 0.3  # padding on each side of the Deepgram word times
TRANSCRIPT_DIRS = (
    "/mnt/d/Data/stt-data/deepgram_transcripts",
    "/mnt/e/code/stark-translate/stark_data/deepgram_transcripts",
)
CANDIDATE = "w16-ct2-live"  # the live CUDA decode: greedy, sermon prompt (#330)
MAX_GAP_S = 3.0  # fixed, untuned. On dev_v2 (866 rows): 2 s drops 40 rows, 3 s drops 18, 5 s drops 8.
MARGIN_BOUND = "neighbour words"  # the margin stops at the previous word end and the next word start
SEGMENTATION = "oracle (gold sentence spans from Deepgram word times)"


def find_span(words: list[str], src_words: list[str], start: int = 0) -> tuple[int, int] | None:
    """Word index range [i, j) where ``src_words`` occurs in ``words``. Search from ``start``, then from 0."""
    n = len(src_words)
    if not n:
        return None
    for lo in (start, 0) if start else (0,):
        for i in range(lo, len(words) - n + 1):
            if words[i] == src_words[0] and words[i : i + n] == src_words:
                return i, i + n
    return None


def pad_span(t0: float, t1: float, margin: float, duration: float | None) -> tuple[float, float]:
    """Add ``margin`` seconds each side, clipped to the audio (0 .. duration)."""
    lo = max(0.0, t0 - margin)
    hi = t1 + margin if duration is None else min(duration, t1 + margin)
    return lo, hi


def _locate(rows: list[dict], tokens: list[str]) -> dict[str, tuple[int, int]]:
    """Word index range of each row of one sermon. Rows without a match are absent."""
    out, cursor = {}, 0
    for r in sorted(rows, key=lambda r: r["id"]):
        hit = find_span(tokens, r["src"].split(), cursor)
        if hit:
            out[r["id"]] = hit
            cursor = hit[1]
    return out


def row_spans(rows: list[dict], dg: dict, margin: float = MARGIN_S) -> dict[str, tuple[float, float]]:
    """Time span (s) of each row of one sermon. Rows without a match are absent from the result."""
    words = dg["words"]
    hits = _locate(rows, [w["word"] for w in words])
    out = {}
    for k, (i, j) in hits.items():
        lo, hi = pad_span(words[i]["start"], words[j - 1]["end"], margin, dg.get("duration"))
        lo = max(lo, words[i - 1]["end"]) if i else lo  # never into the previous word
        hi = min(hi, words[j]["start"]) if j < len(words) else hi  # never into the next word
        out[k] = (lo, hi)
    return out


def row_max_gaps(rows: list[dict], dg: dict) -> dict[str, float]:
    """Largest gap (s) between consecutive Deepgram words inside each row's span."""
    words = dg["words"]
    hits = _locate(rows, [w["word"] for w in words])
    return {
        k: max((words[n + 1]["start"] - words[n]["end"] for n in range(i, j - 1)), default=0.0)
        for k, (i, j) in hits.items()
    }


def rewrite_row(row: dict, asr: str) -> dict:
    """Same row with ``src_asr`` = ASR text. ``src`` stays the gold text."""
    return {**row, "src_asr": asr}


def find_transcript(vid: str, dirs=TRANSCRIPT_DIRS) -> Path | None:
    for d in dirs:
        hits = sorted(glob.glob(f"{d}/*{vid}.deepgram.json"))
        if hits:
            return Path(hits[0])
    return None


def cut_clip(audio_path: str, t0: float, t1: float, dest: str) -> None:
    """Write [t0, t1] of the WAV as 16 kHz mono."""
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(audio_path) as f:
        sr = f.samplerate
        f.seek(int(t0 * sr))
        data = f.read(int((t1 - t0) * sr), dtype="float32", always_2d=True).mean(axis=1)
    if sr != 16000:
        n = round(len(data) * 16000 / sr)
        data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data).astype(np.float32)
    sf.write(dest, data, 16000)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, help="MT set JSONL (dev only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--margin", type=float, default=MARGIN_S)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="first N rows (smoke run)")
    a = ap.parse_args(argv)
    test_ledger.enforce([a.set], release=False, tier="dev", system=f"fill_src_asr:{CANDIDATE}")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing: {out} exists")
    rows = [json.loads(x) for x in Path(a.set).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = rows[: a.limit] if a.limit else rows
    by_group = collections.defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    from evals.stt_candidates import get_candidate

    cand = get_candidate(CANDIDATE)
    cand.load(a.device)
    asr, no_span, dropped_gap = {}, [], []
    with tempfile.TemporaryDirectory(dir="/mnt/e/tmp") as tmp:
        for vid, grp in sorted(by_group.items()):
            tp = find_transcript(vid)
            dg = json.loads(tp.read_text(encoding="utf-8")) if tp else {}
            spans = row_spans(grp, dg, a.margin) if tp else {}
            audio = dg.get("audio_path", "")
            gaps = row_max_gaps(grp, dg) if tp else {}
            for r in grp:
                if r["id"] not in spans:
                    no_span.append(r["id"])
                    continue
                if gaps[r["id"]] > MAX_GAP_S:
                    dropped_gap.append({"id": r["id"], "gap_s": round(gaps[r["id"]], 2)})
                    continue
                clip = f"{tmp}/clip.wav"
                cut_clip(audio, *spans[r["id"]], clip)
                asr[r["id"]] = cand.transcribe([clip], a.lang)[0]
            print(f"{vid}: {len(asr)} done", file=sys.stderr, flush=True)
    kept = [rewrite_row(r, asr[r["id"]]) for r in rows if r["id"] in asr]
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    import ctranslate2

    manifest = {
        "set": a.set,
        "out": str(out),
        "candidate": CANDIDATE,
        "describe": cand.describe(),
        "ctranslate2": ctranslate2.__version__,
        "margin_s": a.margin,
        "margin_bound": MARGIN_BOUND,
        "lang": a.lang,
        "n_in": len(rows),
        "n_out": len(kept),
        "segmentation": SEGMENTATION,
        "max_gap_s": MAX_GAP_S,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "rows_without_span": no_span,
        "rows_dropped_gap": dropped_gap,
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if not k.startswith("rows_")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
