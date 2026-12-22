#!/usr/bin/env python3
"""Build the W17 chunks.json from Deepgram word timestamps (CPU only).

Each row has the shape that tools/training_preflight.py, mine_hard_examples.py,
build_hard_subset.py and align_deepgram_chunks.py read: ``source`` (file stem),
``start``, ``end`` (seconds) and ``en`` (Deepgram text). Sermons that the Eval v2
registry marks test/dev/mt_test/mt_dev are refused, with the same guard as
tools/training_preflight.py.

Usage:
    python training/build_w17_chunks.py --deepgram-dir DIR --output OUT/chunks.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GUARD = ("test", "dev", "mt_test", "mt_dev")
SUFFIX = ".deepgram.json"


def chunk_words(words: list[dict], target: float = 8.0, max_len: float = 25.0, pause: float = 0.6) -> list[dict]:
    """Group words into chunks: break at a pause once ``target`` s is reached, always before ``max_len`` s."""
    chunks: list[dict] = []
    cur: list[dict] = []

    def flush() -> None:
        if cur:
            chunks.append(
                {
                    "en": " ".join(w["word"] for w in cur).strip(),
                    "start": round(cur[0]["start"], 3),
                    "end": round(cur[-1]["end"], 3),
                }
            )
            cur.clear()

    for w in words:
        if cur:
            span = w["end"] - cur[0]["start"]
            gap = w["start"] - cur[-1]["end"]
            if span > max_len or (gap >= pause and cur[-1]["end"] - cur[0]["start"] >= target):
                flush()
        cur.append(w)
    flush()
    return chunks


def build_chunks(
    source: str, words: list[dict], min_chars: int = 20, duration: float | None = None, **kw: float
) -> list[dict]:
    """Chunk one sermon; ``duration`` (s) drops words that Deepgram timed past the end of the audio."""
    if duration:
        words = [w for w in words if w["end"] <= duration]
    rows = [{**c, "source": source} for c in chunk_words(words, **kw)]
    return [r for r in rows if len(r["en"]) >= min_chars]


def guarded_ids(ids: list[str]) -> dict[str, str]:
    """Map each id that is a registry guard-split sermon to its split."""
    from evals import decontam, splits

    registry = decontam.with_mt_splits(splits.load_sermon_registry(), GUARD)
    return {i: registry.split_of(i) for i in ids if registry.split_of(i) in GUARD}


def drop_unsafe(rows: list[dict], holdouts: list[Path] | None = None) -> tuple[list[dict], dict[str, int]]:
    """Drop rows that tools/training_preflight.py would refuse (holdout text, post-cutoff date, fresh eval)."""
    from tools import training_preflight as tp

    index = tp.holdout_index(holdouts)
    kept: list[dict] = []
    dropped: dict[str, int] = {}
    for n, row in enumerate(rows):
        try:
            tp.check_training_row(row, index, f"row {n}")
        except tp.PreflightError as exc:
            reason = str(exc).split(":")[0]
            dropped[reason] = dropped.get(reason, 0) + 1
        else:
            kept.append(row)
    return kept, dropped


def main(argv: list[str] | None = None) -> dict:
    from evals import splits

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--deepgram-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--target", type=float, default=8.0)
    p.add_argument("--max-len", type=float, default=25.0)
    p.add_argument("--holdout", type=Path, action="append", help="Required holdout (repeatable); default v2 holdout")
    p.add_argument("--no-holdout-filter", action="store_true", help="Skip the preflight row filter (tests only)")
    p.add_argument("--min-chars", type=int, default=20)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error(f"Refusing to overwrite {args.output}")
    stems = sorted(f.name[: -len(SUFFIX)] for f in args.deepgram_dir.glob(f"*{SUFFIX}") if not f.name.startswith("_"))
    ids = {s: splits.video_id_from_name(s) for s in stems}
    refused = guarded_ids([i for i in ids.values() if i])
    rows: list[dict] = []
    for stem in stems:
        if ids[stem] in refused:
            continue
        data = json.loads((args.deepgram_dir / f"{stem}{SUFFIX}").read_text())
        got = build_chunks(
            stem,
            data.get("words") or [],
            args.min_chars,
            data.get("duration"),
            target=args.target,
            max_len=args.max_len,
        )
        rows += got
    dropped: dict[str, int] = {}
    if not args.no_holdout_filter:
        rows, dropped = drop_unsafe(rows, args.holdout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    stats = {
        "sermons": len({r["source"] for r in rows}),
        "chunks": len(rows),
        "hours": round(sum(r["end"] - r["start"] for r in rows) / 3600, 2),
        "refused": refused,
        "rows_dropped_by_preflight_check": dropped,
    }
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()
