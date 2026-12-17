"""Eval decontamination: find training rows that leak into test or dev.

A row leaks when
  1. its sermon id (from ``file_name`` or ``chunk_source``) is a test/dev sermon,
  2. its English text equals an eval segment (normalized exact hash), or
  3. its English text is a near duplicate of an eval segment (8-gram Jaccard
     >= 0.8; only for texts of 8 words or more), or
  4. its ``verse_id`` is in a held-out chapter (``verse_split.json``).

Training builders call :func:`assert_no_eval_leak` (files) or
:func:`assert_no_eval_leak_rows` (rows in memory). This module never loads a
model.

CLI:
    python -m evals.decontam check PATH [PATH ...] [--splits test dev]
    python -m evals.decontam report --out docs/evaluation/eval_v2/contamination_YYYYMMDD.md
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from evals import splits as sp

SHINGLE = 8
JACCARD_MIN = 0.8
MIN_EXACT_WORDS = 4  # shorter strings ("Amen.") match by chance; report ignores them
TEXT_HIT_FLOOR = 2  # text hits tolerated per input (scripture quoted in a sermon)
TEXT_HIT_RATE = 0.001  # or 0.1 % of rows, whichever is larger
BLOCKING_MIN_WORDS = 8  # builders stop only on texts at least this long; stock phrases are common

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    """Lowercase, NFKC, drop punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _PUNCT.sub(" ", text.replace("'", "").replace("\u2019", ""))
    return " ".join(text.split())


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


def shingles(words: Sequence[str], n: int = SHINGLE) -> set[int]:
    if len(words) < n:
        return set()
    return {_h(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}


@dataclass
class EvalSegment:
    text: str
    split: str  # test | dev | legacy | verse
    sermon_id: str | None = None


class EvalIndex:
    """Exact-hash and 8-gram index over eval segments."""

    def __init__(self, segments: Iterable[EvalSegment], min_words: int = MIN_EXACT_WORDS):
        self.min_words = min_words
        self.segments: list[EvalSegment] = []
        self.exact: dict[int, int] = {}
        self.grams: dict[int, list[int]] = collections.defaultdict(list)
        self._sets: list[set[int]] = []
        for seg in segments:
            norm = normalize(seg.text)
            words = norm.split()
            if len(words) < min_words:
                continue
            idx = len(self.segments)
            self.segments.append(seg)
            self.exact.setdefault(_h(norm), idx)
            g = shingles(words)
            self._sets.append(g)
            for gram in g:
                self.grams[gram].append(idx)

    def match(self, text: str) -> tuple[str, EvalSegment] | None:
        """Return ``('exact'|'near', segment)`` or None."""
        norm = normalize(text)
        words = norm.split()
        if len(words) < self.min_words:
            return None
        hit = self.exact.get(_h(norm))
        if hit is not None:
            return "exact", self.segments[hit]
        g = shingles(words)
        if not g:
            return None
        votes: collections.Counter[int] = collections.Counter()
        for gram in g:
            for idx in self.grams.get(gram, ()):
                votes[idx] += 1
        for idx, shared in votes.most_common(5):
            union = len(g) + len(self._sets[idx]) - shared
            if union and shared / union >= JACCARD_MIN:
                return "near", self.segments[idx]
        return None


def _dg_segments(path: Path) -> Iterator[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    for seg in data.get("segments", []):
        text = seg.get("text") if isinstance(seg, dict) else None
        if isinstance(text, str) and text.strip():
            yield text


def load_eval_segments(
    registry: sp.SermonRegistry,
    splits: Sequence[str] = ("test", "dev"),
    *,
    legacy_benchmark: bool = False,
) -> list[EvalSegment]:
    """English eval segments of the chosen splits.

    test: fresh-eval metadata rows plus Deepgram segments of the test sermons.
    dev:  Deepgram segments of the dev sermons.
    """
    segs: list[EvalSegment] = []
    ids_by_split = {s: registry.ids(s) for s in splits}
    if "test" in splits:
        for row in sp.fresh_eval_rows():
            if row.get("transcription"):
                segs.append(EvalSegment(row["transcription"], "test", row.get("sermon_id")))
    roots = [
        d
        for d in (
            sp.fresh_eval_transcripts_dir(),
            sp.resolve_data("stt-data/deepgram_transcripts"),
            sp.resolve_data("/mnt/d/Data/stt-data/deepgram_transcripts"),
        )
        if d
    ]
    done: set[str] = set()
    for root in roots:
        for path in sorted(root.glob("*.deepgram.json")):
            vid = sp.video_id_from_name(path.name)
            if not vid or vid in done:
                continue
            for label, ids in ids_by_split.items():
                if vid in ids:
                    done.add(vid)
                    segs.extend(EvalSegment(t, label, vid) for t in _dg_segments(path))
    if legacy_benchmark:
        bench = sp.resolve_data("bible_data/synthetic/deepl_sermon_benchmark_500.jsonl")
        if bench:
            segs.extend(
                EvalSegment(r["en"], "legacy", sp.video_id_from_name(r.get("chunk_source", "")))
                for r in sp.iter_jsonl(bench)
                if r.get("en")
            )
    return segs


@dataclass
class LeakReport:
    rows: int = 0
    id_test: int = 0
    id_dev: int = 0
    exact: collections.Counter = field(default_factory=collections.Counter)  # by eval split
    near: collections.Counter = field(default_factory=collections.Counter)
    verse_test: int = 0
    verse_dev: int = 0
    examples: list[dict] = field(default_factory=list)

    @property
    def text_hits(self) -> int:
        return sum(self.exact.values()) + sum(self.near.values())

    @property
    def leaks(self) -> int:
        """Hard leaks: sermon ids, held-out verses, and text hits above the tolerance.

        Sermons quote scripture, so a few exact text hits are expected. Text hits
        count as a leak only above ``max(2, 0.1 % of rows)``. A leaked sermon
        gives hundreds of hits and is caught by its id first.
        """
        hard = self.id_test + self.id_dev + self.verse_test + self.verse_dev
        tolerance = max(TEXT_HIT_FLOOR, int(TEXT_HIT_RATE * self.rows))
        return hard + (self.text_hits if self.text_hits > tolerance else 0)

    def as_dict(self) -> dict:
        return {
            "rows": self.rows,
            "id_test": self.id_test,
            "id_dev": self.id_dev,
            "exact": dict(self.exact),
            "near": dict(self.near),
            "verse_test": self.verse_test,
            "verse_dev": self.verse_dev,
            "examples": self.examples,
        }


def scan_rows(
    rows: Iterable[dict],
    registry: sp.SermonRegistry,
    index: EvalIndex | None,
    *,
    verse: sp.VerseSplit | None = None,
    splits: Sequence[str] = ("test", "dev"),
    max_examples: int = 5,
) -> LeakReport:
    """Count leaks. A row flagged by sermon id is not also counted as a text match."""
    rep = LeakReport()
    for row in rows:
        rep.rows += 1
        vid = sp.row_sermon_id(row)
        split = registry.split_of(vid)
        if split in splits:
            if split in ("test", "mt_test"):
                rep.id_test += 1
            else:
                rep.id_dev += 1
            if len(rep.examples) < max_examples:
                rep.examples.append({"why": f"sermon_id:{split}", "id": vid})
            continue
        if verse is not None and row.get("verse_id") is not None:
            vs = verse.split_of(row["verse_id"])
            if vs in splits:
                if vs == "test":
                    rep.verse_test += 1
                else:
                    rep.verse_dev += 1
                continue
        if index is not None:
            text = sp.row_text(row)
            if text:
                hit = index.match(text)
                if hit:
                    kind, seg = hit
                    (rep.exact if kind == "exact" else rep.near)[seg.split] += 1
                    if len(rep.examples) < max_examples:
                        rep.examples.append({"why": f"{kind}:{seg.split}", "text": text[:80], "sermon": seg.sermon_id})
    return rep


class EvalLeakError(RuntimeError):
    """Raised when a training input contains eval data."""


MT_REGISTRY = sp.REGISTRY_DIR / "mt_splits.json"
MT_SPLITS = ("mt_test", "mt_dev")
# MT trainers guard the STT test split and both MT splits (MT screens run on mt_dev).
MT_TRAIN_GUARD_SPLITS = ("test", "mt_test", "mt_dev")


def load_mt_ids(path: Path | None = None) -> dict[str, set[str]]:
    """Sermon ids of the MT split: ``{"mt_test": {...}, "mt_dev": {...}}`` (empty if no registry)."""
    path = Path(path or MT_REGISTRY)
    if not path.exists():
        return {k: set() for k in MT_SPLITS}
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = {k: {s["id"] for s in data.get(k, [])} for k in MT_SPLITS}
    # sermons added to mt_dev later (dev_v2). The old ``mt_dev`` list stays as it was written.
    ids["mt_dev"] |= {s["id"] for s in data.get("mt_dev_extra", [])}
    return ids


def with_mt_splits(registry: sp.SermonRegistry, splits: Sequence[str]) -> sp.SermonRegistry:
    """Registry whose ``split`` also knows ``mt_test`` and ``mt_dev``.

    A sermon keeps its base split when that split is in ``splits``. Otherwise it
    takes its MT label, so one sermon is protected under either name.
    """
    want = [s for s in MT_SPLITS if s in splits]
    if not want:
        return registry
    mt = load_mt_ids()
    by_id = {k: dict(v) for k, v in registry.by_id.items()}
    for label in want:
        for vid in mt[label]:
            row = by_id.setdefault(vid, {"id": vid, "split": "train"})
            if row["split"] not in splits:
                row["split"] = label
    return sp.SermonRegistry(data=registry.data, by_id=by_id)


def _context(splits: Sequence[str], text: bool, verses: bool):
    registry = with_mt_splits(sp.load_sermon_registry(), splits)
    index = EvalIndex(load_eval_segments(registry, splits), min_words=BLOCKING_MIN_WORDS) if text else None
    verse = sp.load_verse_split() if verses and sp.VERSE_REGISTRY.exists() else None
    return registry, index, verse


def assert_no_eval_leak(
    paths: Iterable[str | Path],
    *,
    splits: Sequence[str] = ("test",),
    text: bool = True,
    verses: bool = False,
) -> dict[str, LeakReport]:
    """Raise :class:`EvalLeakError` if any JSONL path leaks eval data.

    Default checks the frozen test split only (sermon id, and exact or near
    text for strings of at least ``BLOCKING_MIN_WORDS`` words).
    Pass ``splits=("test", "dev")`` and ``verses=True`` for a full check.
    """
    registry, index, verse = _context(splits, text, verses)
    reports: dict[str, LeakReport] = {}
    for path in paths:
        reports[str(path)] = scan_rows(sp.iter_jsonl(Path(path)), registry, index, verse=verse, splits=splits)
    bad = {p: r for p, r in reports.items() if r.leaks}
    if bad:
        lines = [
            f"{p}: {r.leaks} leaking rows of {r.rows} {json.dumps(r.as_dict()['examples'])[:300]}"
            for p, r in bad.items()
        ]
        raise EvalLeakError("eval data found in training input:\n" + "\n".join(lines))
    return reports


def assert_no_eval_leak_rows(
    rows: Iterable[dict],
    label: str = "rows",
    *,
    splits: Sequence[str] = ("test",),
    text: bool = True,
    verses: bool = False,
) -> LeakReport:
    """Same check for rows already in memory (used by the training builders)."""
    registry, index, verse = _context(splits, text, verses)
    rep = scan_rows(rows, registry, index, verse=verse, splits=splits)
    if rep.leaks:
        raise EvalLeakError(f"{label}: {rep.leaks} leaking rows of {rep.rows} {json.dumps(rep.examples)[:300]}")
    return rep


def drop_eval_sermons(items: Iterable, key=lambda x: x, splits: Sequence[str] = ("test", "dev")) -> list:
    """Return ``items`` without the ones whose name or path maps to a test/dev sermon id."""
    registry = sp.load_sermon_registry()
    ids = registry.ids(*splits)
    return [it for it in items if sp.video_id_from_name(str(key(it))) not in ids]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def run_report(date: str) -> tuple[str, dict]:
    registry = sp.load_sermon_registry()
    verse = sp.load_verse_split() if sp.VERSE_REGISTRY.exists() else None
    segments = load_eval_segments(registry, ("test", "dev"), legacy_benchmark=True)
    counts = collections.Counter(seg.split for seg in segments)
    results: dict[str, dict] = {}
    for words in (MIN_EXACT_WORDS, BLOCKING_MIN_WORDS):
        index = EvalIndex(segments, min_words=words)
        for name, kind, rel in sp.TRAINING_CORPORA:
            path = sp.resolve_data(rel)
            if path is None or path.stat().st_size == 0:
                results.setdefault(str(words), {})[name] = {"kind": kind, "missing": True, "path": rel}
                continue
            rep = scan_rows(
                sp.iter_jsonl(path), registry, index, verse=verse if kind == "verse" else None, max_examples=3
            )
            extra = {"sha256": sp.sha256_file(path)} if words == MIN_EXACT_WORDS else {}
            results.setdefault(str(words), {})[name] = {"kind": kind, "path": str(path), **extra, **rep.as_dict()}
    md = render_markdown(date, registry, results, counts)
    return md, results


def _table(results: dict) -> list[str]:
    L = [
        "| Corpus | Kind | Rows | id test | id dev | exact test | exact dev | exact legacy "
        "| near test | near dev | near legacy | verse test | verse dev |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        if r.get("missing"):
            L.append(f"| {name} | {r['kind']} | missing | | | | | | | | | | |")
            continue
        e, n = r["exact"], r["near"]
        L.append(
            f"| {name} | {r['kind']} | {r['rows']} | {r['id_test']} | {r['id_dev']} | {e.get('test', 0)} | "
            f"{e.get('dev', 0)} | {e.get('legacy', 0)} | {n.get('test', 0)} | {n.get('dev', 0)} | "
            f"{n.get('legacy', 0)} | {r['verse_test']} | {r['verse_dev']} |"
        )
    return L


def render_markdown(date: str, registry: sp.SermonRegistry, results: dict, seg_counts) -> str:
    lo, hi = str(MIN_EXACT_WORDS), str(BLOCKING_MIN_WORDS)
    L = [f"# Eval v2 contamination report ({date})", ""]
    L.append(
        "Tool: `python -m evals.decontam report`. Registry: `evals/registry/sermon_splits.json`. "
        "Do not edit this file. Add a new dated report instead."
    )
    L += ["", "## Method", ""]
    L.append("- A row leaks by sermon id when its `file_name` or `chunk_source` names a test or dev sermon.")
    L.append(
        "- A row leaks by text when its English text (normalized: lowercase, no punctuation) is equal "
        f"to an eval segment (exact) or has 8-gram Jaccard >= {JACCARD_MIN} (near)."
    )
    L.append("- A row that is already counted by sermon id is not counted again by text.")
    L.append(
        "- `legacy` is the 480-row `deepl_sermon_benchmark_500.jsonl`. It is the old benchmark, "
        "not an eval v2 split. It checks the tool against the audit (210 of 480 verbatim in training)."
    )
    L.append("- Eval segments indexed: " + ", ".join(f"{k} {v}" for k, v in sorted(seg_counts.items())) + ".")
    counts = registry.data["counts"]
    L.append(
        f"- Registry: test {counts.get('test', 0)}, dev {counts.get('dev', 0)}, train {counts.get('train', 0)} sermons."
    )
    L += ["", f"## Counts per corpus, texts of {MIN_EXACT_WORDS} words or more", ""]
    L.append("Most text hits here are stock phrases (for example hymn lines and greetings).")
    L += ["", *_table(results[lo])]
    L += ["", f"## Counts per corpus, texts of {BLOCKING_MIN_WORDS} words or more (builder gate)", ""]
    L.append(
        "Training builders stop on this table: a sermon-id hit is an error. Text hits are an error only above max(2, 0.1 % of rows), because sermons quote scripture."
    )
    L += ["", *_table(results[hi])]
    audit = sp.load_verse_split().data.get("existing_v2_holdout_audit") if sp.VERSE_REGISTRY.exists() else None
    if audit:
        L += ["", "## Existing verse holdout (`verse_pairs_test_v2.jsonl`)", ""]
        L.append(f"- Rows: {audit['test_v2_rows']} ({audit['test_v2_unique_verse_ids']} unique verse ids).")
        L.append(f"- Rows whose verse id is also in the train pool: {audit['rows_whose_verse_id_is_in_train_pool']}.")
        L.append(
            f"- Rows in a chapter that is also in the train pool: {audit['rows_in_a_chapter_that_is_in_train_pool']}."
        )
        L.append(
            f"- Rows whose English text is also in the train pool: {audit['rows_with_identical_english_in_train_pool']}."
        )
        L.append(f"- Rows that fall in the new held-out chapters: {audit['rows_inside_the_new_heldout_chapters']}.")
        L.append(
            "- The holdout is a random draw. Each verse has up to ten translation pairs, so the same verse "
            "stays in train under another pair."
        )
    L += ["", "## Source files", "", "| Corpus | sha256 (first 16) |", "|---|---|"]
    for name, r in results[lo].items():
        if not r.get("missing"):
            L.append(f"| {name} | `{r['sha256'][:16]}` |")
    L += ["", "## Notes", ""]
    L.append(
        "- `id dev` for the Whisper corpora shows how much dev audio W12 to W17 saw. "
        "A dev STT score is clean only for a model that is retrained without dev and test."
    )
    L.append(
        "- `verse test` and `verse dev` count train rows in held-out chapters "
        "(`evals/registry/verse_split.json`). Remove these rows before the next verse-based Gemma or Marian run."
    )
    L.append(
        "- Sermon ids are not in `deepl_sermon_pairs_5000`, `hybrid_sermon_pairs` and "
        "`hybrid_sermon_pairs_1800` (the `source` field is `deepl` or `12b`). Only text checks apply to them."
    )
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("paths", nargs="+")
    c.add_argument("--splits", nargs="+", default=["test"])
    c.add_argument("--verses", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--date", default="2026-12-16")
    r.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "check":
        try:
            reps = assert_no_eval_leak(args.paths, splits=tuple(args.splits), verses=args.verses)
        except EvalLeakError as exc:
            print(exc)
            return 1
        print(json.dumps({p: r.as_dict() for p, r in reps.items()}, indent=1))
        return 0
    md, results = run_report(args.date)
    args.out.write_text(md, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
