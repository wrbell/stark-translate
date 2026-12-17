"""Sermon and verse split registry for eval v2.

This module assigns every known sermon to exactly one split (test, dev,
train) and names held-out Bible chapters. It reads small files and metadata
only. It never loads a model.

Registries (committed, small):
    evals/registry/sermon_splits.json
    evals/registry/verse_split.json

Rebuild: ``python -m evals.splits build-sermons`` and
``python -m evals.splits build-verses``. Both are deterministic for the same
input files and seed.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_DIR = PROJECT_ROOT / "evals" / "registry"
SERMON_REGISTRY = REGISTRY_DIR / "sermon_splits.json"
VERSE_REGISTRY = REGISTRY_DIR / "verse_split.json"

CUTOFF = "2026-03-14"  # train on sermons up to this date; later ones are eval
SEED = 20261216
SPLITS = ("test", "dev", "train")

# The four sermons held out since W12. They are in no training file.
FRESH_EVAL_IDS = ("4Es8SrciqV0", "vRT5RswIHu8", "FOVTvZednUQ", "yOzWGOTvTaA")

# Where the large, untracked data lives. A git worktree has none of it, so
# search several roots in order.
_EXTRA_ROOTS = (Path("/mnt/d/Data/stt-data"),)


def data_roots() -> list[Path]:
    roots = [PROJECT_ROOT]
    for var in ("STARK_DATA_ROOT", "STARK_REPO"):
        if os.environ.get(var):
            roots.append(Path(os.environ[var]))
    roots.extend(_EXTRA_ROOTS)
    seen: list[Path] = []
    for r in roots:
        if r not in seen:
            seen.append(r)
    return seen


def resolve_data(rel: str | Path) -> Path | None:
    """Return the first existing path for ``rel`` under the known data roots."""
    p = Path(rel)
    if p.is_absolute():
        return p if p.exists() else None
    for root in data_roots():
        cand = root / p
        if cand.exists():
            return cand
    return None


# ---------------------------------------------------------------------------
# Training corpora (name, kind, candidate paths). Used for exposure and decontam.
# kind: whisper (file_name rows), mt_sermon (en/es rows with chunk_source),
#       mt (en/es rows, no sermon id), verse (verse_id rows), pref (prompt rows)
# ---------------------------------------------------------------------------

_STT = "/mnt/d/Data/stt-data"
TRAINING_CORPORA: tuple[tuple[str, str, str], ...] = (
    ("whisper_sttdata_198k", "whisper", f"{_STT}/whisper_dataset_sttdata/train/metadata.jsonl"),
    ("whisper_sttdata_top17k", "whisper", f"{_STT}/whisper_dataset_sttdata_top17k/train/metadata.jsonl"),
    ("whisper_w14_combined", "whisper", f"{_STT}/whisper_dataset_w14_combined/train/metadata.jsonl"),
    ("whisper_w15_hard", "whisper", f"{_STT}/whisper_dataset_w15_hard/train/metadata.jsonl"),
    ("whisper_w15b_hard", "whisper", f"{_STT}/whisper_dataset_w15b_hard/train/metadata.jsonl"),
    ("whisper_w16_mixed", "whisper", f"{_STT}/whisper_dataset_w16_mixed/train/metadata.jsonl"),
    ("whisper_w17_mixed", "whisper", f"{_STT}/whisper_dataset_w17_mixed/train/metadata.jsonl"),
    ("whisper_deepgram_train", "whisper", "stark_data/whisper_dataset_deepgram/train/metadata.jsonl"),
    ("whisper_deepgram_eval", "whisper", "stark_data/whisper_dataset_deepgram/eval/metadata.jsonl"),
    ("mt_deepl_sermon_pairs_5000", "mt_sermon", "bible_data/synthetic/deepl_sermon_pairs_5000.jsonl"),
    ("mt_deepl_sermon_pairs_10000", "mt_sermon", "bible_data/synthetic/deepl_sermon_pairs_10000.jsonl"),
    ("mt_deepl_sermon_pairs_full", "mt_sermon", "bible_data/synthetic/deepl_sermon_pairs_full.jsonl"),
    ("mt_deepl_sermon_pairs_kiwi85", "mt_sermon", "bible_data/synthetic/deepl_sermon_pairs_kiwi85.jsonl"),
    ("mt_hybrid_sermon_pairs", "mt_sermon", "bible_data/synthetic/hybrid_sermon_pairs.jsonl"),
    ("mt_hybrid_sermon_pairs_1800", "mt_sermon", "bible_data/synthetic/hybrid_sermon_pairs_1800.jsonl"),
    ("mt_hybrid_sermon_pairs_5000", "mt_sermon", "bible_data/synthetic/hybrid_sermon_pairs_5000.jsonl"),
    ("mt_v1_mixed", "mt", "bible_data/v1_corpus/mixed.jsonl"),
    ("mt_v1_mixed_v1.1", "mt", "bible_data/v1_corpus/mixed_v1.1.jsonl"),
    ("mt_hymn_pairs_pd", "mt", "bible_data/hymns/hymn_pairs_pd.jsonl"),
    ("verse_pairs_train_v2", "verse", "bible_data/aligned/verse_pairs_train_v2.jsonl"),
    ("verse_pairs_train_v1", "verse", "bible_data/aligned/verse_pairs_train.jsonl"),
    ("pref_v1.1_triples", "pref", "preference/v1.1_triples.jsonl"),
    ("pref_v1.1_candidates", "pref", "preference/v1.1_candidates.jsonl"),
    ("pref_sources_2k", "pref", "preference/sources_2k.jsonl"),
)

_PROMPT_PREFIX = "Translate the following English text to Spanish. Output only the translation, nothing else."


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Yield dict rows from a .jsonl file (or a .json list). Skips blank lines."""
    path = Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        yield from (r for r in data if isinstance(r, dict))
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    yield row


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def video_id_from_name(name: str) -> str | None:
    """Return the 11-char YouTube id at the end of a chunk/file/stem name.

    Handles ``Title_(3_22_26)_ID_00012.wav``, ``Title_ID.wav``,
    ``Title_ID.deepgram.json`` and bare ``Title_ID``. Returns None when the
    name does not end in ``_<11 chars>``.
    """
    base = os.path.basename(str(name))
    for suffix in (".deepgram.json", ".whisper.json", ".wav", ".json", ".mp3", ".flac"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    base = re.sub(r"_\d{3,6}$", "", base)
    if len(base) < 12 or base[-12] != "_":
        return None
    vid = base[-11:]
    return vid if _ID_RE.match(vid) else None


def row_sermon_id(row: dict) -> str | None:
    """Sermon id of a training row, if the row carries one."""
    for key in ("file_name", "audio_path", "chunk_source"):
        val = row.get(key)
        if isinstance(val, str) and val:
            vid = video_id_from_name(val)
            if vid:
                return vid
    return None


def row_text(row: dict) -> str | None:
    """English text of a training row (None when there is none)."""
    for key in ("en", "_en", "transcription", "text"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        text = prompt.strip()
        if text.startswith(_PROMPT_PREFIX):
            text = text[len(_PROMPT_PREFIX) :].strip()
        return text
    return None


# ---------------------------------------------------------------------------
# Fresh-eval resolver (the "eval/metadata.jsonl is empty" naming trap)
# ---------------------------------------------------------------------------

FRESH_EVAL_METADATA_CANDIDATES = (
    "stark_data/eval_fresh_dataset/train/metadata.jsonl",  # the real rows (2,706)
    "stark_data/eval_fresh_dataset/eval/metadata.jsonl",  # empty; kept as a fallback
    "stark_data/eval_fresh_dataset/metadata.jsonl",
)
FRESH_EVAL_TRANSCRIPTS_DIR = "stark_data/eval_fresh_transcripts"


def fresh_eval_metadata_path() -> Path | None:
    """Return the first non-empty fresh-eval metadata file.

    The directory is named ``eval_fresh_dataset``, but its ``eval/`` split is
    empty and the rows sit in ``train/``. Do not move the files: other scripts
    read these paths. Use this resolver instead of a hard-coded split name.
    """
    for rel in FRESH_EVAL_METADATA_CANDIDATES:
        p = resolve_data(rel)
        if p is not None and p.stat().st_size > 0:
            return p
    return None


def fresh_eval_rows() -> list[dict]:
    """Rows ``{file_name, transcription, sermon_id}`` of the fresh eval set."""
    path = fresh_eval_metadata_path()
    if path is None:
        return []
    rows = []
    for row in iter_jsonl(path):
        out = dict(row)
        out["sermon_id"] = row_sermon_id(row)
        rows.append(out)
    return rows


def fresh_eval_transcripts_dir() -> Path | None:
    return resolve_data(FRESH_EVAL_TRANSCRIPTS_DIR)


# ---------------------------------------------------------------------------
# Sermon universe
# ---------------------------------------------------------------------------

_DATE_RE = re.compile(r"(\d{1,2})[/_\u29f8](\d{1,2})[/_\u29f8](\d{4}|\d{2})(?!\d)")


def parse_date(text: str) -> str | None:
    """Parse the first M/D/YY (or M_D_YY) date in a title; return ISO date."""
    m = _DATE_RE.search(text or "")
    if not m:
        return None
    mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    y = y + 2000 if y < 100 else y
    if not (1 <= mo <= 12 and 1 <= d <= 31 and 2000 <= y <= 2100):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


def guess_type(title: str) -> str:
    t = (title or "").lower()
    if "conference" in t:
        return "conference"
    if "gospel" in t:
        return "gospel"
    if "teaching" in t or "ministry" in t or "bible study" in t:
        return "ministry"
    return "unknown"


def split_speakers(raw: str | None) -> list[str]:
    """Split ``'A & B'`` / ``'A and B'`` / ``'A, B'`` into normalized names."""
    if not raw:
        return []
    parts = re.split(r"\s*(?:&|,|;|/|\band\b)\s*", raw, flags=re.IGNORECASE)
    return sorted({re.sub(r"\s+", " ", p).strip().lower() for p in parts if p.strip()})


@dataclass
class Sermon:
    id: str
    title: str = ""
    date: str | None = None
    type: str = "unknown"
    speakers: str | None = None
    accent: str | None = None
    sources: list[str] = field(default_factory=list)
    seen_in: list[str] = field(default_factory=list)
    split: str = "train"
    flags: list[str] = field(default_factory=list)


def collect_sermons() -> tuple[dict[str, Sermon], dict[str, dict]]:
    """Gather every known sermon from the manifest, catalog and transcripts.

    Returns ``(sermons_by_id, source_files)``; ``source_files`` maps a source
    name to ``{path, sha256, bytes}`` for the registry.
    """
    sermons: dict[str, Sermon] = {}
    files: dict[str, dict] = {}

    def note_file(name: str, path: Path | None, *, digest: bool = True) -> None:
        if path is None:
            return
        files[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path) if digest else None}

    def get(vid: str) -> Sermon:
        return sermons.setdefault(vid, Sermon(id=vid))

    # 1. manifest (richest: speakers, accent, type, date)
    manifest = resolve_data("stt-data/manifest_d_drive.json")
    if manifest:
        note_file("manifest_d_drive", manifest.resolve())
        for item in json.loads(manifest.read_text(encoding="utf-8")):
            s = get(item["video_id"])
            s.title = s.title or item.get("title", "")
            s.date = s.date or item.get("date")
            s.type = item.get("type") or s.type
            s.speakers = item.get("speakers") or s.speakers
            s.accent = item.get("accent") or s.accent
            s.sources.append("manifest")
    # 2. playlist catalog
    catalog = resolve_data("stark_data/playlist_catalog.json")
    if catalog:
        note_file("playlist_catalog", catalog)
        for item in json.loads(catalog.read_text(encoding="utf-8")):
            s = get(item["video_id"])
            s.title = s.title or item.get("title", "")
            if s.type == "unknown" and item.get("playlist_type"):
                s.type = item["playlist_type"]
            s.sources.append("catalog")
    # 3. deepgram transcript file names (329 files, 328 ids)
    dg = resolve_data("stt-data/deepgram_transcripts") or resolve_data("/mnt/d/Data/stt-data/deepgram_transcripts")
    if dg and dg.is_dir():
        names = sorted(p.name for p in dg.iterdir() if p.name.endswith(".deepgram.json"))
        files["deepgram_transcripts_listing"] = {
            "path": str(dg),
            "bytes": len(names),
            "sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        }
        for name in names:
            vid = video_id_from_name(name)
            if not vid:
                continue
            s = get(vid)
            stem = name[: -len(".deepgram.json")]
            if not s.title:
                s.title = stem[:-12].replace("_", " ").strip()
            s.sources.append("deepgram")
    # 4. fresh-eval files
    fe = fresh_eval_metadata_path()
    if fe:
        note_file("eval_fresh_metadata", fe)
        for vid in {r["sermon_id"] for r in fresh_eval_rows() if r["sermon_id"]}:
            s = get(vid)
            s.sources.append("eval_fresh")
    ft = fresh_eval_transcripts_dir()
    if ft:
        for p in sorted(ft.glob("*.deepgram.json")):
            vid = video_id_from_name(p.name)
            if vid:
                s = get(vid)
                s.title = s.title or p.name[: -len(".deepgram.json")][:-12].replace("\u29f8", "/")
                note_file(f"eval_fresh_transcript_{vid}", p)
    for s in sermons.values():
        s.title = s.title.replace("\u29f8", "/")
        s.date = s.date or parse_date(s.title)
        if s.type == "unknown":
            s.type = guess_type(s.title)
        s.sources = sorted(set(s.sources))
    return sermons, files


def scan_exposure(corpora: Iterable[tuple[str, str, str]] = TRAINING_CORPORA) -> tuple[dict, dict]:
    """Map sermon id -> corpus names that contain it.

    Returns ``(exposure, corpus_files)``. Corpora missing on this machine are
    listed with ``path: None``.
    """
    exposure: dict[str, set[str]] = collections.defaultdict(set)
    corpus_files: dict[str, dict] = {}
    for name, kind, rel in corpora:
        path = resolve_data(rel)
        if path is None or path.stat().st_size == 0:
            corpus_files[name] = {"kind": kind, "path": None}
            continue
        corpus_files[name] = {
            "kind": kind,
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for row in iter_jsonl(path):
            vid = row_sermon_id(row)
            if vid:
                exposure[vid].add(name)
    return {k: sorted(v) for k, v in exposure.items()}, corpus_files


def _rank(vid: str, seed: int) -> str:
    return hashlib.sha1(f"{seed}|{vid}".encode()).hexdigest()


def assign_splits(
    sermons: dict[str, Sermon],
    exposure: dict[str, list[str]],
    *,
    cutoff: str = CUTOFF,
    seed: int = SEED,
    dev_target: int = 14,
    fresh_ids: Iterable[str] = FRESH_EVAL_IDS,
) -> dict[str, Sermon]:
    """Assign each sermon to exactly one of test, dev, train. Deterministic.

    test: fresh-eval ids and other post-cutoff sermons, but only when no
          training file contains them (a trained-on sermon cannot be a test).
    dev:  ``dev_target`` sermons from before the cutoff, with a Deepgram
          transcript, in no MT training corpus; stratified by type (round-robin, biggest type first), with
          distinct known speakers preferred; fewest Whisper corpora first.
    train: everything else.
    """
    fresh = set(fresh_ids)
    for s in sermons.values():
        s.seen_in = list(exposure.get(s.id, []))
        s.split = "train"
        s.flags = []
    for s in sermons.values():
        post = bool(s.date and s.date > cutoff) or s.id in fresh
        if post and not s.seen_in:
            s.split = "test"
        elif post:
            s.flags.append("post_cutoff_seen_in_training")

    def mt_seen(s: Sermon) -> bool:
        return any(c.startswith(("mt_", "pref_", "verse_")) for c in s.seen_in)

    def has_transcript(s: Sermon) -> bool:
        return "deepgram" in s.sources or "eval_fresh" in s.sources

    for s in sermons.values():
        if not has_transcript(s):
            s.flags.append("no_transcript")
    cands = [
        s
        for s in sermons.values()
        if s.split == "train" and not (s.date and s.date > cutoff) and not mt_seen(s) and has_transcript(s)
    ]
    by_type: dict[str, list[Sermon]] = collections.defaultdict(list)
    for s in cands:
        by_type[s.type].append(s)
    for lst in by_type.values():
        lst.sort(key=lambda s: (len(s.seen_in), _rank(s.id, seed)))
    order = sorted(by_type, key=lambda t: (-len(by_type[t]), t))
    chosen: list[Sermon] = []
    used_speakers: set[str] = set()
    while len(chosen) < dev_target and any(by_type.values()):
        for t in order:
            if len(chosen) >= dev_target or not by_type[t]:
                continue
            pick = next((s for s in by_type[t] if not (set(split_speakers(s.speakers)) & used_speakers)), by_type[t][0])
            by_type[t].remove(pick)
            chosen.append(pick)
            used_speakers.update(split_speakers(pick.speakers))
    for s in chosen:
        s.split = "dev"
        s.flags.append("dev_seen_by_whisper" if s.seen_in else "dev_unseen")
    return sermons


def speaker_overlap(sermons: dict[str, Sermon]) -> dict:
    """Report test/dev vs train speaker overlap on the sermons with known speakers."""
    names = {sp: set() for sp in SPLITS}
    known = collections.Counter()
    for s in sermons.values():
        sp = split_speakers(s.speakers)
        if sp:
            known[s.split] += 1
            names[s.split].update(sp)
    total = collections.Counter(s.split for s in sermons.values())
    return {
        "sermons_per_split": dict(total),
        "sermons_with_known_speakers": dict(known),
        "test_speakers": sorted(names["test"]),
        "dev_speakers": sorted(names["dev"]),
        "test_train_overlap": sorted(names["test"] & names["train"]),
        "dev_train_overlap": sorted(names["dev"] & names["train"]),
        "note": "Speakers come only from the 39-entry manifest; unknown for the rest. "
        "Speaker-disjointness is reported, not enforced.",
    }


def build_sermon_registry(*, dev_target: int = 14, seed: int = SEED, generated: str = "2026-12-16") -> dict:
    sermons, files = collect_sermons()
    exposure, corpus_files = scan_exposure()
    assign_splits(sermons, exposure, dev_target=dev_target, seed=seed)
    counts = collections.Counter(s.split for s in sermons.values())
    by_type = {sp: dict(collections.Counter(s.type for s in sermons.values() if s.split == sp)) for sp in SPLITS}
    return {
        "schema": 1,
        "generated": generated,
        "cutoff": CUTOFF,
        "seed": seed,
        "rules": [
            "Every sermon id appears once, in test, dev or train.",
            "test: frozen. Fresh-eval ids and post-cutoff sermons that no training file contains.",
            "dev: before the cutoff, with a transcript, in no MT corpus, stratified by type. Whisper W12-W17 saw the dev "
            "audio; STT dev scores are clean only for a model retrained without dev and test.",
            "A training builder must exclude test and dev ids (evals.decontam).",
        ],
        "counts": dict(counts),
        "counts_by_type": by_type,
        "speaker_overlap": speaker_overlap(sermons),
        "source_files": files,
        "corpus_files": corpus_files,
        "sermons": [
            {
                "id": s.id,
                "split": s.split,
                "title": s.title,
                "date": s.date,
                "type": s.type,
                "speakers": s.speakers,
                "accent": s.accent,
                "seen_in": s.seen_in,
                "flags": s.flags,
            }
            for s in sorted(sermons.values(), key=lambda s: s.id)
        ],
    }


# ---------------------------------------------------------------------------
# Registry access
# ---------------------------------------------------------------------------


@dataclass
class SermonRegistry:
    data: dict
    by_id: dict[str, dict]

    def ids(self, *splits: str) -> set[str]:
        want = set(splits or SPLITS)
        return {i for i, s in self.by_id.items() if s["split"] in want}

    def split_of(self, vid: str | None) -> str | None:
        s = self.by_id.get(vid) if vid else None
        return s["split"] if s else None


def load_sermon_registry(path: Path | None = None) -> SermonRegistry:
    data = json.loads(Path(path or SERMON_REGISTRY).read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in data["sermons"]}
    if len(by_id) != len(data["sermons"]):
        raise ValueError("duplicate sermon id in registry")
    return SermonRegistry(data=data, by_id=by_id)


def add_sermons(
    entries: Iterable[dict],
    split: str = "test",
    tag: str | None = None,
    path: Path | None = None,
    move_tagged: bool = False,
) -> int:
    """Add new sermons to the registry file. Return how many were added.

    Each entry needs ``id``; ``title``, ``date``, ``type`` are optional. A known
    id is never moved: a sermon in train, dev or test stays there (so a sermon
    in training cannot become a test sermon by a late call). Counts are updated.
    One exception: with ``move_tagged`` a sermon that already carries ``tag`` may move
    between dev and test (used to cut the fresh sermons into two halves).
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    path = Path(path or SERMON_REGISTRY)
    data = json.loads(path.read_text(encoding="utf-8"))
    known = {s["id"]: s for s in data["sermons"]}
    added = 0
    for e in entries:
        vid = e["id"]
        if vid in known:
            if (
                known[vid]["split"] != split
                and move_tagged
                and tag in known[vid]["flags"]
                and known[vid]["split"] != "train"
            ):
                known[vid]["split"] = split
            elif known[vid]["split"] != split:
                raise ValueError(f"{vid} is already in split {known[vid]['split']}")
            if tag and tag not in known[vid]["flags"]:
                known[vid]["flags"].append(tag)
            continue
        rec = {
            "id": vid,
            "split": split,
            "title": e.get("title", ""),
            "date": e.get("date"),
            "type": e.get("type", "unknown"),
            "speakers": e.get("speakers"),
            "accent": e.get("accent"),
            "seen_in": [],
            "flags": [tag] if tag else [],
        }
        data["sermons"].append(rec)
        known[vid] = rec
        added += 1
    data["sermons"].sort(key=lambda s: s["id"])
    data["counts"] = dict(collections.Counter(s["split"] for s in data["sermons"]))
    data["counts_by_type"] = {
        sp: dict(collections.Counter(s["type"] for s in data["sermons"] if s["split"] == sp)) for sp in SPLITS
    }
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return added


def eval_sermon_ids(registry: SermonRegistry | None = None) -> set[str]:
    """Ids a training builder must exclude (test and dev)."""
    return (registry or load_sermon_registry()).ids("test", "dev")


# ---------------------------------------------------------------------------
# Verse split (by chapter)
# ---------------------------------------------------------------------------

_VERSE_BUCKETS = (
    (5852, "pentateuch"),
    (12930, "history"),
    (18383, "poetry"),
    (23145, "prophets"),
    (27610, "gospels_acts"),
    (10**9, "epistles_rev"),
)


def _bucket(verse_id: int) -> str:
    return next(name for bound, name in _VERSE_BUCKETS if verse_id <= bound)


def read_chapter_table(sqlite_path: Path) -> list[dict]:
    """Chapters of the KJV (verse_id is the 1-based KJV row order, 1..31102)."""
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        books = dict(con.execute("select id, name from KJV_books"))
        rows = con.execute("select id, book_id, chapter from KJV_verses order by id").fetchall()
    finally:
        con.close()
    chapters: list[dict] = []
    for vid, book_id, chapter in rows:
        if chapters and chapters[-1]["book_id"] == book_id and chapters[-1]["chapter"] == chapter:
            chapters[-1]["end"] = vid
        else:
            chapters.append({"book_id": book_id, "book": books[book_id], "chapter": chapter, "start": vid, "end": vid})
    return chapters


def pick_heldout_chapters(chapters: list[dict], *, test_verses: int = 1000, dev_verses: int = 500, seed: int = SEED):
    """Pick test then dev chapters, per bucket, no two chosen chapters adjacent."""
    total = chapters[-1]["end"]
    taken: set[tuple[int, int]] = set()
    out: dict[str, list[dict]] = {"test": [], "dev": []}
    buckets: dict[str, list[dict]] = collections.defaultdict(list)
    for ch in chapters:
        buckets[_bucket(ch["start"])].append(ch)
    for label, target in (("test", test_verses), ("dev", dev_verses)):
        for name in sorted(buckets):
            chs = buckets[name]
            quota = round(target * sum(c["end"] - c["start"] + 1 for c in chs) / total)
            got = 0
            for ch in sorted(chs, key=lambda c: _rank(f"{c['book_id']}:{c['chapter']}", seed)):
                if got >= quota:
                    break
                key = (ch["book_id"], ch["chapter"])
                near = {(key[0], key[1] - 1), (key[0], key[1] + 1), key}
                if near & taken:
                    continue
                taken.add(key)
                out[label].append(ch)
                got += ch["end"] - ch["start"] + 1
    for label in out:
        out[label].sort(key=lambda c: c["start"])
    return out


def _ranges(chs: list[dict]) -> list[list[int]]:
    return [[c["start"], c["end"]] for c in chs]


def build_verse_registry(sqlite_path: Path, *, seed: int = SEED, generated: str = "2026-12-16") -> dict:
    chapters = read_chapter_table(sqlite_path)
    picks = pick_heldout_chapters(chapters, seed=seed)
    reg = {
        "schema": 1,
        "generated": generated,
        "seed": seed,
        "source": {"chapter_table": str(sqlite_path), "sha256": sha256_file(sqlite_path)},
        "rule": "verse_id is the KJV row order (1..31102) shared by all ten translation pairs. A chapter "
        "in test or dev must be absent from every verse training corpus, in every translation pair.",
        "test_chapters": [[c["book"], c["chapter"]] for c in picks["test"]],
        "dev_chapters": [[c["book"], c["chapter"]] for c in picks["dev"]],
        "test_ranges": _ranges(picks["test"]),
        "dev_ranges": _ranges(picks["dev"]),
        "test_verses": sum(c["end"] - c["start"] + 1 for c in picks["test"]),
        "dev_verses": sum(c["end"] - c["start"] + 1 for c in picks["dev"]),
        "chapter_table": [[c["book"], c["chapter"], c["start"], c["end"]] for c in chapters],
    }
    return reg


@dataclass
class VerseSplit:
    data: dict
    _starts: dict[str, list[int]]
    _ends: dict[str, list[int]]

    def split_of(self, verse_id) -> str | None:
        try:
            vid = int(verse_id)
        except (TypeError, ValueError):
            return None
        for label in ("test", "dev"):
            starts = self._starts[label]
            i = bisect.bisect_right(starts, vid) - 1
            if i >= 0 and vid <= self._ends[label][i]:
                return label
        return None

    def chapter_of(self, verse_id) -> tuple[str, int] | None:
        vid = int(verse_id)
        table = self.data["chapter_table"]
        starts = [c[2] for c in table]
        i = bisect.bisect_right(starts, vid) - 1
        if i < 0 or vid > table[i][3]:
            return None
        return table[i][0], table[i][1]


def load_verse_split(path: Path | None = None) -> VerseSplit:
    data = json.loads(Path(path or VERSE_REGISTRY).read_text(encoding="utf-8"))
    starts = {k: [r[0] for r in data[f"{k}_ranges"]] for k in ("test", "dev")}
    ends = {k: [r[1] for r in data[f"{k}_ranges"]] for k in ("test", "dev")}
    return VerseSplit(data=data, _starts=starts, _ends=ends)


def audit_existing_verse_holdout(vs: VerseSplit, test_path: Path, train_path: Path) -> dict:
    """How much the current random 500-verse holdout overlaps the train pool."""
    train_ids: set[int] = set()
    train_chapters: set[tuple[str, int]] = set()
    train_en: set[str] = set()
    for row in iter_jsonl(train_path):
        vid = row.get("verse_id")
        if isinstance(vid, int):
            train_ids.add(vid)
            ch = vs.chapter_of(vid)
            if ch:
                train_chapters.add(ch)
        if isinstance(row.get("en"), str):
            train_en.add(" ".join(row["en"].lower().split()))
    rows = list(iter_jsonl(test_path))
    shared_id = shared_ch = same_en = in_new_heldout = 0
    for row in rows:
        vid = row["verse_id"]
        shared_id += vid in train_ids
        shared_ch += vs.chapter_of(vid) in train_chapters
        same_en += " ".join(row["en"].lower().split()) in train_en
        in_new_heldout += vs.split_of(vid) is not None
    return {
        "test_v2_rows": len(rows),
        "test_v2_unique_verse_ids": len({r["verse_id"] for r in rows}),
        "rows_whose_verse_id_is_in_train_pool": shared_id,
        "rows_in_a_chapter_that_is_in_train_pool": shared_ch,
        "rows_with_identical_english_in_train_pool": same_en,
        "rows_inside_the_new_heldout_chapters": in_new_heldout,
        "test_path": str(test_path),
        "test_sha256": sha256_file(test_path),
        "train_path": str(train_path),
        "train_sha256": sha256_file(train_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-sermons", help="rebuild evals/registry/sermon_splits.json")
    b.add_argument("--dev-target", type=int, default=14)
    b.add_argument("--out", type=Path, default=SERMON_REGISTRY)
    v = sub.add_parser("build-verses", help="rebuild evals/registry/verse_split.json")
    v.add_argument(
        "--sqlite", type=Path, default=Path("/mnt/d/Data/stt-data/bible_data/scrollmapper/formats/sqlite/KJV.db")
    )
    v.add_argument("--out", type=Path, default=VERSE_REGISTRY)
    sub.add_parser("fresh-eval", help="print where the fresh-eval rows are")
    args = ap.parse_args(argv)

    if args.cmd == "build-sermons":
        reg = build_sermon_registry(dev_target=args.dev_target)
        args.out.write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"counts": reg["counts"], "by_type": reg["counts_by_type"]}, indent=1))
    elif args.cmd == "build-verses":
        reg = build_verse_registry(args.sqlite)
        vs = VerseSplit(
            reg,
            {k: [r[0] for r in reg[f"{k}_ranges"]] for k in ("test", "dev")},
            {k: [r[1] for r in reg[f"{k}_ranges"]] for k in ("test", "dev")},
        )
        test_p, train_p = (
            resolve_data("bible_data/aligned/verse_pairs_test_v2.jsonl"),
            resolve_data("bible_data/aligned/verse_pairs_train_v2.jsonl"),
        )
        if test_p and train_p:
            reg["existing_v2_holdout_audit"] = audit_existing_verse_holdout(vs, test_p, train_p)
        args.out.write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: reg[k] for k in ("test_verses", "dev_verses")}), reg.get("existing_v2_holdout_audit"))
    else:
        p = fresh_eval_metadata_path()
        print(p, len(fresh_eval_rows()) if p else 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
