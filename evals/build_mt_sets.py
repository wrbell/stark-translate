"""Build the Eval v2 MT sets: ``mt_sermon_en_es``, ``mt_sermon_es_en`` and ``mt_scripture``.

Stages (each can run alone; all large output goes under ``$STARK_EVAL_DATA``):

    python -m evals.build_mt_sets registry   # clean-sermon check, writes evals/registry/mt_splits.json
    python -m evals.build_mt_sets sample     # segment, tag and sample sermon segments
    python -m evals.build_mt_sets refs       # LLM references (k = 2) and judge adjudication
    python -m evals.build_mt_sets scripture  # verse set from the held-out chapters
    python -m evals.build_mt_sets finalize   # write the JSONL sets and the sha256 entries
    python -m evals.build_mt_sets report     # docs/evaluation/eval_v2/mt_sets_20261216.md

The module loads no model. LLM calls go through ``evals.llm`` (``batch_json``).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from evals import decontam as dc
from evals import llm
from evals import splits as sp

MT_REGISTRY = dc.MT_REGISTRY
SETS_REGISTRY = sp.REGISTRY_DIR / "sets.json"
GLOSSARY_REL = "bible_data/glossary/tier2_master.json"
MIN_WORDS, MAX_WORDS, LONG_WORDS = 8, 60, 40
TEXT_HIT_EXCLUDE = 3  # a sermon with this many 8-gram hits in MT/pref corpora is not clean
MIN_SERMON_WORDS = 1500
TEST_TARGET, DEV_TARGET = 26, 12
# stratum quotas as a share of a set; "plain" takes the rest
QUOTA = {"scripture_quote": 100 / 700, "name": 80 / 700, "term": 100 / 700, "long": 100 / 700}
STRATA_ORDER = ("scripture_quote", "name", "term", "long", "plain")
GENERATED = "2026-12-16"


def work_dir() -> Path:
    d = Path(os.environ.get("STARK_EVAL_DATA", "/mnt/e/data/eval_v2")) / "mt_work"
    d.mkdir(parents=True, exist_ok=True)
    return d


def set_dir(name: str) -> Path:
    d = Path(os.environ.get("STARK_EVAL_DATA", "/mnt/e/data/eval_v2")) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    return list(sp.iter_jsonl(path))


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

_ABBREV = ("Mr", "Mrs", "Ms", "Dr", "St", "vs", "Rev", "Jr", "Sr", "No")
_SENT_END = re.compile(r"(?<=[.?!])([\"')\]]*)\s+(?=[\"'(\[]?[A-Z0-9])")
_CLAUSE = re.compile(r"(?<=[,;:\u2014])\s+")


def words(text: str) -> list[str]:
    return text.split()


def split_sentences(text: str) -> list[str]:
    """Split on . ? ! followed by a capital. Abbreviations do not end a sentence."""
    text = " ".join(text.split())
    out, start = [], 0
    for m in _SENT_END.finditer(text):
        head = text[start : m.start()]
        last = head.rsplit(" ", 1)[-1].rstrip(".")
        if text[m.start() - 1] == "." and last in _ABBREV:
            continue
        out.append(text[start : m.end(1)].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return [s for s in out if s]


def _split_long(sentence: str, max_words: int) -> list[str]:
    ws = words(sentence)
    if len(ws) <= max_words:
        return [sentence]
    # cut at the clause boundary closest to the middle, with at least MIN_WORDS on each side
    cuts, pos = [], 0
    for part in _CLAUSE.split(sentence)[:-1]:
        pos += len(words(part))
        if MIN_WORDS <= pos <= len(ws) - MIN_WORDS:
            cuts.append(pos)
    cut = min(cuts, key=lambda c: abs(c - len(ws) / 2)) if cuts else len(ws) // 2
    left, right = " ".join(ws[:cut]), " ".join(ws[cut:])
    return _split_long(left, max_words) + _split_long(right, max_words)


def segment_text(text: str, min_words: int = MIN_WORDS, max_words: int = MAX_WORDS) -> list[str]:
    """Sentence-like caption segments of ``min_words``..``max_words`` words.

    A fragment shorter than ``min_words`` joins the next sentence (or the last
    segment at the end of the text). A sentence over ``max_words`` splits at a clause mark.
    """
    pieces: list[str] = []
    buf = ""
    for sent in split_sentences(text):
        buf = f"{buf} {sent}".strip() if buf else sent
        if len(words(buf)) >= min_words:
            pieces.append(buf)
            buf = ""
    if buf:
        if pieces and len(words(pieces[-1])) + len(words(buf)) <= max_words:
            pieces[-1] = f"{pieces[-1]} {buf}"
        elif len(words(buf)) >= min_words:
            pieces.append(buf)
    out: list[str] = []
    for p in pieces:
        out.extend(_split_long(p, max_words))
    return [s for s in out if min_words <= len(words(s)) <= max_words]


# ---------------------------------------------------------------------------
# Stratum tags
# ---------------------------------------------------------------------------

EXTRA_NAMES = [
    "Andrew",
    "Philip",
    "Thomas",
    "Bartholomew",
    "Thaddaeus",
    "Simon",
    "Zacchaeus",
    "Cornelius",
    "Silas",
    "Apollos",
    "Priscilla",
    "Aquila",
    "Lydia",
    "Jezebel",
    "Ahab",
    "Hezekiah",
    "Josiah",
    "Caleb",
    "Rahab",
    "Boaz",
    "Naomi",
    "Hannah",
    "Eli",
    "Absalom",
    "Goliath",
    "Jonathan",
    "Nebuchadnezzar",
    "Shadrach",
    "Meshach",
    "Abednego",
    "Jerusalem",
    "Bethlehem",
    "Nazareth",
    "Galilee",
    "Jordan",
    "Egypt",
    "Babylon",
    "Sinai",
    "Zion",
    "Calvary",
    "Gethsemane",
    "Capernaum",
    "Damascus",
    "Antioch",
    "Corinth",
    "Ephesus",
    "Philippi",
    "Galatia",
    "Samaria",
    "Canaan",
    "Jericho",
    "Sodom",
    "Gomorrah",
    "Cain",
    "Abel",
    "Seth",
    "Enoch",
    "Methuselah",
    "Lot",
    "Sarah",
    "Hagar",
    "Ishmael",
    "Rebekah",
    "Rachel",
    "Leah",
    "Esau",
    "Reuben",
    "Judah",
    "Benjamin",
    "Levi",
    "Delilah",
    "Jehoshaphat",
    "Uzziah",
    "Melchizedek",
    "Mephibosheth",
    "Bathsheba",
    "Uriah",
    "Nathan",
    "Zerubbabel",
    "Gabriel",
    "Michael",
    "Lucifer",
    "Beelzebub",
    "Barabbas",
    "Caiaphas",
    "Annas",
    "Gamaliel",
    "Ananias",
    "Sapphira",
    "Epaphroditus",
    "Onesimus",
    "Demas",
    "Luke",
    "Tychicus",
    "Jacobo",
    "Santiago",
]
# Common words in the glossary that would tag nearly every segment as a term.
COMMON_TERMS = {"sin", "faith", "grace", "glory", "prayer", "praise", "worship", "mercy", "amen", "judgment", "elder"}
SKIP_NAMES = {"Acts", "Numbers", "Judges", "Job", "Mark", "Jude"}  # also ordinary words; only count in lists


def _gram_hashes(text: str, n: int = 5) -> list[int]:
    ws = dc.normalize(text).split()
    return [hash(" ".join(ws[i : i + n])) for i in range(max(0, len(ws) - n + 1))]


class Tagger:
    """Assign stratum tags and the glossary entries of one segment."""

    def __init__(self, glossary: dict[str, str], verse_texts: Iterable[str] = (), extra_names: Sequence[str] = ()):
        self.glossary = glossary
        terms = sorted((k for k in glossary if not k[0].isupper()), key=len, reverse=True)
        self.term_map = {k.lower(): glossary[k] for k in terms}
        self.term_re = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")(?:s|es)?\b", re.I)
        name_keys = [k for k in glossary if k[0].isupper() and not k[0].isdigit() and "(" not in k]
        self.names = sorted({*name_keys, *extra_names} - SKIP_NAMES, key=len, reverse=True)
        self.name_re = re.compile(r"\b(" + "|".join(re.escape(n) for n in self.names) + r")(?:'s)?\b")
        self.grams: set[int] = set()
        for v in verse_texts:
            self.grams.update(_gram_hashes(v))

    def scripture_coverage(self, text: str) -> float:
        g = _gram_hashes(text)
        return sum(1 for h in g if h in self.grams) / len(g) if g else 0.0

    def term_hits(self, text: str) -> list[str]:
        return [m.group(1).lower() for m in self.term_re.finditer(text)]

    def name_hits(self, text: str) -> list[str]:
        return [m.group(1) for m in self.name_re.finditer(text)]

    def tags(self, text: str) -> list[str]:
        out = []
        n = len(words(text))
        if n >= 8 and self.grams and self.scripture_coverage(text) >= 0.35:
            out.append("scripture_quote")
        if self.name_hits(text):
            out.append("name")
        th = self.term_hits(text)
        if any(t not in COMMON_TERMS for t in th) or len(th) >= 2:
            out.append("term")
        if n > LONG_WORDS:
            out.append("long")
        return out or ["plain"]

    def glossary_for(self, text: str) -> dict[str, str]:
        """Glossary entries that apply to ``text`` (English key to Spanish)."""
        out: dict[str, str] = {}
        for t in dict.fromkeys(self.term_hits(text)):
            out[t] = self.term_map[t]
        for nm in dict.fromkeys(self.name_hits(text)):
            if nm == "James":
                out["James (the apostle)"] = "Jacobo"
                out["James (the epistle and its author)"] = "Santiago"
            elif nm in self.glossary:
                out[nm] = self.glossary[nm]
        return dict(list(out.items())[:10])


# ---------------------------------------------------------------------------
# Clean-sermon pool and the MT split
# ---------------------------------------------------------------------------


def transcript_dirs() -> list[Path]:
    cands = (
        sp.fresh_eval_transcripts_dir(),
        sp.resolve_data("stt-data/deepgram_transcripts"),
        sp.resolve_data("stark_data/deepgram_transcripts"),
        sp.resolve_data("/mnt/d/Data/stt-data/deepgram_transcripts"),
    )
    out: list[Path] = []
    for d in cands:
        if d and d.is_dir() and d not in out:
            out.append(d)
    return out


def transcript_paths() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for d in transcript_dirs():
        for p in sorted(d.glob("*.deepgram.json")):
            vid = sp.video_id_from_name(p.name)
            if vid and vid not in found:
                found[vid] = p
    return found


def transcript_text(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    segs = [s["text"] for s in data.get("segments", []) if isinstance(s, dict) and s.get("text")]
    return " ".join(segs) if segs else str(data.get("text", ""))


MT_KINDS = ("mt_sermon", "mt", "pref")


def clean_sermon_check(
    transcripts: dict[str, str],
    corpora: Iterable[tuple[str, str, Iterable[dict]]],
    *,
    text_hit_exclude: int = TEXT_HIT_EXCLUDE,
) -> tuple[set[str], dict[str, dict]]:
    """Return (clean sermon ids, ``{id: {"id_rows", "text_hits", "corpora"}}`` for the others).

    ``corpora`` yields ``(name, kind, rows)``. A sermon is not clean when an MT, MT-sermon or
    preference row names it, or when at least ``text_hit_exclude`` rows of those corpora
    share an 8-gram near duplicate with its text. Whisper corpora are ignored on purpose:
    STT training on the audio does not matter for MT. Verse corpora hold no sermon text.
    """
    segs = [dc.EvalSegment(t, "cand", vid) for vid, text in transcripts.items() for t in segment_text(text, 8, 60)]
    index = dc.EvalIndex(segs, min_words=dc.BLOCKING_MIN_WORDS)
    bad: dict[str, dict] = {}

    def note(vid: str, key: str, corpus: str) -> None:
        rec = bad.setdefault(vid, {"id_rows": 0, "text_hits": 0, "corpora": []})
        rec[key] += 1
        if corpus not in rec["corpora"]:
            rec["corpora"].append(corpus)

    for name, kind, rows in corpora:
        if kind not in MT_KINDS:
            continue
        for row in rows:
            vid = sp.row_sermon_id(row)
            if vid in transcripts:
                note(vid, "id_rows", name)
                continue
            text = sp.row_text(row)
            hit = index.match(text) if text else None
            if hit and hit[1].sermon_id:
                note(hit[1].sermon_id, "text_hits", name)
    excluded = {v: r for v, r in bad.items() if r["id_rows"] or r["text_hits"] >= text_hit_exclude}
    return set(transcripts) - set(excluded), excluded


def select_sermons(pool: list[dict], must: Sequence[str], n: int, seed: int = sp.SEED) -> list[dict]:
    """Pick ``n`` sermons: the ``must`` ids first, then round-robin over (type, year) cells.

    Inside a cell, a sermon with a new known speaker goes first.
    """
    by_id = {s["id"]: s for s in pool}
    chosen = [by_id[i] for i in must if i in by_id]
    taken = {s["id"] for s in chosen}
    cells: dict[tuple, list[dict]] = collections.defaultdict(list)
    for s in sorted(pool, key=lambda s: sp._rank(s["id"], seed)):
        if s["id"] not in taken:
            cells[(s["type"], (s.get("date") or "undated")[:4])].append(s)
    used_speakers = collections.Counter(sp_ for s in chosen for sp_ in sp.split_speakers(s.get("speakers")))
    counts = collections.Counter((s["type"]) for s in chosen)
    order = sorted(cells)
    while len(chosen) < n and any(cells.values()):
        # the type with the fewest picks goes first, so every type is represented
        for cell in sorted((c for c in order if cells[c]), key=lambda c: (counts[c[0]], c)):
            if len(chosen) >= n:
                break
            cand = cells[cell]
            fresh = [s for s in cand if not set(sp.split_speakers(s.get("speakers"))) & set(used_speakers)]
            pick = (fresh or cand)[0]
            cand.remove(pick)
            chosen.append(pick)
            counts[pick["type"]] += 1
            used_speakers.update(sp.split_speakers(pick.get("speakers")))
    return chosen


def build_mt_registry(
    registry: sp.SermonRegistry,
    transcripts: dict[str, str],
    clean: set[str],
    excluded: dict[str, dict],
    *,
    test_target: int = TEST_TARGET,
    dev_target: int = DEV_TARGET,
) -> dict:
    def meta(vid: str) -> dict:
        r = registry.by_id.get(vid, {"id": vid})
        return {
            "id": vid,
            "title": r.get("title", ""),
            "type": r.get("type", "unknown"),
            "date": r.get("date"),
            "speakers": r.get("speakers"),
            "base_split": r.get("split", "train"),
            "words": len(transcripts[vid].split()),
        }

    ok = [meta(v) for v in sorted(clean) if len(transcripts[v].split()) >= MIN_SERMON_WORDS]
    dev_ids = [s["id"] for s in ok if s["base_split"] == "dev"]
    fresh = [s["id"] for s in ok if s["base_split"] == "test"]
    dev = [s for s in ok if s["id"] in dev_ids]
    rest = [s for s in ok if s["id"] not in dev_ids]
    test = select_sermons(rest, fresh, test_target)
    test_ids = {s["id"] for s in test}
    if len(dev) < dev_target:  # E1 dev sermons that are not clean: top up from the remaining pool
        extra = select_sermons(
            [s for s in rest if s["id"] not in test_ids], [], dev_target - len(dev), seed=sp.SEED + 1
        )
        dev += extra
    dev_set = {s["id"] for s in dev}
    return {
        "schema": 1,
        "generated": GENERATED,
        "rules": [
            "mt_test and mt_dev are disjoint and clean: no MT, MT-sermon or preference row names them,"
            f" and fewer than {TEXT_HIT_EXCLUDE} such rows share an 8-gram near duplicate with their text.",
            "STT training on the audio does not matter here. Whisper corpora are not checked.",
            "MT training builders call evals.decontam.assert_no_eval_leak with splits that include mt_test and mt_dev.",
        ],
        "counts": {"candidates": len(transcripts), "clean": len(clean), "excluded": len(excluded)},
        "counts_by_type": {
            "mt_test": dict(collections.Counter(s["type"] for s in test)),
            "mt_dev": dict(collections.Counter(s["type"] for s in dev)),
        },
        "excluded_by_corpus": dict(collections.Counter(c for r in excluded.values() for c in r["corpora"])),
        "mt_test": sorted(test, key=lambda s: s["id"]),
        "mt_dev": sorted(dev, key=lambda s: s["id"]),
        "disjoint": not (test_ids & dev_set),
    }


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def candidate_segments(vid: str, text: str, tagger: Tagger) -> list[dict]:
    segs = segment_text(text)
    out = []
    for i, s in enumerate(segs):
        out.append(
            {
                "id": f"{vid}-{i:04d}",
                "sermon": vid,
                "src": s,
                "prev": segs[i - 1] if i else "",
                "tags": tagger.tags(s),
                "n_names": len(tagger.name_hits(s)),
                "n_terms": len(tagger.term_hits(s)),
            }
        )
    return out


def quotas(n: int) -> dict[str, int]:
    q = {k: round(n * v) for k, v in QUOTA.items()}
    q["plain"] = n - sum(q.values())
    return q


def sample_strata(
    cands: list[dict],
    n: int,
    cap: int,
    seed: int,
    exclude: set[str] = frozenset(),  # type: ignore[assignment]
) -> tuple[list[dict], dict]:
    """Sample ``n`` segments to the stratum quotas, at most ``cap`` per sermon.

    Scarce strata are filled first. A short stratum is topped up from plain segments, and the
    shortfall is returned. The ``stratum`` of a picked segment is the quota it filled.
    """
    rng = random.Random(seed)
    pool = [c for c in cands if c["id"] not in exclude]
    rng.shuffle(pool)
    per = collections.Counter()
    picked: list[dict] = []
    taken: set[str] = set()
    report: dict = {"target": quotas(n), "got": {}, "shortfall": {}}

    def fill(stratum: str, want: int, ok: Callable[[dict], bool], rank: Callable[[dict], float]) -> int:
        got = 0
        for c in sorted(pool, key=rank):
            if got >= want:
                break
            if c["id"] in taken or per[c["sermon"]] >= cap or not ok(c):
                continue
            taken.add(c["id"])
            per[c["sermon"]] += 1
            picked.append({**c, "stratum": stratum})
            got += 1
        return got

    for st in STRATA_ORDER[:-1]:
        # prefer segments dense in names/terms; the shuffle keeps ties random
        rank = lambda c, st=st: -(c["n_names"] if st == "name" else c["n_terms"] if st == "term" else 0)
        got = fill(st, report["target"][st], lambda c, st=st: st in c["tags"], rank)
        report["got"][st] = got
        report["shortfall"][st] = report["target"][st] - got
    want_plain = n - len(picked)
    got = fill("plain", want_plain, lambda c: c["tags"] == ["plain"], lambda c: 0)
    if got < want_plain:  # top up with any unused segment
        got += fill("plain", want_plain - got, lambda c: True, lambda c: 0)
    report["got"]["plain"] = got
    report["shortfall"]["plain"] = want_plain - got
    picked.sort(key=lambda c: c["id"])
    return picked, report


# ---------------------------------------------------------------------------
# LLM references
# ---------------------------------------------------------------------------

TRANSLATE_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "es": {"type": "string"}},
                "required": ["id", "es"],
            },
        }
    },
    "required": ["results"],
}
EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "es": {"type": "string"}, "changed": {"type": "boolean"}},
                "required": ["id", "es", "changed"],
            },
        }
    },
    "required": ["results"],
}
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "same": {"type": "boolean"}, "reason": {"type": "string"}},
                "required": ["id", "same", "reason"],
            },
        }
    },
    "required": ["results"],
}

STYLE = (
    "Domain: live captions of a church sermon (Stark Road Gospel Hall). Target: neutral Latin-American "
    "Spanish, natural spoken register, suitable for on-screen captions. Use 'ustedes', not 'vosotros'. "
    "Bible names and terms follow Reina-Valera. Jacobo is the apostle James. Santiago is the epistle of "
    "James and its author. Use the glossary entries given for each item. "
    "The field 'prev' is the previous caption. Use it for context only; do not translate it. "
    "The English comes from speech recognition, so it can hold repeated words. Translate the meaning the "
    "speaker meant. Keep every idea; add nothing."
)


def _lines(items: Sequence[dict], keys: Sequence[str]) -> str:
    return "\n".join(json.dumps({k: it[k] for k in keys}, ensure_ascii=False) for it in items)


def translate_prompt(items: Sequence[dict]) -> str:
    return (
        f"{STYLE}\nTranslate each item from English to Spanish. Return JSON "
        '{"results":[{"id","es"}]}, one result per id, in the same order.\n'
        + _lines(items, ("id", "prev", "en", "glossary"))
    )


def edit_prompt(items: Sequence[dict]) -> str:
    return (
        f"{STYLE}\nEach item has an English caption and a Spanish draft. Fix errors only: meaning, "
        "omissions, additions, names, terms, numbers, negation, grammar. If the draft is correct, "
        "return it unchanged with changed=false. Do not restyle. Return JSON "
        '{"results":[{"id","es","changed"}]}, one result per id, in the same order.\n'
        + _lines(items, ("id", "prev", "en", "glossary", "draft"))
    )


def judge_prompt(items: Sequence[dict]) -> str:
    return (
        "You compare two Spanish translations (a, b) of one English sermon caption. "
        "same=true when a and b carry the same meaning: wording and style may differ, but names, "
        "numbers, negation, and every idea must match. same=false when one adds, drops or changes a "
        "meaning. Give a short reason. Return JSON "
        '{"results":[{"id","same","reason"}]}, one result per id, in the same order.\n'
        + _lines(items, ("id", "en", "a", "b"))
    )


@dataclass
class RefStats:
    n_in: int = 0
    missing: list[dict] = field(default_factory=list)
    length_drops: list[dict] = field(default_factory=list)
    judge1_same: int = 0
    judge1_diff: int = 0
    judge2_same: int = 0
    judge2_diff: int = 0
    dropped: list[dict] = field(default_factory=list)
    a_changed: int = 0

    def as_dict(self) -> dict:
        n_adj = self.judge1_same + self.judge1_diff
        return {
            "in": self.n_in,
            "missing": len(self.missing),
            "length_drops": len(self.length_drops),
            "judge1_same": self.judge1_same,
            "judge1_diff": self.judge1_diff,
            "judge1_agree_rate": self.judge1_same / n_adj if n_adj else None,
            "judge2_same": self.judge2_same,
            "judge2_diff": self.judge2_diff,
            "dropped_by_both_judges": len(self.dropped),
            "a_changed_by_editor": self.a_changed,
        }


def _by_id(items: Sequence[dict], results: Sequence[dict]) -> dict[str, dict]:
    """Pair results to items by id. A result with the wrong id is ignored."""
    out = {}
    for it, r in zip(items, results, strict=False):
        if isinstance(r, dict) and r.get("id") == it["id"]:
            out[it["id"]] = r
    return out


def _length_ok(en: str, es: str) -> bool:
    ne, ns = len(words(en)), len(words(es))
    return bool(es.strip()) and 0.5 <= ns / max(ne, 1) <= 2.5


def reference_a(
    segs: Sequence[dict], tagger: Tagger, *, draft: str = "hydrogen", edit: str = "neon"
) -> dict[str, dict]:
    """Ref A: draft by ``draft``, post-edit by ``edit``. Returns ``{id: {"es", "changed"}}``."""
    items = [
        {"id": s["id"], "prev": s["prev"], "en": s["src"], "glossary": tagger.glossary_for(s["src"])} for s in segs
    ]
    drafts = _by_id(items, llm.batch_json(draft, items, translate_prompt, TRANSLATE_SCHEMA, batch_size=30))
    with_draft = [{**it, "draft": drafts[it["id"]]["es"]} for it in items if it["id"] in drafts]
    edits = _by_id(with_draft, llm.batch_json(edit, with_draft, edit_prompt, EDIT_SCHEMA, batch_size=30))
    out = {}
    for it in with_draft:
        e = edits.get(it["id"])
        out[it["id"]] = {"es": (e["es"] if e and e["es"].strip() else it["draft"]), "changed": bool(e and e["changed"])}
    return out


def reference_b(segs: Sequence[dict], tagger: Tagger, *, model: str = "codex") -> dict[str, str]:
    items = [
        {"id": s["id"], "prev": s["prev"], "en": s["src"], "glossary": tagger.glossary_for(s["src"])} for s in segs
    ]
    got = _by_id(items, llm.batch_json(model, items, translate_prompt, TRANSLATE_SCHEMA, batch_size=25, max_workers=3))
    return {i: r["es"] for i, r in got.items()}


def build_en_es(
    segs: Sequence[dict],
    tagger: Tagger,
    *,
    draft: str = "hydrogen",
    edit: str = "neon",
    alt: str = "codex",
    judge1: str = "hydrogen",
    judge2: str = "neon",
) -> tuple[list[dict], RefStats]:
    """Run the k = 2 reference pipeline. Returns the kept segments (with ``refs``) and stats."""
    st = RefStats(n_in=len(segs))
    a = reference_a(segs, tagger, draft=draft, edit=edit)
    b = reference_b(segs, tagger, model=alt)
    both: list[dict] = []
    for s in segs:
        ra, rb = a.get(s["id"]), b.get(s["id"])
        if ra is None or rb is None:
            st.missing.append({"id": s["id"], "a": ra is not None, "b": rb is not None})
        elif not (_length_ok(s["src"], ra["es"]) and _length_ok(s["src"], rb)):
            st.length_drops.append({"id": s["id"], "a": ra["es"], "b": rb})
        else:
            both.append({"id": s["id"], "en": s["src"], "a": ra["es"], "b": rb, "seg": s, "a_changed": ra["changed"]})
    st.a_changed = sum(1 for x in both if x["a_changed"])
    v1 = _by_id(both, llm.batch_json(judge1, both, judge_prompt, JUDGE_SCHEMA, batch_size=30))
    disputed = [x for x in both if x["id"] in v1 and not v1[x["id"]]["same"]]
    v2 = (
        _by_id(disputed, llm.batch_json(judge2, disputed, judge_prompt, JUDGE_SCHEMA, batch_size=30))
        if disputed
        else {}
    )
    kept = []
    for x in both:
        j1 = v1.get(x["id"])
        if j1 is None:
            st.missing.append({"id": x["id"], "judge": 1})
            continue
        status = "agree"
        if j1["same"]:
            st.judge1_same += 1
        else:
            st.judge1_diff += 1
            j2 = v2.get(x["id"])
            if j2 and j2["same"]:
                st.judge2_same += 1
                status = "split_kept"
            else:
                if j2:
                    st.judge2_diff += 1
                st.dropped.append({"id": x["id"], "en": x["en"], "a": x["a"], "b": x["b"], "reason1": j1["reason"],
                                   "reason2": j2["reason"] if j2 else "no second verdict"})  # fmt: skip
                continue
        kept.append({**x["seg"], "refs": [x["a"], x["b"]], "adjudication": status, "a_changed": x["a_changed"]})
    return kept, st


def build_es_en(segs: Sequence[dict], tagger: Tagger, **kw) -> list[dict]:
    """Spanish source = Ref A of an English segment; the reference is the original English."""
    a = reference_a(segs, tagger, **kw)
    out = []
    for s in segs:
        r = a.get(s["id"])
        if r and _length_ok(s["src"], r["es"]):
            out.append({**s, "src": r["es"], "prev": "", "refs": [s["src"]], "translationese": True,
                        "a_changed": r["changed"]})  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# Scripture set
# ---------------------------------------------------------------------------


def _verse_table(rel: str) -> dict[int, str]:
    p = sp.resolve_data(rel)
    if p is None:
        raise FileNotFoundError(rel)
    return {int(r["verse_id"]): r["text"] for r in sp.iter_jsonl(p) if r.get("text")}


_SPA_STOP = set(
    [
        "de",
        "la",
        "el",
        "y",
        "que",
        "en",
        "a",
        "los",
        "se",
        "las",
        "del",
        "por",
        "con",
        "un",
        "una",
        "su",
        "al",
        "lo",
        "para",
        "es",
        "como",
        "no",
        "más",
        "pero",
        "sus",
        "le",
        "ha",
        "me",
        "si",
        "sin",
        "sobre",
        "este",
        "ya",
        "entre",
        "cuando",
        "todo",
        "esta",
        "ser",
        "son",
        "dos",
        "también",
        "fue",
        "era",
        "muy",
        "hasta",
        "desde",
        "mi",
        "porque",
    ]
)


def spanish_overlap(a: str, b: str) -> float:
    """Jaccard overlap of content words. Two aligned Spanish Bibles share many words; a shifted verse shares few."""

    def toks(t: str) -> set[str]:
        return {w for w in re.findall(r"\w+", t.lower()) if w not in _SPA_STOP and len(w) > 2}

    ta, tb = toks(a), toks(b)
    return len(ta & tb) / max(1, len(ta | tb))


def build_scripture(n_test: int = 500, n_dev: int = 200, seed: int = sp.SEED) -> dict[str, list[dict]]:
    """EN source: KJV verse. Refs: RVR1909 and the realigned Platense. Held-out chapters only.

    ``bible_data/es/platense.jsonl`` is shifted against the KJV ids, so the realigned file is used.
    A verse whose two Spanish texts share too few words is skipped as a misalignment guard.
    """
    vs = sp.load_verse_split()
    kjv = _verse_table("bible_data/en/kjv.jsonl")
    rv = _verse_table("bible_data/es/rvr1909.jsonl")
    pl = _verse_table("bible_data/es/platense_realigned.jsonl")
    out: dict[str, list[dict]] = {}
    for split, n in (("test", n_test), ("dev", n_dev)):
        ids = sorted(
            v
            for lo, hi in vs.data[f"{split}_ranges"]
            for v in range(lo, hi + 1)
            if v in kjv
            and v in rv
            and v in pl
            and 5 <= len(words(kjv[v])) <= 70
            and spanish_overlap(rv[v], pl[v]) >= 0.12
        )
        by_genre: dict[str, list[int]] = collections.defaultdict(list)
        for v in ids:
            by_genre[sp._bucket(v)].append(v)
        rng = random.Random(f"{seed}-{split}")
        total = sum(len(x) for x in by_genre.values())
        picks: list[int] = []
        for g in sorted(by_genre):
            share = max(1, round(n * len(by_genre[g]) / total))
            picks.extend(rng.sample(by_genre[g], min(share, len(by_genre[g]))))
        rng.shuffle(picks)
        picks = sorted(picks[:n])
        rows = []
        for v in picks:
            book, ch = vs.chapter_of(v) or ("?", 0)
            rows.append(
                {
                    "id": f"scr-{v:05d}",
                    "stratum": sp._bucket(v),
                    "src": kjv[v],
                    "prev": kjv.get(v - 1, ""),
                    "refs": [rv[v], pl[v]],
                    "lang_pair": "en-es",
                    "src_asr": None,
                    "group": f"{book} {ch}",
                }
            )
        out[split] = rows
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


FLEURS_MANIFEST = "docs/evaluation/mac_followup_20260910/public_data/manifest.json"


def fleurs_es_en(split: str) -> list[dict]:
    """Real Spanish read speech text (FLEURS es_419) with its English reference. Not translationese."""
    p = sp.resolve_data(FLEURS_MANIFEST)
    if p is None:
        return []
    part = {"dev": "development", "test": "confirmation"}[split]
    out = []
    for r in json.loads(p.read_text(encoding="utf-8"))["records"]:
        if r["source_lang"] == "es" and r["partition"] == part and r.get("translation_reference"):
            out.append(
                {"id": r["id"], "sermon": "fleurs", "stratum": "real_es_read", "src": r["reference"], "prev": "",
                 "refs": [r["translation_reference"]], "translationese": False, "tags": []}
            )  # fmt: skip
    return out


def to_row(seg: dict, lang_pair: str) -> dict:
    row = {
        "id": seg["id"],
        "stratum": seg["stratum"],
        "src": seg["src"],
        "refs": seg["refs"],
        "lang_pair": lang_pair,
        "src_asr": None,
        "group": seg.get("sermon"),
        "prev": seg.get("prev", ""),
        "tags": seg.get("tags", []),
    }
    for k in ("translationese", "adjudication", "a_changed"):
        if k in seg:
            row[k] = seg[k]
    return row


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register_sets(entries: dict[str, Path], path: Path = SETS_REGISTRY) -> dict:
    """Add ``{"<set>": {"<split>": {path, sha256, n}}}`` entries; other sets in the file stay."""
    reg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for key, p in entries.items():
        name, split = key.split("/")
        reg.setdefault(name, {})[split] = {
            "path": str(p),
            "sha256": sha256_of(p),
            "n": sum(1 for _ in p.open(encoding="utf-8")),
            "built": GENERATED,
        }
    path.write_text(
        json.dumps(dict(sorted(reg.items())), indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return reg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _corpora() -> Iterable[tuple[str, str, Iterable[dict]]]:
    for name, kind, rel in sp.TRAINING_CORPORA:
        p = sp.resolve_data(rel)
        if p is not None and kind in MT_KINDS:
            yield name, kind, sp.iter_jsonl(p)


def _glossary() -> dict[str, str]:
    p = sp.resolve_data(GLOSSARY_REL)
    return json.loads(p.read_text(encoding="utf-8")) if p else {}


def _tagger() -> Tagger:
    verses: list[str] = []
    for v in ("kjv", "asv", "web", "ylt", "bbe"):
        p = sp.resolve_data(f"bible_data/en/{v}.jsonl")
        if p:
            verses.extend(r["text"] for r in sp.iter_jsonl(p) if r.get("text"))
    return Tagger(_glossary(), verses, EXTRA_NAMES)


def stage_registry() -> None:
    paths = transcript_paths()
    transcripts = {v: transcript_text(p) for v, p in paths.items()}
    clean, excluded = clean_sermon_check(transcripts, _corpora())
    reg = build_mt_registry(sp.load_sermon_registry(), transcripts, clean, excluded)
    MT_REGISTRY.write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: reg[k] for k in ("counts", "counts_by_type", "excluded_by_corpus", "disjoint")}, indent=1))


def stage_sample() -> None:
    reg = json.loads(MT_REGISTRY.read_text(encoding="utf-8"))
    paths = transcript_paths()
    tagger = _tagger()
    report: dict = {}
    for split, n_en_es, n_es_en in (("test", 700, 400), ("dev", 300, 150)):
        cands: list[dict] = []
        for s in reg[f"mt_{split}"]:
            cands += candidate_segments(s["id"], transcript_text(paths[s["id"]]), tagger)
        cap = max(30, round(1.6 * (n_en_es + n_es_en) / len(reg[f"mt_{split}"])))
        first, rep1 = sample_strata(cands, n_en_es, cap // 2 + 10, sp.SEED)
        second, rep2 = sample_strata(cands, n_es_en, cap // 2 + 10, sp.SEED + 7, exclude={c["id"] for c in first})
        write_jsonl(work_dir() / f"sample_en_es_{split}.jsonl", first)
        write_jsonl(work_dir() / f"sample_es_en_{split}.jsonl", second)
        report[split] = {"candidates": len(cands), "en_es": rep1, "es_en": rep2}
    (work_dir() / "sample_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def stage_refs() -> None:
    tagger = _tagger()
    stats: dict = {}
    for split in ("test", "dev"):
        segs = read_jsonl(work_dir() / f"sample_en_es_{split}.jsonl")
        kept, st = build_en_es(segs, tagger)
        write_jsonl(work_dir() / f"refs_en_es_{split}.jsonl", kept)
        write_jsonl(work_dir() / f"drops_en_es_{split}.jsonl", st.dropped + st.missing + st.length_drops)
        stats[f"en_es_{split}"] = st.as_dict()
        segs2 = read_jsonl(work_dir() / f"sample_es_en_{split}.jsonl")
        write_jsonl(work_dir() / f"refs_es_en_{split}.jsonl", build_es_en(segs2, tagger))
        print(split, json.dumps(stats[f"en_es_{split}"]), flush=True)
    stats["llm"] = llm.summarize_log()
    (work_dir() / "refs_report.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")


def stage_scripture() -> None:
    for split, rows in build_scripture().items():
        write_jsonl(work_dir() / f"scripture_{split}.jsonl", rows)
        print("scripture", split, len(rows))


def stage_finalize() -> None:
    entries: dict[str, Path] = {}
    for split in ("test", "dev"):
        for name, pair in (("mt_sermon_en_es", "en-es"), ("mt_sermon_es_en", "es-en")):
            src = work_dir() / f"refs_{name[len('mt_sermon_') :]}_{split}.jsonl"
            dst = set_dir(name) / f"{split}.jsonl"
            rows = read_jsonl(src) + (fleurs_es_en(split) if name == "mt_sermon_es_en" else [])
            write_jsonl(dst, (to_row(r, pair) for r in rows))
            entries[f"{name}/{split}"] = dst
        dst = set_dir("mt_scripture") / f"{split}.jsonl"
        write_jsonl(dst, read_jsonl(work_dir() / f"scripture_{split}.jsonl"))
        entries[f"mt_scripture/{split}"] = dst
    reg = register_sets(entries)
    print(json.dumps({k: {s: e["n"] for s, e in v.items()} for k, v in reg.items() if k.startswith("mt_")}, indent=1))


def render_report(sets: dict[str, list[dict]], refs_report: dict, sample_report: dict, mt_reg: dict) -> str:
    """Markdown report: counts per stratum, drops, judge agreement, tokens, examples."""
    L = [
        "# MT sets report (2026-12-16)",
        "",
        "Built by `python -m evals.build_mt_sets`. The Notes section was added by hand. Do not edit this file after merge.",
        "",
    ]
    L += ["## Split", "", f"- Candidates with a Deepgram transcript: {mt_reg['counts']['candidates']}.",
          f"- Clean (in no MT, MT-sermon or preference corpus): {mt_reg['counts']['clean']}.",
          f"- mt_test: {len(mt_reg['mt_test'])} sermons. mt_dev: {len(mt_reg['mt_dev'])} sermons.",
          f"- Types in mt_test: {mt_reg['counts_by_type']['mt_test']}.", ""]  # fmt: skip
    L += ["## Rows per stratum", "", "| Set | Split | Rows | Strata |", "|---|---|---:|---|"]
    for key, rows in sets.items():
        name, split = key.split("/")
        c = collections.Counter(r["stratum"] for r in rows)
        L.append(f"| {name} | {split} | {len(rows)} | {', '.join(f'{k} {v}' for k, v in sorted(c.items()))} |")
    L += ["", "## Reference pipeline (mt_sermon_en_es)", ""]
    for split in ("test", "dev"):
        r = refs_report.get(f"en_es_{split}")
        if not r:
            continue
        n = r["in"]
        dropped = n - len(sets[f"mt_sermon_en_es/{split}"])
        L += [f"### {split}", "",
              f"- Segments in: {n}. Kept: {n - dropped}. Dropped: {dropped} ({dropped / n:.1%}).",
              f"- Missing reference or bad length: {r['missing']} + {r['length_drops']}.",
              f"- Judge 1 (hydrogen) said same meaning: {r['judge1_same']} of {r['judge1_same'] + r['judge1_diff']}"
              f" ({r['judge1_agree_rate']:.1%}).",
              f"- Judge 2 (neon) on the {r['judge1_diff']} disputed: same {r['judge2_same']}, different {r['judge2_diff']}.",
              f"- Dropped because both judges said different: {r['dropped_by_both_judges']}.",
              f"- Ref A changed by the neon post-edit: {r['a_changed_by_editor']}.", ""]  # fmt: skip
    llm_stats = refs_report.get("llm", {})
    L += ["## LLM use", "", "| Model | Calls | Cache hits | Errors | Tokens |", "|---|---:|---:|---:|---:|"]
    for m, v in llm_stats.items():
        L.append(f"| {m} | {v['calls']} | {v['hits']} | {v['errors']} | {v['tokens']} |")
    L += ["", "Codex does not report tokens, so its count is 0.", "", "## Examples (3 per stratum, test)", ""]
    for key in ("mt_sermon_en_es/test", "mt_sermon_es_en/test"):
        L += [f"### {key}", ""]
        by: dict[str, list[dict]] = collections.defaultdict(list)
        for r in sets[key]:
            by[r["stratum"]].append(r)
        for st, rows in sorted(by.items()):
            L.append(f"**{st}**")
            L.append("")
            for r in rows[:3]:
                L.append(f"- src: {r['src']}")
                for i, ref in enumerate(r["refs"]):
                    L.append(f"  - ref {'AB'[i] if len(r['refs']) > 1 else '1'}: {ref}")
            L.append("")
    return "\n".join(L) + "\n"


def stage_report() -> None:
    sets = {}
    for name in ("mt_sermon_en_es", "mt_sermon_es_en", "mt_scripture"):
        for split in ("test", "dev"):
            sets[f"{name}/{split}"] = read_jsonl(set_dir(name) / f"{split}.jsonl")
    refs = json.loads((work_dir() / "refs_report.json").read_text())
    samp = json.loads((work_dir() / "sample_report.json").read_text())
    reg = json.loads(MT_REGISTRY.read_text())
    out = sp.PROJECT_ROOT / "docs" / "evaluation" / "eval_v2" / "mt_sets_20261216.md"
    out.write_text(render_report(sets, refs, samp, reg), encoding="utf-8")
    print("wrote", out)


STAGES = {
    "registry": stage_registry,
    "sample": stage_sample,
    "refs": stage_refs,
    "scripture": stage_scripture,
    "finalize": stage_finalize,
    "report": stage_report,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=[*STAGES, "all"])
    args = ap.parse_args(argv)
    os.environ.setdefault("STARK_LLM_JUDGE_LOG", "/mnt/e/logs/llm_judge_mt_sets.jsonl")
    for name in STAGES if args.stage == "all" else [args.stage]:
        STAGES[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
