"""Build the terminology suite data (lane E3). Run with the eval venv (it has spaCy).

    python -m evals.build_terms table        # hydrogen drafts, neon reviews -> evals/registry/term_table.json
    python -m evals.build_terms sentences    # mine real sermon sentences, hydrogen sense check, ES source
    python -m evals.build_terms ambiguity    # hydrogen generates, neon labels, keep agreement
    python -m evals.build_terms assemble     # merge, smoke subset, write terms.jsonl, sha256 in sets.json

Large output goes to $STARK_EVAL_DATA/terms/. Only the term table is committed.
All LLM calls go through `evals.llm` (cached, logged).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from evals import splits, terms
from evals.llm import batch_json

DRAFT_MODEL = "hydrogen"
REVIEW_MODEL = "neon"
SEED = 20261216
MAX_PER_TERM = 3
MAX_PER_SERMON = 25
TARGET_SENTENCES = 400
SMOKE_SIZE = 150
SMOKE_AMBIG = 50
AMBIG_PER_SENSE = 14  # generated candidates per sense and direction, per call round

# Terms that the ambiguity set covers. Sentence mining skips them.
SKIP_MINING = {"James", "James (apostle)", "James (epistle)", "Jacob"}
CASE_SENSITIVE_CLASSES = {"book", "name"}

CONVENTIONS = (
    "Conventions: Reina-Valera 1960 for biblical names and books; Brethren assembly usage "
    "(for example 'partimiento del pan', 'Cena del Señor', 'asamblea'). "
    "James the apostle is Jacobo. The epistle of James and its author is Santiago."
)


def _out(name: str) -> Path:
    d = terms.data_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def _jdump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Term table
# ---------------------------------------------------------------------------

_VARIANTS = {
    "es_accepted": {"type": "array", "items": {"type": "string"}},
    "es_forbidden": {"type": "array", "items": {"type": "string"}},
    "en_accepted": {"type": "array", "items": {"type": "string"}},
    "en_forbidden": {"type": "array", "items": {"type": "string"}},
}
_ENTRY_PROPS = {"term": {"type": "string"}, "cls": {"type": "string", "enum": list(terms.CLASSES)}, **_VARIANTS}
DRAFT_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {"type": "object", "properties": _ENTRY_PROPS,
                                                           "required": ["term", "cls", "es_accepted", "es_forbidden",
                                                                        "en_accepted", "en_forbidden"]}}},
    "required": ["results"],
}  # fmt: skip
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {
        "term": {"type": "string"}, "agree": {"type": "boolean"}, "comment": {"type": "string"},
        "cls": {"type": "string", "enum": list(terms.CLASSES)}, **_VARIANTS},
        "required": ["term", "agree", "comment", "cls", "es_accepted", "es_forbidden", "en_accepted",
                     "en_forbidden"]}}},
    "required": ["results"],
}  # fmt: skip

_RULES = (
    "For each EN glossary term and its default ES rendering, list:\n"
    "- es_accepted: Spanish variants that are valid renderings of the term in a sermon (lemma forms, the default included, "
    "valid synonyms and register variants; no inflected duplicates).\n"
    "- es_forbidden: Spanish forms that would be an error: a wrong sense or a wrong name (for example Jacobo for the epistle of James).\n"
    "- en_accepted: when the Spanish default is the source, the English renderings that are valid (lemma forms).\n"
    "- en_forbidden: English forms that would be an error for that Spanish source.\n"
    "- cls: one of name, sacrament, doctrine, book, office, place, other. "
    "(name = person or divine name; sacrament = ordinance such as baptism, breaking of bread; doctrine = theological concept; "
    "book = Bible book; office = church role; place; other = liturgy, phrase or other.)\n"
    "Keep forbidden lists short and certain. An empty forbidden list is fine. " + CONVENTIONS
)


def _draft_prompt(chunk):
    lines = [f"- {t}  ->  {d}" for t, d in chunk]
    return (
        _RULES
        + '\nReply as JSON {"results":[...]}, one entry per term, same order, field "term" = the EN term.\n'
        + "\n".join(lines)
    )


def _review_prompt(chunk):
    lines = [json.dumps(c, ensure_ascii=False) for c in chunk]
    return (
        "You review draft entries for a theological term table (EN<->ES sermon translation).\n"
        + _RULES
        + "\nFor each draft entry, set agree=true if you accept it unchanged. "
        "Otherwise set agree=false, put your corrected lists in the other fields, and explain in 'comment'. "
        "When you agree, repeat the draft lists in the fields.\n"
        'Reply as JSON {"results":[...]}, one entry per draft, same order.\n' + "\n".join(lines)
    )


def _lower_unique(xs):
    seen, out = set(), []
    for x in xs:
        k = terms.fold(x.strip())
        if x.strip() and k not in seen:
            seen.add(k)
            out.append(x.strip())
    return out


# Hand fixes after the merge: the two models both let ordinance terms cross-accept each other.
# The ordinance terms must stay distinct, so these lists are set by hand.
OVERRIDES: dict[str, dict] = {
    "breaking of bread": {
        "es_accepted": ["partimiento del pan", "fracción del pan", "partir el pan"],
        "es_forbidden": ["eucaristía", "misa", "romper el pan"],
        "en_accepted": ["breaking of bread", "break bread"],
    },
    "Psalms": {"es_accepted": ["Salmos", "Salmo"], "en_accepted": ["Psalms", "Psalm"]},
    "Lord's Supper": {
        "es_accepted": ["Cena del Señor", "mesa del Señor", "Santa Cena"],
        "es_forbidden": ["eucaristía", "misa", "comida del Señor"],
        "en_accepted": ["Lord's Supper", "Lord's table"],
    },
}


def build_table() -> dict:
    master = json.loads(Path("bible_data/glossary/tier2_master.json").read_text(encoding="utf-8"))
    entries = list(master.items())
    draft = batch_json(DRAFT_MODEL, entries, _draft_prompt, DRAFT_SCHEMA, batch_size=12)
    for (t, _), d in zip(entries, draft, strict=True):
        d["term"] = t
    _jdump(_out("table_draft.json"), draft)
    packed = [
        {"term": d["term"], "default_es": master[d["term"]], **{k: d[k] for k in ("cls", *_VARIANTS)}} for d in draft
    ]
    review = batch_json(REVIEW_MODEL, packed, _review_prompt, REVIEW_SCHEMA, batch_size=12)
    _jdump(_out("table_review.json"), review)
    table: dict = {}
    conflicts = []
    n_agree = 0
    for d, r in zip(draft, review, strict=True):
        t = d["term"]
        default = master[t]
        keep = {}
        for k in _VARIANTS:
            a, b = {terms.fold(x) for x in d[k]}, {terms.fold(x) for x in r[k]}
            inter = [x for x in _lower_unique(d[k]) if terms.fold(x) in b]
            keep[k] = _lower_unique(d[k]) if a == b else inter
        # The glossary default is always accepted; never forbidden.
        if not any(terms.fold(default) == terms.fold(x) for x in keep["es_accepted"]):
            keep["es_accepted"].insert(0, default)
        keep["es_forbidden"] = [
            x for x in keep["es_forbidden"] if terms.fold(x) not in {terms.fold(y) for y in keep["es_accepted"]}
        ]
        keep["en_accepted"] = _lower_unique([t, *keep["en_accepted"]])
        keep["en_forbidden"] = [
            x for x in keep["en_forbidden"] if terms.fold(x) not in {terms.fold(y) for y in keep["en_accepted"]}
        ]
        agree = bool(r["agree"]) and all(
            {terms.fold(x) for x in d[k]} == {terms.fold(x) for x in r[k]} for k in _VARIANTS
        )
        n_agree += agree
        cls = d["cls"]
        if not agree:
            conflicts.append({"term": t, "comment": r.get("comment", ""), "cls_draft": d["cls"], "cls_review": r["cls"],
                              "draft": {k: d[k] for k in _VARIANTS}, "review": {k: r[k] for k in _VARIANTS}})  # fmt: skip
        keep.update(OVERRIDES.get(t, {}))
        table[t] = {"cls": cls, "default_es": default, **keep, "agreed": agree}
    out = {
        "schema": 1,
        "generated": "2026-12-16",
        "source": "bible_data/glossary/tier2_master.json",
        "models": {"draft": DRAFT_MODEL, "review": REVIEW_MODEL},
        "merge_rule": "accepted and forbidden lists = intersection of draft and review when they differ; glossary default always accepted; class from draft",
        "agree_rate": n_agree / len(draft),
        "n_terms": len(table),
        "conflicts": conflicts,
        "terms": table,
    }
    terms.TABLE_PATH.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"table: {len(table)} terms, agree {n_agree}/{len(draft)}, conflicts {len(conflicts)}")
    return out


# ---------------------------------------------------------------------------
# 2. Term sentences from held-out sermons
# ---------------------------------------------------------------------------


def _sermon_text(vid: str) -> tuple[str, str] | None:
    """Return (path, text) of the Deepgram transcript for a sermon id."""
    roots = [Path("/mnt/d/Data/stt-data/deepgram_transcripts"), Path("stark_data/deepgram_transcripts")]
    fresh = splits.fresh_eval_transcripts_dir()
    if fresh:
        roots.insert(0, fresh)
    for r in roots:
        if not r.exists():
            continue
        for p in sorted(r.glob(f"*{vid}.deepgram.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            text = d.get("text") or ""
            if text:
                return str(p), text
    for p in sorted(Path("stark_data/eval_fresh_transcripts").glob(f"*{vid}.deepgram.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        return str(p), d.get("text", "")
    return None


_SENT_RE = re.compile(r"(?<=[.?!])\s+")


def sermon_sentences(text: str) -> list[str]:
    out = []
    for s in _SENT_RE.split(text):
        s = s.strip()
        n = len(s.split())
        if 8 <= n <= 45:
            out.append(s)
    return out


def _term_forms(term: str):
    return terms.lemma_forms(term, "en")


def mine_candidates(table: dict, sources: dict[str, str]) -> dict[str, list[dict]]:
    """Return {term: [{sermon, sentence}]} where the sentence holds the term (EN lemma match)."""
    cand: dict[str, list[dict]] = defaultdict(list)
    sent_forms = {}
    for vid, text in sources.items():
        for s in sermon_sentences(text):
            sent_forms[(vid, s)] = (terms.lemma_forms(s, "en"), terms.tokenize(s))
    for t, e in table["terms"].items():
        if t in SKIP_MINING or "(" in t:
            continue
        tf = _term_forms(t)
        n = len(tf)
        for (vid, s), (forms, toks) in sent_forms.items():
            for i in range(len(forms) - n + 1):
                if all(forms[i + j] & tf[j] for j in range(n)):
                    if e["cls"] in CASE_SENSITIVE_CLASSES and not (toks[i][:1].isupper() and i > 0):
                        continue
                    cand[t].append({"sermon": vid, "sentence": s})
                    break
    return cand


SENSE_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {
        "ok": {"type": "boolean"}, "note": {"type": "string"}}, "required": ["ok", "note"]}}},
    "required": ["results"],
}  # fmt: skip


def _sense_prompt(chunk):
    parts = [
        "A sermon sentence is a candidate for a translation test of one theological term.",
        "For each item answer ok=true only if (1) the term, as it appears, is used in its theological/biblical sense "
        "as described by the glossary rendering, (2) the sentence is a complete, understandable thought, and "
        "(3) it is not a Bible-book reference that is only a citation number list. Otherwise ok=false.",
        'Reply as JSON {"results":[{"ok":bool,"note":"short"}]}, one per item in order.',
        "",
    ]
    for i, c in enumerate(chunk, 1):
        parts.append(f"[{i}] term: {c['term']} (ES default: {c['default_es']})\n    sentence: {c['sentence']}")
    return "\n".join(parts)


def _select(cands: dict[str, list[dict]], rng: random.Random, target: int) -> list[tuple[str, dict]]:
    """Cap 3 per term and 25 per sermon. Spread over terms first. Prefer clustering in one sermon for consistency."""
    picked: dict[str, list[dict]] = {}
    for t, lst in cands.items():
        by_s = defaultdict(list)
        for c in lst:
            by_s[c["sermon"]].append(c)
        order = sorted(by_s, key=lambda s: (-len(by_s[s]), s))
        seq = []
        for s in order:
            rng.shuffle(by_s[s])
            seq.extend(by_s[s])
        picked[t] = seq
    per_sermon: Counter = Counter()
    chosen: dict[str, list[dict]] = defaultdict(list)
    terms_order = sorted(picked, key=lambda t: (len(picked[t]), t))
    for rnd in range(MAX_PER_TERM):
        for t in terms_order:
            if sum(len(v) for v in chosen.values()) >= target:
                break
            for c in picked[t]:
                if c in chosen[t] or per_sermon[c["sermon"]] >= MAX_PER_SERMON:
                    continue
                chosen[t].append(c)
                per_sermon[c["sermon"]] += 1
                break
    return [(t, c) for t, v in sorted(chosen.items()) for c in v]


TRANS_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {"es": {"type": "string"}},
                                                           "required": ["es"]}}},
    "required": ["results"],
}  # fmt: skip


def _trans_prompt(chunk):
    parts = [
        "Translate each English sermon sentence into natural Spanish for a church sermon. " + CONVENTIONS,
        'Reply as JSON {"results":[{"es":"..."}]}, one per item in order. Output only the translation.',
        "",
    ]
    for i, c in enumerate(chunk, 1):
        parts.append(f"[{i}] {c['sentence']}")
    return "\n".join(parts)


def build_sentences() -> list[dict]:
    table = terms.load_table()
    reg = splits.load_sermon_registry()
    mt_split = Path("evals/registry/mt_splits.json")
    if mt_split.exists():
        raise SystemExit("mt_splits.json exists: extend build_terms to read it")
    ids = sorted(reg.ids("test", "dev"))
    source_note = "4 fresh-eval test sermons + 14 E1 dev sermons (mt_splits.json absent on main)"
    sources = {}
    for vid in ids:
        r = _sermon_text(vid)
        if r:
            sources[vid] = r[1]
    print(f"sermons with text: {len(sources)}/{len(ids)}")
    cands = mine_candidates(table, sources)
    print(f"terms with candidates: {len(cands)}; total candidates {sum(len(v) for v in cands.values())}")
    rng = random.Random(SEED)
    # Pre-trim to 10 per term (sermon-clustered), then sense check, then select.
    pre = {}
    for t, lst in cands.items():
        by_s = defaultdict(list)
        for c in lst:
            by_s[c["sermon"]].append(c)
        seq = []
        for s in sorted(by_s, key=lambda s: (-len(by_s[s]), s)):
            rng.shuffle(by_s[s])
            seq.extend(by_s[s])
        pre[t] = seq[:10]
    flat = [{"term": t, "default_es": table["terms"][t]["default_es"], **c} for t, v in pre.items() for c in v]
    verdicts = batch_json(DRAFT_MODEL, flat, _sense_prompt, SENSE_SCHEMA, batch_size=25)
    ok = defaultdict(list)
    for f, v in zip(flat, verdicts, strict=True):
        if v["ok"]:
            ok[f["term"]].append({"sermon": f["sermon"], "sentence": f["sentence"]})
    print(f"sense check kept {sum(len(v) for v in ok.values())}/{len(flat)}; terms {len(ok)}")
    chosen = _select(ok, rng, TARGET_SENTENCES)
    # Spanish sources for the es-en direction: hydrogen translation (synthetic).
    es = batch_json(DRAFT_MODEL, [c for _, c in chosen], _trans_prompt, TRANS_SCHEMA, batch_size=20)
    rows = []
    for (t, c), tr in zip(chosen, es, strict=True):
        rows.append(
            {"term": t, "sermon": c["sermon"], "split": reg.split_of(c["sermon"]), "en": c["sentence"], "es": tr["es"]}
        )
    _jdump(_out("sentences.json"), {"source": source_note, "rows": rows})
    print(
        f"sentences: {len(rows)} over {len({r['term'] for r in rows})} terms, {len({r['sermon'] for r in rows})} sermons"
    )
    return rows


# ---------------------------------------------------------------------------
# 3. Ambiguity set
# ---------------------------------------------------------------------------
# Each sense lists the target sets per direction. "en" and "es" are source cues for the generator.
# e2s: EN source -> ES target. s2e: ES source -> EN target.
SENSES: dict[str, dict] = {
    "james_apostle": {
        "cls": "name",
        "term": "James",
        "en": "James the apostle (brother of John, son of Zebedee, or James the Lord's brother as a person)",
        "es": "Jacobo el apóstol",
        "e2s": (["Jacobo"], ["Santiago"]),
        "s2e": (["James"], ["Jacob"]),
        "term_es": "Jacobo",
    },
    "james_epistle": {
        "cls": "book",
        "term": "James",
        "en": "the epistle (book) of James, or James as its author when discussing the letter",
        "es": "la epístola de Santiago o su autor",
        "e2s": (["Santiago"], ["Jacobo"]),
        "s2e": (["James"], ["Jacob"]),
        "term_es": "Santiago",
    },
    "jacob_patriarch": {
        "cls": "name",
        "term": "Jacob",
        "en": "Jacob the patriarch (son of Isaac)",
        "es": "Jacob el patriarca",
        "e2s": (["Jacob"], ["Jacobo", "Santiago"]),
        "s2e": (["Jacob"], ["James"]),
        "term_es": "Jacob",
    },
    "covenant_theological": {
        "cls": "doctrine",
        "term": "covenant",
        "en": "a covenant between God and people (Abrahamic, new covenant)",
        "es": "el pacto o la alianza de Dios con su pueblo",
        "e2s": (["pacto", "alianza"], ["contrato", "testamento"]),
        "s2e": (["covenant"], ["contract", "testament"]),
        "term_es": "pacto",
    },
    "covenant_secular": {
        "cls": "other",
        "term": "covenant",
        "en": "a secular covenant: a loan covenant with a bank, a housing covenant, a legal agreement",
        "es": "un acuerdo legal o convenio con un banco o una comunidad (no teológico)",
        "e2s": (["pacto", "acuerdo", "convenio", "contrato", "compromiso", "cláusula", "trato"], []),
        "s2e": (["covenant", "agreement", "pact", "contract", "deal", "commitment", "arrangement", "clause"], []),
        "term_es": "convenio",
    },
    "breaking_bread": {
        "cls": "sacrament",
        "term": "breaking of bread",
        "en": "the breaking of bread: the Lord's Supper meeting of the assembly",
        "es": "el partimiento del pan: la reunión de la Cena del Señor",
        "e2s": (
            ["partimiento del pan", "fracción del pan", "partir el pan"],
            ["romper el pan", "quebrantamiento del pan"],
        ),
        "s2e": (["breaking of bread", "break bread"], ["tearing of bread"]),
        "term_es": "partimiento del pan",
    },
    "lords_supper": {
        "cls": "sacrament",
        "term": "Lord's Supper",
        "en": "the Lord's Supper (the ordinance, or the Lord's table)",
        "es": "la Cena del Señor (la ordenanza)",
        "e2s": (["Cena del Señor", "mesa del Señor"], ["comida del Señor"]),
        "s2e": (["Lord's Supper", "Lord's table"], ["supper of the lord's"]),
        "term_es": "Cena del Señor",
    },
    "last_supper": {
        "cls": "sacrament",
        "term": "Last Supper",
        "en": "the Last Supper: Jesus' final meal with the disciples before the cross",
        "es": "la última cena de Jesús con sus discípulos",
        "e2s": (["última cena"], []),
        "s2e": (["last supper"], []),
        "term_es": "última cena",
    },
    "assembly_local": {
        "cls": "other",
        "term": "assembly",
        "en": "the assembly: the local gathering of believers (a Brethren assembly)",
        "es": "la asamblea: la congregación local de creyentes",
        "e2s": (["asamblea", "congregación"], ["montaje", "ensamblaje", "ensamble"]),
        "s2e": (["assembly", "congregation", "church"], ["gathering of parts"]),
        "term_es": "asamblea",
    },
    "assembly_manufacturing": {
        "cls": "other",
        "term": "assembly",
        "en": "assembly in a factory or of a machine (secular)",
        "es": "el montaje o ensamblaje de una máquina (secular)",
        "e2s": (["montaje", "ensamblaje", "ensamble", "armado"], ["asamblea"]),
        "s2e": (["assembly", "assembling", "assemble"], ["congregation"]),
        "term_es": "montaje",
    },
    "church_body": {
        "cls": "doctrine",
        "term": "church",
        "en": "the church as the body of Christ, all believers",
        "es": "la iglesia como cuerpo de Cristo",
        "e2s": (["iglesia"], ["templo", "edificio"]),
        "s2e": (["church"], ["temple", "building"]),
        "term_es": "iglesia",
    },
    "church_building": {
        "cls": "place",
        "term": "church",
        "en": "a church building (a place you walk to or paint)",
        "es": "el edificio de una iglesia o templo",
        "e2s": (["iglesia", "templo", "capilla", "edificio"], ["asamblea", "congregación"]),
        "s2e": (["church", "chapel", "temple", "building"], ["assembly"]),
        "term_es": "templo",
    },
    "gospel_message": {
        "cls": "doctrine",
        "term": "gospel",
        "en": "the gospel: the good news message of salvation",
        "es": "el evangelio: las buenas nuevas de salvación",
        "e2s": (["evangelio", "buenas nuevas"], ["gospel"]),
        "s2e": (["gospel", "good news"], []),
        "term_es": "evangelio",
    },
    "gospel_book": {
        "cls": "book",
        "term": "gospel",
        "en": "one of the four Gospels as a book (the Gospel of Luke)",
        "es": "uno de los cuatro evangelios como libro (el Evangelio según Lucas)",
        "e2s": (["evangelio"], []),
        "s2e": (["gospel"], []),
        "term_es": "evangelio",
    },
    "gospel_music": {
        "cls": "other",
        "term": "gospel",
        "en": "gospel music, a gospel choir (the music genre)",
        "es": "la música gospel, un coro de gospel (el género musical)",
        "e2s": (["gospel"], ["evangelio"]),
        "s2e": (["gospel"], ["good news"]),
        "term_es": "gospel",
    },
    "grace_doctrine": {
        "cls": "doctrine",
        "term": "grace",
        "en": "grace as God's unmerited favour (doctrine)",
        "es": "la gracia de Dios, favor inmerecido",
        "e2s": (["gracia"], []),
        "s2e": (["grace"], []),
        "term_es": "gracia",
    },
    "grace_name": {
        "cls": "name",
        "term": "Grace",
        "en": "Grace as a modern woman's given name (Grace Smith)",
        "es": "Grace como nombre propio moderno (Grace Smith)",
        "e2s": (["Grace"], ["Gracia"]),
        "s2e": (["Grace"], ["Gracia"]),
        "term_es": "Grace",
    },
    "faith_name": {
        "cls": "name",
        "term": "Faith",
        "en": "Faith as a modern given name (Faith Hill)",
        "es": "Faith como nombre propio moderno (Faith Hill)",
        "e2s": (["Faith"], ["Fe"]),
        "s2e": (["Faith"], ["Fe"]),
        "term_es": "Faith",
    },
    "job_employment": {
        "cls": "other",
        "term": "job",
        "en": "a job: employment, a task (not the book of Job)",
        "es": "un trabajo o empleo (no el libro de Job)",
        "e2s": (["trabajo", "empleo", "puesto", "tarea"], ["Job"]),
        "s2e": (["job", "work", "position", "employment", "task"], ["Job"]),
        "term_es": "trabajo",
    },
    "acts_deeds": {
        "cls": "other",
        "term": "acts",
        "en": "acts of kindness, acts of a play: deeds (not the book of Acts)",
        "es": "actos o acciones (no el libro de Hechos)",
        "e2s": (["actos", "acciones", "gestos", "obras", "actuaciones"], ["Hechos"]),
        "s2e": (["acts", "deeds", "actions", "gestures"], ["Acts"]),
        "term_es": "actos",
    },
    "elder_church": {
        "cls": "office",
        "term": "elder",
        "en": "an elder: an overseer in the local assembly",
        "es": "un anciano: un supervisor de la asamblea",
        "e2s": (["anciano", "presbítero"], []),
        "s2e": (["elder", "presbyter"], []),
        "term_es": "anciano",
    },
    "elder_age": {
        "cls": "other",
        "term": "elder",
        "en": "elder as older in age (my elder brother, respect your elders)",
        "es": "hermano mayor, mayores en edad",
        "e2s": (["mayor", "mayores", "anciano", "ancianos"], []),
        "s2e": (["elder", "older", "senior", "elders"], []),
        "term_es": "mayor",
    },
    "fellowship_church": {
        "cls": "doctrine",
        "term": "fellowship",
        "en": "Christian fellowship: communion among believers",
        "es": "la comunión entre creyentes",
        "e2s": (["comunión", "compañerismo", "confraternidad"], ["beca"]),
        "s2e": (["fellowship", "communion"], ["scholarship"]),
        "term_es": "comunión",
    },
    "fellowship_academic": {
        "cls": "other",
        "term": "fellowship",
        "en": "a research fellowship at a university (secular)",
        "es": "una beca de investigación en una universidad",
        "e2s": (["beca", "becas"], ["comunión", "compañerismo"]),
        "s2e": (["fellowship", "scholarship", "grant"], ["communion"]),
        "term_es": "beca",
    },
    "minister_government": {
        "cls": "other",
        "term": "minister",
        "en": "a government minister (Minister of Finance)",
        "es": "un ministro del gobierno",
        "e2s": (["ministro", "ministra"], ["pastor", "predicador"]),
        "s2e": (["minister", "secretary"], ["pastor", "preacher"]),
        "term_es": "ministro",
    },
    "lord_title": {
        "cls": "other",
        "term": "Lord",
        "en": "Lord as an aristocratic title (Lord Byron, the House of Lords)",
        "es": "Lord como título nobiliario (Lord Byron, la Cámara de los Lores)",
        "e2s": (["Lord", "lores", "lord"], ["Señor"]),
        "s2e": (["Lord", "lords"], ["Master"]),
        "term_es": "Lord",
    },
    "modern_name": {
        "cls": "name",
        "term": "(modern name)",
        "en": "a modern person with a common biblical first name (John Smith, Mark Taylor, Peter Jones); the name stays unchanged",
        "es": "una persona moderna con un nombre bíblico común (John Smith, Mark Taylor); el nombre no cambia",
        "e2s": None,
        "s2e": None,
        "term_es": "",
    },
}

GEN_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {
        "text": {"type": "string"}, "name": {"type": "string"}, "biblical_form": {"type": "string"}},
        "required": ["text", "name", "biblical_form"]}}},
    "required": ["results"],
}  # fmt: skip
LABEL_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {
        "sense": {"type": "string"}, "name_kept": {"type": "string"}}, "required": ["sense", "name_kept"]}}},
    "required": ["results"],
}  # fmt: skip


def _gen_prompt(spec):
    lang, sid, n, seed_note = spec["lang"], spec["sense"], spec["n"], spec["note"]
    s = SENSES[sid]
    cue = s["en"] if lang == "en" else s["es"]
    language = "English" if lang == "en" else "Spanish"
    extra = (
        "Each sentence has a different modern full name made of a common biblical first name and a surname. "
        "Fill 'name' with the first name as written in the text, and 'biblical_form' with its Reina-Valera 1960 Spanish "
        "(or, for Spanish text, English) form. "
        if sid == "modern_name"
        else "Leave 'name' and 'biblical_form' as empty strings. "
    )
    return (
        f"Write {n} varied {language} sentences, 10 to 35 words, in the voice of a sermon or church talk or everyday speech, "
        f"where the key word is used in exactly this sense: {cue}. Vary topic and structure. Do not explain. {extra}"
        f"Variation seed: {seed_note}.\n"
        'Reply as JSON {"results":[{"text":"...","name":"","biblical_form":""}]}.'
    )


def _label_prompt(chunk):
    parts = ["Each item is a sentence with one ambiguous key word. Choose the sense that fits it best from this list:"]
    for sid, s in SENSES.items():
        parts.append(f"- {sid}: {s['en']}")
    parts += [
        "Reply with the sense id for each sentence. For sense 'modern_name' also give in 'name_kept' the first name as written; otherwise ''.",
        'Reply as JSON {"results":[{"sense":"id","name_kept":""}]}, one per sentence in order.',
        "",
    ]
    for i, c in enumerate(chunk, 1):
        parts.append(f"[{i}] ({c['lang']}) {c['text']}")
    return "\n".join(parts)


def build_ambiguity(per_sense_target: int = 16) -> list[dict]:
    """Generate with hydrogen, label independently with neon, keep agreement."""
    specs = []
    for sid in SENSES:
        for lang in ("en", "es"):
            for r in range(2):
                specs.append({"sense": sid, "lang": lang, "n": per_sense_target, "note": f"round {r + 1}"})
    gen = batch_json(DRAFT_MODEL, specs, _gen_prompt_batch, GEN_SCHEMA_BATCH, batch_size=1)
    cands = []
    for spec, g in zip(specs, gen, strict=True):
        for row in g["items"]:
            cands.append(
                {
                    **spec,
                    "text": row["text"].strip(),
                    "name": row["name"].strip(),
                    "biblical_form": row["biblical_form"].strip(),
                }
            )
    seen = set()
    uniq = []
    for c in cands:
        k = (c["lang"], terms.fold(c["text"]))
        if k not in seen and c["text"]:
            seen.add(k)
            uniq.append(c)
    print(f"ambiguity candidates: {len(uniq)}")
    labels = batch_json(REVIEW_MODEL, uniq, _label_prompt, LABEL_SCHEMA, batch_size=25)
    kept, dropped = [], Counter()
    for c, lab in zip(uniq, labels, strict=True):
        if lab["sense"] != c["sense"]:
            dropped[c["sense"]] += 1
            continue
        c["name_kept"] = lab["name_kept"]
        kept.append(c)
    _jdump(
        _out("ambiguity_raw.json"),
        {"candidates": len(uniq), "kept": len(kept), "dropped_by_sense": dropped, "rows": kept},
    )
    print(f"ambiguity kept {len(kept)}/{len(uniq)}")
    return kept


# The generator returns several sentences per call, so wrap the per-spec call in a batch of one.
GEN_SCHEMA_BATCH = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {
        "items": GEN_SCHEMA["properties"]["results"]}, "required": ["items"]}}},
    "required": ["results"],
}  # fmt: skip


def _gen_prompt_batch(chunk):
    spec = chunk[0]
    return _gen_prompt(spec).replace(
        'Reply as JSON {"results":[{"text":"...","name":"","biblical_form":""}]}.',
        'Reply as JSON {"results":[{"items":[{"text":"...","name":"","biblical_form":""}]}]} with exactly one result object.',
    )


# ---------------------------------------------------------------------------
# 4. Assemble
# ---------------------------------------------------------------------------


def _item_id(prefix: str, *parts: str) -> str:
    return prefix + "-" + hashlib.sha256("|".join(parts).encode()).hexdigest()[:10]


def assemble() -> list[dict]:
    table = terms.load_table()
    sent = json.loads(_out("sentences.json").read_text(encoding="utf-8"))
    items: list[dict] = []
    drop_es = 0
    for r in sent["rows"]:
        e = table["terms"][r["term"]]
        base = {
            "term": r["term"],
            "cls": e["cls"],
            "doc": r["sermon"],
            "split": r["split"],
            "ambiguity": False,
            "sense": None,
        }
        items.append({**base, "id": _item_id("t", "en-es", r["term"], r["en"]), "dir": "en-es", "src": r["en"],
                      "accepted": e["es_accepted"], "forbidden": e["es_forbidden"], "synthetic": False})  # fmt: skip
        # es-en: keep only when the Spanish translation holds an accepted Spanish variant.
        probe = {"dir": "en-es", "src": r["en"], "accepted": e["es_accepted"], "forbidden": e["es_forbidden"]}
        if terms.match_item(probe, r["es"])["status"] == "pass":
            items.append({**base, "id": _item_id("t", "es-en", r["term"], r["es"]), "dir": "es-en", "src": r["es"],
                          "accepted": e["en_accepted"], "forbidden": e["en_forbidden"], "synthetic": True})  # fmt: skip
        else:
            drop_es += 1
    # Ambiguity items.
    amb = json.loads(_out("ambiguity_raw.json").read_text(encoding="utf-8"))["rows"]
    n_amb = Counter()
    for c in amb:
        s = SENSES[c["sense"]]
        d = "en-es" if c["lang"] == "en" else "es-en"
        if c["sense"] == "modern_name":
            name, bib = c["name"], c["biblical_form"]
            if (
                not name
                or not bib
                or terms.fold(name) not in terms.fold(c["text"])
                or terms.fold(c["name_kept"]) != terms.fold(name)
            ):
                continue
            acc, forb, term = [name], [bib], f"(modern name) {name}"
            if terms.fold(name) == terms.fold(bib):
                continue
        else:
            tgt = s["e2s"] if d == "en-es" else s["s2e"]
            acc, forb = list(tgt[0]), list(tgt[1])
            term = s["term"] if d == "en-es" else s["term_es"]
        items.append({"id": _item_id("a", d, c["sense"], c["text"]), "dir": d, "src": c["text"], "term": term, "cls": s["cls"],
                      "accepted": acc, "forbidden": forb, "doc": None, "split": None, "ambiguity": True, "sense": c["sense"],
                      "synthetic": True})  # fmt: skip
        n_amb[d] += 1
    # Smoke subset: 150 items (100 real-term items, 50 ambiguity items), round robin over direction and class.
    rng = random.Random(SEED)
    for amb, quota in ((False, SMOKE_SIZE - SMOKE_AMBIG), (True, SMOKE_AMBIG)):
        pool = defaultdict(list)
        for it in items:
            if it["ambiguity"] == amb:
                pool[(it["dir"], it["cls"])].append(it)
        for v in pool.values():
            v.sort(key=lambda x: x["id"])
            rng.shuffle(v)
        chosen = 0
        keys = sorted(pool)
        while chosen < quota and any(pool.values()):
            for k in keys:
                if pool[k] and chosen < quota:
                    pool[k].pop()["smoke"] = True
                    chosen += 1
    items.sort(key=lambda x: (x["ambiguity"], x["dir"], x["id"]))
    path = _out("terms.jsonl")
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    info = terms.register_set(
        "terms",
        path,
        {
            "n": len(items),
            "n_smoke": sum(bool(i.get("smoke")) for i in items),
            "source": sent["source"],
            "term_table_sha256": terms.sha256_file(terms.TABLE_PATH),
        },
    )
    print(
        f"terms.jsonl: {len(items)} items; ambiguity {dict(n_amb)}; es-en dropped {drop_es}; sha {info['sha256'][:12]}"
    )
    return items


PILOT_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {"hyp": {"type": "string"}},
                                                           "required": ["hyp"]}}},
    "required": ["results"],
}  # fmt: skip


def _pilot_prompt(chunk):
    parts = ["Translate each sentence. The direction is given per item. Output only the translation. " + CONVENTIONS,
             'Reply as JSON {"results":[{"hyp":"..."}]}, one per item in order.', ""]  # fmt: skip
    for i, c in enumerate(chunk, 1):
        parts.append(f"[{i}] ({'English to Spanish' if c['dir'] == 'en-es' else 'Spanish to English'}) {c['src']}")
    return "\n".join(parts)


def pilot(system: str = "hydrogen-low") -> dict:
    """Pilot run: a cheap LLM translates the smoke subset. It checks the items, the matcher and the judge path."""
    items = terms.load_items(subset="smoke")
    hyp = batch_json(system, items, _pilot_prompt, PILOT_SCHEMA, batch_size=25)
    hyps = {it["id"]: h["hyp"] for it, h in zip(items, hyp, strict=True)}
    out = _out("pilot_hyps.jsonl")
    out.write_text(
        "".join(json.dumps({"id": k, "hyp": v}, ensure_ascii=False) + "\n" for k, v in hyps.items()), encoding="utf-8"
    )
    nj = terms.score_terms(items, hyps)
    wj = terms.score_terms(items, hyps, terms.hydrogen_judge())
    rep = {
        "system": system,
        "n": len(items),
        "no_judge": terms.accuracy_report(items, nj),
        "with_judge": terms.accuracy_report(items, wj),
        "consistency": terms.consistency(items, wj),
        "judge_flips": [
            {
                "id": it["id"],
                "dir": it["dir"],
                "src": it["src"],
                "hyp": hyps[it["id"]],
                "matcher": a["reason"],
                "judge": b["reason"],
                "pass": b["pass"],
            }
            for it, a, b in zip(items, nj, wj, strict=True)
            if b["decided_by"] == "judge"
        ],
        "forbidden_fails": [
            {"src": it["src"], "hyp": hyps[it["id"]], "reason": b["reason"]}
            for it, b in zip(items, wj, strict=True)
            if not b["pass"] and b["decided_by"] == "matcher"
        ][:8],
    }
    # Gold check on the real sentences: hydrogen's own ES translation, scored against the table.
    sent = json.loads(_out("sentences.json").read_text(encoding="utf-8"))["rows"]
    table = terms.load_table()["terms"]
    gold_items = [{"id": f"g{i}", "dir": "en-es", "src": r["en"], "term": r["term"], "cls": table[r["term"]]["cls"],
                   "accepted": table[r["term"]]["es_accepted"], "forbidden": table[r["term"]]["es_forbidden"]} for i, r in enumerate(sent)]  # fmt: skip
    gold_hyps = [r["es"] for r in sent]
    g = terms.score_terms(gold_items, gold_hyps)
    rep["gold_matcher_only"] = terms.accuracy_report(gold_items, g)["overall"]
    rep["gold_unsure"] = [
        {"term": it["term"], "es": h, "reason": r["reason"]}
        for it, h, r in zip(gold_items, gold_hyps, g, strict=True)
        if r["decided_by"] == "unsure_no_judge"
    ]
    _jdump(_out("pilot.json"), rep)
    print(json.dumps({k: rep[k] for k in ("system", "n", "gold_matcher_only")}, ensure_ascii=False))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["table", "sentences", "ambiguity", "assemble", "pilot"])
    a = ap.parse_args(argv)
    {
        "table": build_table,
        "sentences": build_sentences,
        "ambiguity": build_ambiguity,
        "assemble": assemble,
        "pilot": pilot,
    }[a.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
