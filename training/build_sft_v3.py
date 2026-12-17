"""Build the Gemma SFT v3 corpus: judge-approved sermon pairs, verse v3, glossary pairs, mix, CPO triples.

Stages (each resumes from the files in ``--out``; LLM calls are cached by ``evals.llm``)::

    python -m training.build_sft_v3 sample --n 8000
    python -m training.build_sft_v3 label --limit 500      # hydrogen translation
    python -m training.build_sft_v3 approve --limit 500    # hydrogen + neon-high MQM, one repair
    python -m training.build_sft_v3 verse | glossary | mix | cpo | decontam | report

No model is loaded. Large files go to ``--out`` (default ``/mnt/e/data/sft_v3``), not to git.
A label is approved when hydrogen and neon-high both find no major or critical error
(``training/label_approval.py`` is the strict check that the trainers use).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from evals import build_mt_sets as bm
from evals import decontam as dc
from evals import judge_calibration as jcal
from evals import judge_common as jc
from evals import judge_mqm as mqm
from evals import llm
from evals import splits as sp
from training import label_approval as la

OUT = Path("/mnt/e/data/sft_v3")
JUDGES = la.REQUIRED_JUDGES
REPAIR_MODEL = "hydrogen"
SEED = 20261216
GUARD_SPLITS = (*dc.MT_TRAIN_GUARD_SPLITS, "dev")
BATCH = 25
PROMPT = "Translate the following English text to Spanish. Output only the translation, nothing else.\n\n{text}"

REPAIR_SCHEMA = {
    "type": "object",
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "es"],
                "properties": {"id": {"type": "string"}, "es": {"type": "string"}},
            },
        }
    },
}


def repair_prompt(items: Sequence[dict]) -> str:
    head = (
        f"{bm.STYLE}\nEach item has an English caption, a Spanish draft and the errors that two judges found in "
        "it. Fix the listed errors with the smallest change. Keep everything that is correct. "
        'Return JSON {"results":[{"id","es"}]}, one result per id, in the same order.\n'
    )
    return head + bm._lines(items, ("id", "prev", "en", "glossary", "draft", "errors"))


def prompt_hash() -> str:
    """Hash of every prompt template used for labels, approval and repair."""
    blob = "\n#\n".join([bm.STYLE, bm.translate_prompt([]), mqm.build_prompt([]), repair_prompt([])])
    return hashlib.sha256(blob.encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return bm.read_jsonl(path) if path.exists() else []


def write_jsonl(path: Path, rows) -> int:
    return bm.write_jsonl(path, rows)


def append_jsonl(path: Path, rows) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Sample
# ---------------------------------------------------------------------------


def train_sermon_ids() -> list[str]:
    """Sermons whose split is train and that are in no eval split (test, dev, mt_test, mt_dev)."""
    registry = dc.with_mt_splits(sp.load_sermon_registry(), GUARD_SPLITS)
    paths = bm.transcript_paths()
    return sorted(v for v in paths if registry.split_of(v) == "train")


def sample(n: int, cap: int, out: Path) -> dict:
    tagger = bm._tagger()
    paths = bm.transcript_paths()
    ids = train_sermon_ids()
    registry, index, _ = dc._context(GUARD_SPLITS, True, False)
    cands: list[dict] = []
    text_drops = 0
    for vid in ids:
        for c in bm.candidate_segments(vid, bm.transcript_text(paths[vid]), tagger):
            if index is not None and index.match(c["src"]):
                text_drops += 1  # a stock phrase that an eval segment also holds
                continue
            cands.append(c)
    picked, rep = bm.sample_strata(cands, n, cap, SEED)
    random.Random(SEED).shuffle(picked)  # a prefix of the file is a fair pilot
    for c in picked:
        c["glossary"] = tagger.glossary_for(c["src"])
    write_jsonl(out / "sample.jsonl", picked)
    rep |= {
        "sermons_available": len(ids),
        "sermons_used": len({c["sermon"] for c in picked}),
        "candidates": len(cands),
        "text_overlap_drops": text_drops,
        "cap": cap,
    }
    (out / "sample_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Label
# ---------------------------------------------------------------------------


def label(segs: Sequence[dict], out: Path) -> dict:
    """Hydrogen translation with glossary and previous caption. Appends to labels.jsonl."""
    path = out / "labels.jsonl"
    have = {r["id"] for r in read_jsonl(path)}
    todo = [s for s in segs if s["id"] not in have]
    items = [{"id": s["id"], "prev": s["prev"], "en": s["src"], "glossary": s["glossary"]} for s in todo]
    got = bm._by_id(
        items, llm.batch_json("hydrogen", items, bm.translate_prompt, bm.TRANSLATE_SCHEMA, batch_size=BATCH)
    )
    rows = [
        {"id": i, "es": r["es"]}
        for i, r in got.items()
        if bm._length_ok(next(s["src"] for s in todo if s["id"] == i), r["es"])
    ]
    append_jsonl(path, rows)
    return {"requested": len(items), "labelled": len(rows)}


# ---------------------------------------------------------------------------
# Approve
# ---------------------------------------------------------------------------


def _judge(items: Sequence[dict], complete=None) -> dict[str, dict[str, mqm.MqmResult]]:
    """Both judges over ``items`` (id, en, prev, es). Returns {judge: {id: result}}."""
    mi = [mqm.MqmItem(i["id"], i["en"], i["es"], prev=i.get("prev", "")) for i in items]
    with ThreadPoolExecutor(max_workers=len(JUDGES)) as pool:  # the two judges run side by side
        runs = list(pool.map(lambda j: mqm.judge_items(j, mi, batch_size=BATCH, complete=complete), JUDGES))
    return {j: {r.id: r for r in run} for j, run in zip(JUDGES, runs, strict=True)}


def _verdicts(res: dict[str, dict[str, mqm.MqmResult]], rid: str) -> dict[str, dict]:
    return {
        j: {"model_id": llm.resolve_model(j)[1], "errors": res[j][rid].errors, "has_major": res[j][rid].has_major}
        for j in JUDGES
    }


def approve(items: Sequence[dict], *, repair: bool = True, complete=None) -> tuple[list[dict], list[dict]]:
    """Run the two-judge check. Return (records of approved items, dropped items).

    Each item has ``id``, ``en``, ``prev``, ``es`` (and ``glossary``). Items that fail get one
    hydrogen repair and a second two-judge check. A record holds the final text, both verdicts,
    the first-round verdicts of a repaired item, the model ids, the prompt hash and the date.
    """
    ph, date = prompt_hash(), datetime.now(UTC).date().isoformat()
    r1 = _judge(items, complete)
    ok = lambda res, i: not any(res[j][i["id"]].has_major for j in JUDGES)
    records, failed = [], []
    for it in items:
        if ok(r1, it):
            records.append({**it, "judges": _verdicts(r1, it["id"]), "repaired": False})
        else:
            failed.append(it)
    dropped: list[dict] = []
    if failed and repair:
        rep_in = [
            {**{k: f.get(k, "") for k in ("id", "prev", "en", "glossary")}, "draft": f["es"],
             "errors": [e for j in JUDGES for e in r1[j][f["id"]].errors if e["severity"] != "minor"]}
            for f in failed
        ]  # fmt: skip
        got = bm._by_id(rep_in, llm.batch_json(REPAIR_MODEL, rep_in, repair_prompt, REPAIR_SCHEMA, batch_size=BATCH))
        fixed = [{**f, "es": got[f["id"]]["es"]} for f in failed if f["id"] in got and got[f["id"]]["es"].strip()]
        unfixed = [f for f in failed if f["id"] not in {x["id"] for x in fixed}]
        r2 = _judge(fixed, complete) if fixed else {j: {} for j in JUDGES}
        for it in fixed:
            if ok(r2, it):
                records.append({**it, "judges": _verdicts(r2, it["id"]), "repaired": True, "first_round": _verdicts(r1, it["id"]),
                                "draft_es": next(f["es"] for f in failed if f["id"] == it["id"])})  # fmt: skip
            else:
                dropped.append({**it, "judges": _verdicts(r2, it["id"]), "first_round": _verdicts(r1, it["id"])})
        dropped += [{**f, "judges": _verdicts(r1, f["id"])} for f in unfixed]
    else:
        dropped = [{**f, "judges": _verdicts(r1, f["id"])} for f in failed]
    for r in records:
        r["text_sha256"] = la.text_sha256(r["es"])
        r["prompt_sha256"], r["date"] = ph, date
    return records, dropped


def approval_fields(rec: dict) -> dict:
    """Fields that a training row carries so that ``label_approval.validate_row`` accepts it."""
    judges = {j: {"model_id": v["model_id"], "errors": v["errors"]} for j, v in rec["judges"].items()}
    return {
        "label_source": la.LABEL_SOURCE,
        "approved_by": list(JUDGES),
        "approval": {
            "judges": judges,
            "prompt_sha256": rec["prompt_sha256"],
            "date": rec["date"],
            "text_sha256": rec["text_sha256"],
            "repaired": rec["repaired"],
        },
        "approval_record": rec["id"],
    }


def approve_stage(items: list[dict], out: Path, name: str, chunk: int = 500) -> dict:
    """Approve in chunks. Records go to ``<name>_records.jsonl`` and drops to ``<name>_drops.jsonl``."""
    rpath, dpath = out / f"{name}_records.jsonl", out / f"{name}_drops.jsonl"
    done = {r["id"] for r in read_jsonl(rpath)} | {r["id"] for r in read_jsonl(dpath)}
    todo = [i for i in items if i["id"] not in done]
    for k in range(0, len(todo), chunk):
        recs, drops = approve(todo[k : k + chunk])
        append_jsonl(rpath, recs)
        append_jsonl(dpath, drops)
        print(
            f"{name}: {k + len(todo[k : k + chunk])}/{len(todo)} approved so far {len(recs)} dropped {len(drops)}",
            flush=True,
        )
    return {"records": len(read_jsonl(rpath)), "drops": len(read_jsonl(dpath))}


def sermon_items(out: Path, limit: int | None) -> list[dict]:
    segs = read_jsonl(out / "sample.jsonl")[:limit]
    lab = {r["id"]: r["es"] for r in read_jsonl(out / "labels.jsonl")}
    return [
        {"id": s["id"], "en": s["src"], "prev": s["prev"], "es": lab[s["id"]], "glossary": s["glossary"]}
        for s in segs
        if s["id"] in lab
    ]


def merge_shards(out: Path) -> None:
    """Fold ``sermon_s<k>_{records,drops}.jsonl`` into ``sermon_{records,drops}.jsonl`` (no duplicate ids)."""
    for kind in ("records", "drops"):
        main = out / f"sermon_{kind}.jsonl"
        rows = {r["id"]: r for r in read_jsonl(main)}
        shards = sorted(out.glob(f"sermon_s*_{kind}.jsonl"))
        for sh in shards:
            rows.update({r["id"]: r for r in read_jsonl(sh)})
        write_jsonl(main, rows.values())
        for sh in shards:
            sh.rename(sh.with_suffix(".merged"))


def finalize_sermon(out: Path, limit: int | None = None) -> dict:
    merge_shards(out)
    meta = {s["id"]: s for s in read_jsonl(out / "sample.jsonl")}
    rows = []
    for rec in read_jsonl(out / "sermon_records.jsonl"):
        s = meta[rec["id"]]
        if limit is not None and rec["id"] not in {x["id"] for x in read_jsonl(out / "sample.jsonl")[:limit]}:
            continue
        rows.append({
            "en": rec["en"], "es": rec["es"], "direction": "en2es", "prev": rec["prev"],
            "chunk_source": f"sermon_{s['sermon']}", "segment_id": rec["id"], "stratum": s["stratum"],
            "tags": s["tags"], **approval_fields(rec),
        })  # fmt: skip
    rows.sort(key=lambda r: r["segment_id"])
    n = write_jsonl(out / "sermon_pairs_train_v3.jsonl", rows)
    la.validate_rows(rows, la.load_records(out / "sermon_records.jsonl"))  # the trainer guard, on the final file
    return {"rows": n}


# ---------------------------------------------------------------------------
# Verse v3, glossary, mix
# ---------------------------------------------------------------------------

VERSE_V2 = "bible_data/aligned/verse_pairs_train_v2.jsonl"
GLOSSARY_PAIRS = "bible_data/glossary/glossary_pairs.jsonl"
HYMN_PAIRS = "bible_data/hymns/hymn_pairs_pd.jsonl"


def verse_v3(out: Path) -> dict:
    src = sp.resolve_data(VERSE_V2)
    vs = sp.load_verse_split()
    kept, dropped = [], collections.Counter()
    n = 0
    for row in sp.iter_jsonl(src):
        n += 1
        label_ = vs.split_of(row.get("verse_id"))
        if label_:
            dropped[label_] += 1
        else:
            kept.append(row)
    write_jsonl(out / "verse_pairs_train_v3.jsonl", kept)
    return {"v2_rows": n, "dropped_test": dropped["test"], "dropped_dev": dropped["dev"], "v3_rows": len(kept),
            "v2_sha256": sp.sha256_file(src)}  # fmt: skip


def glossary_items() -> list[dict]:
    rows = list(sp.iter_jsonl(sp.resolve_data(GLOSSARY_PAIRS)))
    return [{"id": f"gloss-{i:04d}", "en": r["en"], "prev": "", "es": r["es"]} for i, r in enumerate(rows)]


def glossary_stage(out: Path) -> dict:
    stats = approve_stage(glossary_items(), out, "glossary")
    meta = {i["id"]: i for i in glossary_items()}
    rows = [
        {"en": r["en"], "es": r["es"], "direction": "en2es", "segment_id": r["id"], **approval_fields(r)}
        for r in read_jsonl(out / "glossary_records.jsonl")
    ]
    rows.sort(key=lambda r: r["segment_id"])
    write_jsonl(out / "glossary_pairs_v3.jsonl", rows)
    la.validate_rows(rows, la.load_records(out / "glossary_records.jsonl"))
    return stats | {"input": len(meta), "rows": len(rows)}


def sha(path: Path) -> str:
    return sp.sha256_file(path)


def write_mix(out: Path, dest: Path, hymns: bool = False) -> dict:
    n_serm = len(read_jsonl(out / "sermon_pairs_train_v3.jsonl"))
    n_gl = len(read_jsonl(out / "glossary_pairs_v3.jsonl"))
    verse_rows = n_serm  # verse rows match the sermon rows one to one (old mix: 60 percent verse, now about 50)
    files = {
        "sermon_pairs_train_v3": out / "sermon_pairs_train_v3.jsonl",
        "verse_pairs_train_v3": out / "verse_pairs_train_v3.jsonl",
        "glossary_pairs_v3": out / "glossary_pairs_v3.jsonl",
    }
    mix = {
        "schema": 1, "name": "sft_v3_mix", "generated": datetime.now(UTC).date().isoformat(), "seed": 42,
        "guard": {"splits": list(GUARD_SPLITS), "verses": True, "require_approved": ["sermon_pairs_train_v3", "glossary_pairs_v3"]},
        "components": [
            {"name": "sermon_pairs_train_v3", "path": str(files["sermon_pairs_train_v3"]), "rows": "all", "available": n_serm,
             "sha256": sha(files["sermon_pairs_train_v3"]), "label_source": la.LABEL_SOURCE,
             "records": str(out / "sermon_records.jsonl")},
            {"name": "verse_pairs_train_v3", "path": str(files["verse_pairs_train_v3"]), "rows": verse_rows, "sample_seed": 42,
             "sha256": sha(files["verse_pairs_train_v3"]), "label_source": "public_domain_bible",
             "note": "KJV to RVR1909, held-out test and dev chapters removed"},
            {"name": "glossary_pairs_v3", "path": str(files["glossary_pairs_v3"]), "rows": "all", "available": n_gl,
             "sha256": sha(files["glossary_pairs_v3"]), "label_source": la.LABEL_SOURCE,
             "records": str(out / "glossary_records.jsonl")},
        ],
        "excluded": [{"name": "hymn_pairs_pd", "reason": (
            "Not used. The Spanish side is the historic singing text, not a translation of the English stanza, "
            "and it has no judge approval. Train only on hymns that pass the two-judge check.")}],
    }  # fmt: skip
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(mix, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return mix


# ---------------------------------------------------------------------------
# CPO triples
# ---------------------------------------------------------------------------

CPO_KEYS = (
    "james",
    "covenant",
    "assembly",
    "church",
    "gospel",
    "peter",
    "john",
    "paul",
    "mary",
    "grace",
    "justif",
    "propitiat",
    "atone",
    "redemp",
)
TYPE_ORDER = ("term_swap", "wrong_name", "number_change", "omission")


def cpo_stage(out: Path, target: int = 300, complete=None) -> dict:
    sermon = read_jsonl(out / "sermon_pairs_train_v3.jsonl")
    recs = {r["id"]: r for r in read_jsonl(out / "sermon_records.jsonl")}
    pool = []
    for r in sermon:
        if r["stratum"] not in ("name", "term") and not any(k in r["en"].lower() for k in CPO_KEYS):
            continue
        pair = jcal.Pair(r["segment_id"], r["en"], r["es"])
        etype = next((t for t in TYPE_ORDER if jcal.RULES[t](pair)), None)
        if etype:
            pool.append((r, pair, etype))
    random.Random(SEED).shuffle(pool)
    # keep the three types balanced: James/Santiago and covenant first
    pool.sort(key=lambda x: (not any(k in x[0]["en"].lower() for k in ("james", "covenant", "assembly")),))
    pool = pool[: int(target * 1.4)]
    bad: dict[str, tuple[str, str]] = {}
    for etype in TYPE_ORDER:
        pairs = [p for _, p, t in pool if t == etype]
        if pairs:
            for p, new in jcal.llm_perturb("hydrogen", pairs, etype, complete=complete):
                bad[p.id] = (new, etype)
    items = [
        {"id": r["segment_id"], "en": r["en"], "prev": r["prev"], "es": bad[r["segment_id"]][0]}
        for r, _, _ in pool
        if r["segment_id"] in bad
    ]
    res = _judge(items, complete) if items else {j: {} for j in JUDGES}
    rows, rejected = [], 0
    for r, _, _ in pool:
        sid = r["segment_id"]
        if sid not in bad:
            continue
        v = _verdicts(res, sid)
        if not all(v[j]["has_major"] for j in JUDGES):  # both judges must find a major error
            rejected += 1
            continue
        pen = [res[j][sid].penalty for j in JUDGES]
        rec = recs[sid]
        rows.append({
            "prompt": PROMPT.format(text=r["en"]), "chosen": r["es"], "rejected": bad[sid][0], "_en": r["en"],
            "margin": round(sum(pen) / len(pen) / 10, 3), "error_type": bad[sid][1], "stratum": r["stratum"],
            "segment_id": sid, "rejected_check": v,
            **{**approval_fields(rec), "approval": {**approval_fields(rec)["approval"], "text_sha256": la.text_sha256(r["es"])}},
        })  # fmt: skip
    rows = rows[:target]
    write_jsonl(out / "cpo_triples_v3.jsonl", rows)
    for t in rows:
        la.validate_row(t, text_key="chosen")
    return {"pool": len(pool), "made": len(bad), "rejected_by_judges": rejected, "triples": len(rows),
            "by_type": dict(collections.Counter(r["error_type"] for r in rows))}  # fmt: skip


# ---------------------------------------------------------------------------
# Decontamination proof
# ---------------------------------------------------------------------------


def decontam_proof(out: Path) -> dict:
    files = [out / n for n in ("sermon_pairs_train_v3.jsonl", "verse_pairs_train_v3.jsonl", "glossary_pairs_v3.jsonl")]
    if (out / "cpo_triples_v3.jsonl").exists():
        files.append(out / "cpo_triples_v3.jsonl")
    reps = dc.assert_no_eval_leak(files, splits=GUARD_SPLITS, verses=True)  # raises on a leak
    return {Path(p).name: r.as_dict() for p, r in reps.items()}


def first_round(rec: dict) -> dict:
    """Verdicts of the first judge round for a record or a drop."""
    return rec.get("first_round") or rec["judges"]


def approval_stats(out: Path, name: str = "sermon") -> dict:
    recs, drops = read_jsonl(out / f"{name}_records.jsonl"), read_jsonl(out / f"{name}_drops.jsonl")
    allr = recs + drops
    fr = [first_round(r) for r in allr]
    n = len(allr)
    major = {j: [v[j]["has_major"] for v in fr] for j in JUDGES}
    both_ok = sum(not (major["hydrogen"][i] or major["neon-high"][i]) for i in range(n))
    err = {j: [len(v[j]["errors"]) > 0 for v in fr] for j in JUDGES}
    return {
        "segments": n, "approved": len(recs), "approved_first_round": both_ok,
        "repaired_and_approved": sum(r["repaired"] for r in recs), "dropped": len(drops),
        "approval_rate": len(recs) / n if n else None, "first_round_rate": both_ok / n if n else None,
        "repair_rate": (n - both_ok) / n if n else None,
        "major_rate": {j: sum(major[j]) / n for j in JUDGES} if n else {},
        "any_error_rate": {j: sum(err[j]) / n for j in JUDGES} if n else {},
        "kappa_major": jc.cohen_kappa(major["hydrogen"], major["neon-high"]) if n else None,
        "kappa_any_error": jc.cohen_kappa(err["hydrogen"], err["neon-high"]) if n else None,
        "both_major": sum(major["hydrogen"][i] and major["neon-high"][i] for i in range(n)),
        "only_hydrogen_major": sum(major["hydrogen"][i] and not major["neon-high"][i] for i in range(n)),
        "only_neon_major": sum(major["neon-high"][i] and not major["hydrogen"][i] for i in range(n)),
    }  # fmt: skip


def report(out: Path, dest: Path, extra: dict) -> None:
    """Write the corpus report. ``extra`` holds verse, glossary, cpo and decontam results."""
    sample = {s["id"]: s for s in read_jsonl(out / "sample.jsonl")}
    rows = read_jsonl(out / "sermon_pairs_train_v3.jsonl")
    tried = {r["id"] for r in read_jsonl(out / "sermon_records.jsonl")} | {
        r["id"] for r in read_jsonl(out / "sermon_drops.jsonl")
    }
    by_try = collections.Counter(sample[i]["stratum"] for i in tried)
    by_ok = collections.Counter(r["stratum"] for r in rows)
    st = approval_stats(out)
    L = ["# SFT v3 corpus report (2026-12-16)", "",
         "Built by `python -m training.build_sft_v3`. The Notes section was added by hand. Do not edit this file after merge.", "",
         "## Rows per stratum", "", "| Stratum | Judged | Approved | Share |", "|---|---:|---:|---:|"]  # fmt: skip
    for k in bm.STRATA_ORDER:
        L.append(
            f"| {k} | {by_try[k]} | {by_ok[k]} | {by_ok[k] / by_try[k]:.1%} |" if by_try[k] else f"| {k} | 0 | 0 | |"
        )
    L += [f"| total | {len(tried)} | {len(rows)} | {len(rows) / len(tried):.1%} |", "",
          f"Sermons used: {len({r['chunk_source'] for r in rows})}. Per-sermon cap: {extra['sample']['cap']}. "
          f"Eval-text overlap dropped before sampling: {extra['sample']['text_overlap_drops']} segments.", "",
          "## Approval", "",
          f"- Segments judged: {st['segments']}. Approved in round 1: {st['approved_first_round']} ({st['first_round_rate']:.1%}).",
          f"- Repaired once and then approved: {st['repaired_and_approved']}. Dropped after repair: {st['dropped']}.",
          f"- Final approval rate: {st['approval_rate']:.1%}.",
          f"- Round-1 major or critical rate: hydrogen {st['major_rate']['hydrogen']:.1%}, neon-high {st['major_rate']['neon-high']:.1%}.",
          f"- Round-1 any-error rate (minor included): hydrogen {st['any_error_rate']['hydrogen']:.1%}, neon-high {st['any_error_rate']['neon-high']:.1%}.",
          f"- Judge agreement on major or critical: both {st['both_major']}, only hydrogen {st['only_hydrogen_major']}, "
          f"only neon-high {st['only_neon_major']}. Cohen kappa {st['kappa_major']}.",
          f"- Cohen kappa on any error: {st['kappa_any_error']}.", "",
          "## Other files", "", f"- Verse v3: `{json.dumps(extra['verse'])}`.",
          f"- Glossary pairs: `{json.dumps(extra['glossary'])}`.",
          f"- CPO triples: `{json.dumps(extra['cpo'])}`.", "", "## LLM use", "",
          "| Model | Calls | Cache hits | Errors | Tokens |", "|---|---:|---:|---:|---:|"]  # fmt: skip
    for m, v in llm.summarize_log().items():
        L.append(f"| {m} | {v['calls']} | {v['hits']} | {v['errors']} | {v['tokens']} |")
    tot = sum(v["tokens"] for v in llm.summarize_log().values())
    L += ["", f"Total tokens: {tot}.", "", "## Decontamination", "",
          "`evals.decontam.assert_no_eval_leak(files, splits=MT_TRAIN_GUARD_SPLITS + (\"dev\",), verses=True)` passed. Output:", "",
          "```json", json.dumps(extra["decontam"], indent=1, ensure_ascii=False), "```", "", "## Examples (3 per stratum)", ""]  # fmt: skip
    for k in bm.STRATA_ORDER:
        L += [f"**{k}**", ""]
        for r in [x for x in rows if x["stratum"] == k][:3]:
            tag = " (repaired)" if r["approval"]["repaired"] else ""
            L += [f"- en: {r['en']}", f"  - es{tag}: {r['es']}"]
        L.append("")
    dest.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "stage",
        choices=["sample", "label", "approve", "finalize", "verse", "glossary", "mix", "cpo", "decontam", "report"],
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--cap", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None, help="process the first N sampled segments (pilot)")
    ap.add_argument("--mix-out", type=Path, default=Path("training/configs/sft_v3_mix.json"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1, help="run N approve processes side by side")
    ap.add_argument("--target", type=int, default=300)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    s = a.stage
    if s == "sample":
        res = sample(a.n, a.cap, a.out)
    elif s == "label":
        res = label(read_jsonl(a.out / "sample.jsonl")[: a.limit], a.out)
    elif s == "approve":
        items = sermon_items(a.out, a.limit)
        name = "sermon"
        if a.shards > 1:  # contiguous slices of the items not yet judged; each shard has its own files
            done = {r["id"] for r in read_jsonl(a.out / "sermon_records.jsonl")}
            items = [i for i in items if i["id"] not in done]
            size = -(-len(items) // a.shards)
            items, name = items[a.shard * size : (a.shard + 1) * size], f"sermon_s{a.shard}"
        res = approve_stage(items, a.out, name)
    elif s == "finalize":
        res = finalize_sermon(a.out, a.limit)
    elif s == "verse":
        res = verse_v3(a.out)
    elif s == "glossary":
        res = glossary_stage(a.out)
    elif s == "mix":
        res = write_mix(a.out, a.mix_out)["components"]
    elif s == "cpo":
        res = cpo_stage(a.out, a.target)
    elif s == "report":
        load = lambda n: json.loads((a.out / n).read_text(encoding="utf-8"))
        extra = {k: load(f"{k}.json") for k in ("sample", "verse", "glossary", "cpo", "decontam")}
        report(a.out, Path("docs/evaluation/eval_v2/sft_v3_corpus_20261216.md"), extra)
        res = {"written": True}
    else:
        res = decontam_proof(a.out)
        (a.out / "decontam.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if s in ("sample", "verse", "glossary", "cpo"):
        (a.out / f"{s}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
