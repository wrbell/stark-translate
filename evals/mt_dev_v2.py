"""Grow the MT dev set (`mt_sermon_en_es/dev_v2.jsonl`). The old `dev.jsonl` stays.

Steps (run in order, each writes under `$STARK_EVAL_DATA/mt_work/dev_v2/`):
    pick      choose extra clean sermons, add them to `mt_splits.json` as `mt_dev_extra`
    sample    stratified segments of the extra sermons
    refs      references: Ref A hydrogen drafts and neon-high edits, Ref B terra translates;
              meaning adjudication is split by segment hash between hydrogen and terra
    finalize  dev_v2 = old dev rows + new rows, sha256 into `evals/registry/sets.json`
    filter-sft  copy the SFT v3 sermon files without the new dev sermons

`mt_test` and the old `dev.jsonl` are never changed.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from evals import build_mt_sets as bm
from evals import decontam as dc
from evals import llm
from evals import splits as sp

DEV_V2_TARGET_SERMONS = 25
SAMPLE_N = 670  # segments drawn from the new sermons (about 10 % are dropped by adjudication)
SAMPLE_CAP = 75
MAX_SFT_ROWS = 6  # prefer sermons that the SFT v3 corpus uses little: fewer rows to remove
FAMILY_A = {"draft": "hydrogen", "edit": "neon-high"}
FAMILY_B = "terra"
JUDGES = ("hydrogen", "terra")
SFT_DIR = Path("/mnt/e/data/sft_v3")


def work() -> Path:
    d = bm.work_dir() / "dev_v2"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Adjudication routing
# ---------------------------------------------------------------------------


def route(seg_id: str) -> tuple[str, bool]:
    """Return (primary judge, judged by both).

    A segment hash splits the load: half the segments go to hydrogen, half to terra.
    A second hash picks 20 % of the segments for both judges (the overlap).
    """
    h = int.from_bytes(hashlib.sha256(seg_id.encode()).digest()[:8], "big")
    return JUDGES[h % 2], (h // 2) % 5 == 0


def cohen_kappa(pairs: Sequence[tuple[bool, bool]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def adjudicate(both: Sequence[dict]) -> tuple[list[dict], list[dict], dict]:
    """Meaning check of Ref A against Ref B, split between two families.

    ``both`` items need ``id``, ``en``, ``a``, ``b``. Returns (kept items with ``adjudication``,
    dropped items, stats). A segment is dropped only when two judges both say different.
    A segment with one verdict "different" goes to the other family for a second verdict.
    """
    plan = {x["id"]: route(x["id"]) for x in both}
    verdict: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    calls = {}
    for j in JUDGES:
        mine = [x for x in both if plan[x["id"]][0] == j or plan[x["id"]][1]]
        got = bm._by_id(mine, llm.batch_json(j, mine, bm.judge_prompt, bm.JUDGE_SCHEMA, batch_size=30)) if mine else {}
        for i, r in got.items():
            verdict[i][j] = r
        calls[j] = len(mine)
    second = collections.defaultdict(list)  # judge -> items that need its second opinion
    for x in both:
        v = verdict[x["id"]]
        if len(v) == 1 and not next(iter(v.values()))["same"]:
            other = JUDGES[1 - JUDGES.index(next(iter(v)))]
            second[other].append(x)
    for j, items in second.items():
        got = bm._by_id(items, llm.batch_json(j, items, bm.judge_prompt, bm.JUDGE_SCHEMA, batch_size=30))
        for i, r in got.items():
            verdict[i][j] = r
        calls[j] += len(items)
    kept, dropped = [], []
    overlap_pairs: list[tuple[bool, bool]] = []
    st = {"in": len(both), "judged_by": calls, "missing": 0, "escalated": sum(len(v) for v in second.values())}
    for x in both:
        v = verdict[x["id"]]
        if not v:
            st["missing"] += 1
            continue
        if plan[x["id"]][1] and len(v) == 2:
            overlap_pairs.append((v["hydrogen"]["same"], v["terra"]["same"]))
        same = [r["same"] for r in v.values()]
        if any(same):
            status = "agree" if all(same) else "split_kept"
            kept.append({**x, "adjudication": status, "judged_by": sorted(v)})
        else:
            dropped.append({"id": x["id"], "en": x["en"], "a": x["a"], "b": x["b"],
                            "reasons": {j: r["reason"] for j, r in v.items()}})  # fmt: skip
    po = collections.Counter(overlap_pairs)
    st["overlap"] = {
        "n": len(overlap_pairs),
        "both_same": po[(True, True)],
        "both_diff": po[(False, False)],
        "hydrogen_same_terra_diff": po[(True, False)],
        "hydrogen_diff_terra_same": po[(False, True)],
        "agreement": (po[(True, True)] + po[(False, False)]) / len(overlap_pairs) if overlap_pairs else None,
        "kappa": cohen_kappa(overlap_pairs),
    }
    st["dropped"] = len(dropped)
    return kept, dropped, st


def build_refs(segs: Sequence[dict], tagger: bm.Tagger) -> tuple[list[dict], list[dict], dict]:
    """Ref A (hydrogen draft, neon-high edit), Ref B (terra), then split adjudication."""
    a = bm.reference_a(segs, tagger, **FAMILY_A)
    b = bm.reference_b(segs, tagger, model=FAMILY_B)
    both, missing, length = [], [], []
    for s in segs:
        ra, rb = a.get(s["id"]), b.get(s["id"])
        if ra is None or rb is None:
            missing.append(s["id"])
        elif not (bm._length_ok(s["src"], ra["es"]) and bm._length_ok(s["src"], rb)):
            length.append(s["id"])
        else:
            both.append({"id": s["id"], "en": s["src"], "a": ra["es"], "b": rb, "seg": s, "a_changed": ra["changed"]})
    kept, dropped, st = adjudicate(both)
    rows = [
        {
            **x["seg"],
            "refs": [x["a"], x["b"]],
            "adjudication": x["adjudication"],
            "a_changed": x["a_changed"],
            "ref_pipeline": "v2",
            "judged_by": x["judged_by"],
        }
        for x in kept
    ]
    st.update({"segments_in": len(segs), "missing_refs": len(missing), "length_drops": len(length),
               "a_changed": sum(x["a_changed"] for x in kept)})  # fmt: skip
    return rows, dropped, st


# ---------------------------------------------------------------------------
# Sermon pick
# ---------------------------------------------------------------------------


def sft_row_counts(path: Path) -> collections.Counter:
    """Rows per sermon id in a JSONL file (rows with no sermon id are skipped)."""
    c: collections.Counter = collections.Counter()
    if path.exists():
        for row in sp.iter_jsonl(path):
            vid = sp.row_sermon_id(row)
            if vid:
                c[vid] += 1
    return c


def pick_extra(pool: list[dict], rows: collections.Counter, n: int, max_rows: int = MAX_SFT_ROWS) -> list[dict]:
    """Choose ``n`` sermons by (type, year) round-robin. Sermons with fewer SFT rows come first."""
    small = [s for s in pool if rows[s["id"]] <= max_rows]
    chosen = bm.select_sermons(small, [], n)
    if len(chosen) < n:  # not enough small ones: take the next by row count
        rest = sorted((s for s in pool if s not in chosen), key=lambda s: (rows[s["id"]], s["id"]))
        chosen += rest[: n - len(chosen)]
    return chosen


def stage_pick() -> None:
    reg = json.loads(dc.MT_REGISTRY.read_text(encoding="utf-8"))
    if reg.get("mt_dev_extra"):
        print("mt_dev_extra already set:", len(reg["mt_dev_extra"]))
        return
    paths = bm.transcript_paths()
    transcripts = {v: bm.transcript_text(p) for v, p in paths.items()}
    clean, _ = bm.clean_sermon_check(transcripts, bm._corpora())
    used = {s["id"] for s in reg["mt_test"]} | {s["id"] for s in reg["mt_dev"]}
    srg = sp.load_sermon_registry()
    pool = []
    for v in sorted(clean - used):
        if len(transcripts[v].split()) < bm.MIN_SERMON_WORDS:
            continue
        r = srg.by_id.get(v, {"id": v})
        pool.append({"id": v, "title": r.get("title", ""), "type": r.get("type", "unknown"), "date": r.get("date"),
                     "speakers": r.get("speakers"), "base_split": r.get("split", "train"),
                     "words": len(transcripts[v].split())})  # fmt: skip
    rows = sft_row_counts(SFT_DIR / "sermon_pairs_train_v3.jsonl")
    n = DEV_V2_TARGET_SERMONS - len(reg["mt_dev"])
    extra = sorted(pick_extra(pool, rows, n), key=lambda s: s["id"])
    for s in extra:
        s["sft_v3_rows"] = rows[s["id"]]
    reg["mt_dev_extra"] = extra
    reg["counts_by_type"]["mt_dev_extra"] = dict(collections.Counter(s["type"] for s in extra))
    reg["disjoint"] = reg["disjoint"] and not ({s["id"] for s in extra} & used)
    dc.MT_REGISTRY.write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"pool": len(pool), "picked": len(extra), "sft_rows": sum(s["sft_v3_rows"] for s in extra)}))


def stage_sample() -> None:
    reg = json.loads(dc.MT_REGISTRY.read_text(encoding="utf-8"))
    paths = bm.transcript_paths()
    tagger = bm._tagger()
    cands: list[dict] = []
    for s in reg["mt_dev_extra"]:
        cands += bm.candidate_segments(s["id"], bm.transcript_text(paths[s["id"]]), tagger)
    picked, rep = bm.sample_strata(cands, SAMPLE_N, SAMPLE_CAP, sp.SEED + 3)
    bm.write_jsonl(work() / "sample.jsonl", picked)
    (work() / "sample_report.json").write_text(json.dumps({"candidates": len(cands), **rep}, indent=1))
    print(json.dumps({"candidates": len(cands), "picked": len(picked)}))


def stage_refs() -> None:
    segs = bm.read_jsonl(work() / "sample.jsonl")
    rows, dropped, st = build_refs(segs, bm._tagger())
    bm.write_jsonl(work() / "refs.jsonl", rows)
    bm.write_jsonl(work() / "drops.jsonl", dropped)
    st["llm"] = llm.summarize_log()
    (work() / "refs_report.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in st.items() if k != "llm"}))


ARM_TRAINING = (  # training files of the fine-tuned arms (spike, v1, v1.1, v2-cpo)
    "hybrid_runs/data/sermon_1800.jsonl",
    "hybrid_runs/data/verse_1800.jsonl",
    "bible_data/v1_corpus/mixed.jsonl",
    "bible_data/v1_corpus/mixed_v1.1.jsonl",
    "preference/v1.1_triples.jsonl",
)


def leak_filter(rows: Sequence[dict], train_rows: Sequence[dict], min_words: int = dc.BLOCKING_MIN_WORDS):
    """Split ``rows`` into (clean, leaked). A row leaks when a training row matches its source text."""
    index = dc.EvalIndex([dc.EvalSegment(r["src"], "dev_v2", r.get("sermon")) for r in rows], min_words=min_words)
    bad: set[str] = set()
    for t in train_rows:
        text = sp.row_text(t)
        hit = index.match(text) if text else None
        if hit:
            bad.add(hit[1].text)
    return [r for r in rows if r["src"] not in bad], [r for r in rows if r["src"] in bad]


def stage_finalize() -> None:
    train = [r for rel in ARM_TRAINING if (p := sp.resolve_data(rel)) for r in sp.iter_jsonl(p)]
    old = [json.loads(line) for line in (bm.set_dir("mt_sermon_en_es") / "dev.jsonl").read_text().splitlines()]
    for r in old:
        r["ref_pipeline"] = "v1"
    fresh, leaked = leak_filter(bm.read_jsonl(work() / "refs.jsonl"), train)
    bm.write_jsonl(work() / "leaked.jsonl", leaked)
    new = [bm.to_row(r, "en-es") | {"ref_pipeline": "v2", "judged_by": r["judged_by"]} for r in fresh]
    dst = bm.set_dir("mt_sermon_en_es") / "dev_v2.jsonl"
    bm.write_jsonl(dst, old + new)
    reg = bm.register_sets({"mt_sermon_en_es/dev_v2": dst})
    print(
        json.dumps(
            {
                "old": len(old),
                "new": len(new),
                "leaked_dropped": len(leaked),
                "sha": reg["mt_sermon_en_es"]["dev_v2"]["sha256"],
            }
        )
    )


def _row_sermon(row: dict) -> str | None:
    """Sermon id of an SFT row: chunk source, `sermon` field, or the prefix of `id` (`<video id>-<n>`)."""
    vid = sp.row_sermon_id(row) or row.get("sermon")
    if not vid and isinstance(row.get("id"), str) and "-" in row["id"]:
        vid = row["id"].rsplit("-", 1)[0]
    return vid


def stage_filter_sft() -> None:
    """Write SFT v3 sermon files without the new dev sermons. The originals stay."""
    reg = json.loads(dc.MT_REGISTRY.read_text(encoding="utf-8"))
    drop = {s["id"] for s in reg["mt_dev_extra"]}
    out = Path(os.environ.get("STARK_EVAL_DATA", "/mnt/e/data/eval_v2")).parent / "sft_v3_dev2"
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in (
        "sermon_pairs_train_v3.jsonl",
        "sermon_records.jsonl",
        "sermon_drops.jsonl",
        "labels.jsonl",
        "sample.jsonl",
    ):
        src = SFT_DIR / name
        if not src.exists():
            continue
        kept = [r for r in sp.iter_jsonl(src) if _row_sermon(r) not in drop]
        n_all = sum(1 for _ in sp.iter_jsonl(src))
        bm.write_jsonl(out / name, kept)
        report[name] = {"in": n_all, "out": len(kept), "removed": n_all - len(kept)}
    print(json.dumps(report, indent=1))


STAGES = {"pick": stage_pick, "sample": stage_sample, "refs": stage_refs, "finalize": stage_finalize,
          "filter-sft": stage_filter_sft}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    args = ap.parse_args(argv)
    os.environ.setdefault("STARK_LLM_JUDGE_LOG", "/mnt/e/logs/llm_judge_mt_dev_v2.jsonl")
    STAGES[args.stage]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
