"""CPU helpers for the W17 CT2 screen: which dev items come from sermons a Whisper adapter trained on.

    python -m evals.seen_report seen --set [name=]<set.jsonl> [--set ...] --out seen.json [--ids-dir DIR]
    python -m evals.seen_report filter --in X.jsonl --ids unseen_ids.txt --out Y.jsonl
    python -m evals.seen_report identity A.jsonl B.jsonl      # same id, same hyp (A/A of a control re-run)

Exposure comes from the sermon registry (`evals/registry/sermon_splits.json`, `seen_in`: the training corpora
that contain the sermon). No new list. W16 lineage = every `whisper_*` corpus except `whisper_w17_mixed` and
`whisper_deepgram_eval` (an eval set); W17 = that lineage plus `whisper_w17_mixed`. "Unseen" means unseen by
both. A row with no sermon in the registry (FLEURS, Common Voice) is counted as `no_sermon`: there is no
registry evidence either way, and it counts as unseen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evals import splits as sp

W17_ONLY = ("whisper_w17_mixed",)
NOT_TRAINING = ("whisper_deepgram_eval",)


def lineage(registry: sp.SermonRegistry) -> tuple[set[str], set[str]]:
    """(W16 corpora, W17 corpora) from the registry's corpus list."""
    names = {n for n, c in registry.data.get("corpus_files", {}).items() if c.get("kind") == "whisper"}
    w16 = names - set(W17_ONLY) - set(NOT_TRAINING)
    return w16, w16 | set(W17_ONLY)


def row_sermon(row: dict, registry: sp.SermonRegistry) -> str | None:
    for cand in (row.get("group"), sp.row_sermon_id(row), sp.video_id_from_name(str(row.get("id", "")))):
        if cand and cand in registry.by_id:
            return cand
    return None


def classify(rows: list[dict], registry: sp.SermonRegistry) -> dict:
    w16, w17 = lineage(registry)
    out = {
        "n": len(rows),
        "seen_w16": 0,
        "seen_w17": 0,
        "seen_either": 0,
        "no_sermon": 0,
        "unseen_ids": [],
        "seen_sermons": {},
    }
    for r in rows:
        vid = row_sermon(r, registry)
        seen_in = set(registry.by_id[vid].get("seen_in", [])) if vid else set()
        a, b = bool(seen_in & w16), bool(seen_in & w17)
        out["no_sermon"] += vid is None
        out["seen_w16"] += a
        out["seen_w17"] += b
        out["seen_either"] += a or b
        if a or b:
            out["seen_sermons"][vid] = out["seen_sermons"].get(vid, 0) + 1
        else:
            out["unseen_ids"].append(r["id"])
    out["n_unseen"] = len(out["unseen_ids"])
    return out


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def identity(a: Path, b: Path) -> dict:
    ha = {r["id"]: r["hyp"] for r in read_jsonl(a)}
    hb = {r["id"]: r["hyp"] for r in read_jsonl(b)}
    common = ha.keys() & hb.keys()
    diff = sorted(i for i in common if ha[i] != hb[i])
    return {
        "n_a": len(ha),
        "n_b": len(hb),
        "n_common": len(common),
        "identical": len(common) - len(diff),
        "differing_ids": diff[:20],
        "identical_all": len(diff) == 0 and len(ha) == len(hb) == len(common),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seen")
    s.add_argument("--set", action="append", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--ids-dir", help="write <set stem>.unseen_ids.txt here")
    f = sub.add_parser("filter")
    f.add_argument("--in", dest="src", required=True)
    f.add_argument("--ids", required=True)
    f.add_argument("--out", required=True)
    i = sub.add_parser("identity")
    i.add_argument("a")
    i.add_argument("b")
    a = ap.parse_args(argv)
    if a.cmd == "seen":
        reg = sp.load_sermon_registry()
        res = {}
        for spec in a.set:  # `name=path` or a bare path (the name is then the file stem)
            name, _, path = spec.partition("=") if "=" in spec else (Path(spec).stem, "", spec)
            c = classify(read_jsonl(Path(path)), reg)
            ids = c.pop("unseen_ids")
            if a.ids_dir:
                Path(a.ids_dir).mkdir(parents=True, exist_ok=True)
                (Path(a.ids_dir) / f"{name}.unseen_ids.txt").write_text("".join(x + "\n" for x in ids))
            res[name] = c
            print(
                f"{name}: n={c['n']} seen_w16={c['seen_w16']} seen_w17={c['seen_w17']} "
                f"seen_either={c['seen_either']} no_sermon={c['no_sermon']} unseen={c['n_unseen']}"
            )
        Path(a.out).write_text(json.dumps(res, indent=1))
    elif a.cmd == "filter":
        keep = {x.strip() for x in Path(a.ids).read_text().splitlines() if x.strip()}
        rows = [r for r in read_jsonl(Path(a.src)) if r["id"] in keep]
        Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{a.out}: {len(rows)} rows")
    else:
        res = identity(Path(a.a), Path(a.b))
        print(json.dumps(res))
        return 0 if res["identical_all"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
