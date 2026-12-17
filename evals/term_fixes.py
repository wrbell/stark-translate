"""Term items v1.1: apply fixes that two independent judges both call item errors.

Judge results are `{id: {verdict, reason, fix_accepted, fix_forbidden, fix_sense}}`
per judge. An item changes only when every judge says `item_error`.
The old files are never edited. Output goes to new files.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from evals import terms


def agreement(judges: dict[str, dict[str, dict]], ids: Sequence[str]) -> dict:
    """Counts of verdict pairs for two judges, and simple percent agreement."""
    names = sorted(judges)
    if len(names) != 2:
        raise ValueError("need exactly two judges")
    a, b = names
    pairs = Counter((judges[a][i]["verdict"], judges[b][i]["verdict"]) for i in ids)
    n = len(ids)
    same = sum(v for (x, y), v in pairs.items() if x == y)
    return {"judges": names, "n": n, "agree": same, "rate": same / n if n else 0.0,
            "pairs": {f"{x}/{y}": v for (x, y), v in sorted(pairs.items())}}  # fmt: skip


def consensus_fix(item: dict, verdicts: Sequence[dict]) -> dict | None:
    """Return the changed fields for ``item``, or None unless all judges say item_error.

    Accepted lists: union of the judges' lists (an empty list means no change).
    Forbidden lists: a form stays forbidden only when no judge removed it.
    """
    if not verdicts or any(v["verdict"] != "item_error" for v in verdicts):
        return None
    acc = list(item["accepted"])
    for v in verdicts:
        acc = terms.iter_unique([*acc, *v["fix_accepted"]])
    forb = list(item["forbidden"])
    for v in verdicts:
        if v["fix_forbidden"] or v["fix_accepted"]:
            forb = [f for f in forb if f in v["fix_forbidden"]]
    acc_fold = {terms.fold(a) for a in acc}
    forb = [f for f in forb if terms.fold(f) not in acc_fold]
    return {"accepted": acc, "forbidden": forb}


def apply_fixes(items: Sequence[dict], judges: dict[str, dict[str, dict]]) -> tuple[list[dict], list[dict]]:
    """Return (new items, changelog). Items without a consensus fix are copied unchanged."""
    out, log = [], []
    for it in items:
        verdicts = [j[it["id"]] for j in judges.values() if it["id"] in j]
        fix = consensus_fix(it, verdicts) if len(verdicts) == len(judges) else None
        if fix is None:
            out.append(dict(it))
            continue
        new = {**it, **fix, "v": "1.1", "v1_accepted": it["accepted"], "v1_forbidden": it["forbidden"]}
        out.append(new)
        log.append({"id": it["id"], "term": it["term"], "sense": it.get("sense"),
                    "old_accepted": it["accepted"], "old_forbidden": it["forbidden"],
                    "new_accepted": fix["accepted"], "new_forbidden": fix["forbidden"],
                    "reasons": {k: j[it["id"]]["reason"] for k, j in judges.items()}})  # fmt: skip
    return out, log


def write_v11(items: Sequence[dict], log: Sequence[dict], table_path: Path, items_path: Path) -> None:
    """Write the v1.1 items file and a v1.1 term table that lists the item overrides."""
    items_path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    table = terms.load_table()
    table["version"] = "1.1"
    table["changelog"] = {
        "from": "1",
        "note": "Term entries are unchanged. Item-level overrides are in `item_overrides`.",
        "n_changed": len(log),
    }
    table["item_overrides"] = list(log)
    table_path.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
