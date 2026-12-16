"""Shared helpers for the LLM judges: batched calls with id checks, and agreement stats.

`complete` has the signature of `evals.llm.complete_json`. Tests pass a fake.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from evals import llm

DOMAIN = (
    "Domain: live captions of a church sermon (Stark Road Gospel Hall). The Spanish is "
    "Latin-American Spanish. Bible names follow Reina-Valera: Jacobo is the apostle James, "
    "Santiago is the epistle of James. A caption may be shorter than a full written "
    "translation. Do not mark concise wording that keeps the meaning."
)

Complete = Callable[..., dict]


class MissingIdsError(llm.JudgeError):
    """The judge did not return every id after the retries."""


def stable_shuffle(items: Sequence[Any], seed: int = 0) -> list[Any]:
    out = list(items)
    random.Random(seed).shuffle(out)
    return out


def call_batches(
    model: str,
    items: Sequence[dict],
    build_prompt: Callable[[Sequence[dict]], str],
    schema: dict,
    *,
    batch_size: int = 15,
    max_workers: int = 4,
    retries: int = 2,
    complete: Complete | None = None,
) -> dict[str, dict]:
    """Judge items in batches. Return {id: result}. Every item id must come back.

    Items need a unique "id". A reply may omit or repeat ids. Missing ids are asked
    again (without the cache) up to `retries` times. Unknown ids are ignored.
    Raises MissingIdsError when ids are still missing.
    """
    complete = complete or llm.complete_json
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids")
    got: dict[str, dict] = {}
    last_error: list[str] = []

    def run(chunk: Sequence[dict], cache: bool) -> dict[str, dict]:
        want = {it["id"] for it in chunk}
        try:
            out = complete(model, build_prompt(chunk), schema, cache=cache)
        except llm.JudgeError as exc:
            last_error.append(str(exc))
            return {}
        results = out.get("results")
        if not isinstance(results, list):
            return {}
        return {r["id"]: r for r in results if isinstance(r, dict) and r.get("id") in want}

    pending = list(items)
    for attempt in range(retries + 1):
        chunks = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for part in pool.map(lambda c, a=attempt: run(c, a == 0), chunks):
                got.update(part)
        pending = [it for it in items if it["id"] not in got]
        if not pending:
            break
    if pending:
        raise MissingIdsError(
            f"{model}: {len(pending)} ids missing after retries, first: {pending[0]['id']}"
            + (f"; last error: {last_error[-1]}" if last_error else "")
        )
    return got


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b) -> float | None:
    """Spearman rho with average ranks. None when a side is constant."""
    ra, rb = _ranks(np.asarray(a, float)), _ranks(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def kendall_tau_b(a, b) -> float | None:
    """Kendall tau-b (ties corrected). O(n^2), fine for a few hundred segments."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    da = np.sign(a[:, None] - a[None, :])
    db = np.sign(b[:, None] - b[None, :])
    num = float((da * db).sum())
    den = np.sqrt(float((da != 0).sum()) * float((db != 0).sum()))
    return None if den == 0 else num / den


def cohen_kappa(a, b) -> float | None:
    """Cohen's kappa for two binary label lists. None when chance agreement is 1."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return None if pe == 1.0 else (po - pe) / (1 - pe)
