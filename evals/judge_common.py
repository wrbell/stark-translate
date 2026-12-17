"""Shared helpers for the LLM judges: batched calls with id checks, and agreement stats.

`complete` has the signature of `evals.llm.complete_json`. Tests pass a fake.
"""

from __future__ import annotations

import hashlib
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


# ---------------------------------------------------------------- judge-family split
# Each family is judged by its own judges. A segment goes to one family by a hash of its id.
FAMILIES: dict[str, tuple[str, ...]] = {"gemini": ("hydrogen", "neon-high"), "terra": ("terra",)}
DEFAULT_OVERLAP = 0.2
MIN_OVERLAP = 10  # fewer overlap segments than this give no usable family comparison


def hash_unit(key: str, salt: str) -> float:
    """Stable value in [0, 1) from the key. The same key and salt always give the same value."""
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16**12


def assign_families(
    ids: Sequence[str],
    families: Sequence[str],
    overlap: float = DEFAULT_OVERLAP,
    shares: Sequence[float] | None = None,
) -> tuple[dict[str, str], set[str]]:
    """Return ({id: primary family}, overlap ids). The primary share is even unless `shares` is given.

    An overlap id is judged by every family. The overlap draw uses its own salt, so it is
    independent of the family draw.
    """
    fams = list(families)
    shares = list(shares) if shares else [1 / len(fams)] * len(fams)
    if len(shares) != len(fams) or abs(sum(shares) - 1) > 1e-9:
        raise ValueError("shares must have one value per family and sum to 1")
    if not 0 <= overlap <= 1:
        raise ValueError("overlap must be between 0 and 1")
    edges = np.cumsum(shares)
    primary: dict[str, str] = {}
    for i in ids:
        u = hash_unit(i, "family")
        primary[i] = fams[min(int(np.searchsorted(edges, u, side="right")), len(fams) - 1)]
    shared = {i for i in ids if hash_unit(i, "overlap") < overlap}
    return primary, shared


def family_ids(primary: dict[str, str], shared: set[str], family: str) -> set[str]:
    """Ids a family judges: its own segments plus the overlap."""
    return {i for i, f in primary.items() if f == family} | shared


def cohen_kappa_labels(a: Sequence, b: Sequence) -> float | None:
    """Cohen's kappa for two label lists with any number of classes. None when chance agreement is 1."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((sum(x == c for x in a) / n) * (sum(y == c for y in b) / n) for c in set(a) | set(b))
    return None if pe == 1.0 else (po - pe) / (1 - pe)


def label_agreement(a: Sequence, b: Sequence) -> dict:
    """Agreement rate and Cohen's kappa between two label lists."""
    n = len(a)
    return {"n": n, "agreement": (sum(x == y for x, y in zip(a, b, strict=True)) / n) if n else None,
            "kappa": cohen_kappa_labels(a, b)}  # fmt: skip


def cis_disjoint(a: dict, b: dict) -> bool:
    """True when two summaries' [ci_low, ci_high] intervals do not overlap."""
    return a["ci_high"] < b["ci_low"] or b["ci_high"] < a["ci_low"]


def uncalibrated(families: dict[str, Sequence[str]], calibrated: dict[str, bool] | None) -> list[str]:
    """Judges of the used families without a passing calibration. `None` means the caller did not check."""
    if calibrated is None:
        return []
    return [j for js in families.values() for j in js if not calibrated.get(j)]
