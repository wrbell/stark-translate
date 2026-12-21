"""Terminology suite for Eval v2 (lane E3).

It replaces the 8-sentence substring canary as the terminology gate.

Parts:
  * term table (`evals/registry/term_table.json`): accepted and forbidden variants
    per glossary term, both directions, with a class.
  * term items: real sermon sentences that hold a term, plus an ambiguity set.
  * scorer: `score_terms(items, hyps)` gives pass/fail and a reason per item.
  * reports: accuracy k/n with Wilson CI, consistency, paired McNemar.

Importing this module loads no model and no spaCy. spaCy is imported on the
first Spanish lemma call. Without spaCy, a simple fallback lemmatizer is used.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from evals import gate, stats, test_ledger

REGISTRY_DIR = Path(__file__).resolve().parent / "registry"
TABLE_PATH = REGISTRY_DIR / "term_table.json"
SETS_PATH = REGISTRY_DIR / "sets.json"

CLASSES = ("name", "sacrament", "doctrine", "book", "office", "place", "other")
DIRECTIONS = ("en-es", "es-en")

# The old 8-sentence canary (training/benchmark_gemma4.py::CANARY_SENTENCES).
# Kept as an alarm only. It is never a gate: it fails valid synonyms.
CANARY_ALARM: tuple[tuple[str, str], ...] = (
    ("And you know, when we think about the atonement — what Christ did for us on that cross...", "expiación"),
    ("God made a covenant with Abraham, and brothers, He keeps His promises.", "pacto"),
    ("It's only by grace, friends. We can't earn it — it's grace through faith.", "gracia"),
    ("And Paul writes about the righteousness of God here in Romans, and what does he mean by that?", "justicia"),
    ("Now, if you turn to the book of James — James has a lot to say about faith and works.", "Santiago"),
    ("You think about James and John, just regular fishermen on the Sea of Galilee.", "Jacobo"),
    ("The speaker tonight was talking about sanctification — what it means to be set apart.", "santificación"),
    ("Let us remember the Lord at the breaking of bread this morning.", "partimiento del pan"),
)


def data_dir() -> Path:
    return Path(os.environ.get("STARK_EVAL_DATA", "/mnt/e/data/eval_v2")) / "terms"


# ---------------------------------------------------------------------------
# Text normalization and lemmas
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\w+(?:['\u2019]\w+)*", re.UNICODE)
NEG_ES = frozenset({"no", "nunca", "jamás", "jamas", "ni", "sin", "tampoco"})
NEG_EN = frozenset({"not", "no", "never", "without", "nor", "neither", "cannot"})
NEG_WINDOW = 3


def fold(s: str) -> str:
    """Lowercase and strip accents."""
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def en_stem(tok: str) -> str:
    """Simple EN lemma: possessive, plural and -ed/-ing endings. Same rule on both sides."""
    t = fold(tok).replace("\u2019", "'")
    if t.endswith("'s"):
        t = t[:-2]
    if t.endswith("n't"):
        return t
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith(("sses", "xes", "zes", "ches", "shes")):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    if len(t) > 5 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 4 and t.endswith("ed"):
        return t[:-2]
    return t


def es_stem(tok: str) -> str:
    """Fallback ES lemma (used only without spaCy): plural endings."""
    t = fold(tok)
    if len(t) > 4 and t.endswith("es"):
        return t[:-2]
    if len(t) > 3 and t.endswith("s"):
        return t[:-1]
    return t


_NLP: dict[str, Any] = {}
_SPACY_FAILED = False


def _spacy_es():
    global _SPACY_FAILED
    if "es" in _NLP:
        return _NLP["es"]
    if _SPACY_FAILED:
        return None
    try:
        import spacy  # lazy import

        _NLP["es"] = spacy.load("es_core_news_md", disable=["parser", "ner"])
    except Exception:  # spaCy or the model is not installed
        _SPACY_FAILED = True
        return None
    return _NLP["es"]


SPACY_LEMMATIZER = "spacy:es_core_news_md"  # the only scoring method that is a gate input (#279)


def lemmatizer_name() -> str:
    return SPACY_LEMMATIZER if spacy_available() else "es_stem"


def spacy_available() -> bool:
    return _spacy_es() is not None


def reset_lemmatizer() -> None:
    """Forget the spaCy state (tests)."""
    global _SPACY_FAILED
    _NLP.clear()
    _SPACY_FAILED = False


# Each position holds a frozenset of forms (surface and lemma). A variant token
# matches a text token when the two sets share a form.
Forms = list[frozenset]
Lemmatizer = Callable[[str, str], Forms]


def lemma_forms(text: str, lang: str) -> Forms:
    """Return one frozenset of folded forms per token."""
    if lang == "es":
        nlp = _spacy_es()
        if nlp is not None:
            out: Forms = []
            for tok in nlp(text):
                if tok.is_space or tok.is_punct:
                    continue
                out.append(frozenset({fold(tok.text), fold(tok.lemma_)}))
            return out
        return [frozenset({fold(t), es_stem(t)}) for t in tokenize(text)]
    return [frozenset({fold(t), en_stem(t)}) for t in tokenize(text)]


def raw_tokens(text: str, lang: str) -> list[str]:
    """Folded surface tokens, aligned with `lemma_forms` positions for negation checks."""
    return [fold(t) for t in tokenize(text)]


def find_variant(variant: str, forms: Forms, lang: str, lem: Lemmatizer) -> list[tuple[int, int]]:
    """Return (start, end) token spans in `forms` where `variant` occurs."""
    v = lem(variant, lang)
    if not v:
        return []
    spans = []
    n = len(v)
    for i in range(len(forms) - n + 1):
        if all(forms[i + j] & v[j] for j in range(n)):
            spans.append((i, i + n))
    return spans


# ---------------------------------------------------------------------------
# Matcher
# ---------------------------------------------------------------------------


def _negated(tokens: list[str], start: int, neg: frozenset) -> bool:
    window = tokens[max(0, start - NEG_WINDOW) : start]
    return any(t in neg or t.endswith("n't") for t in window)


def match_item(item: dict, hyp: str, lem: Lemmatizer | None = None) -> dict:
    """Match one item without a judge.

    Return {"status": "pass"|"fail"|"unsure", "reason": str, "matched": str|None}.
    "unsure" means the judge must decide: no accepted and no forbidden variant,
    both kinds, or a negation near the accepted variant that the source lacks.
    """
    lem = lem or lemma_forms
    tgt = "es" if item["dir"] == "en-es" else "en"
    src = "en" if tgt == "es" else "es"
    forms = lem(hyp, tgt)
    toks = raw_tokens(hyp, tgt)
    acc_hits = []
    for v in item["accepted"]:
        for sp in find_variant(v, forms, tgt, lem):
            acc_hits.append((v, sp))
    forb_hits = []
    for v in item.get("forbidden", []):
        for sp in find_variant(v, forms, tgt, lem):
            # A forbidden form inside an accepted span is not a hit.
            if not any(a[0] <= sp[0] and sp[1] <= a[1] for _, a in acc_hits):
                forb_hits.append((v, sp))
    if acc_hits and not forb_hits:
        v, sp = acc_hits[0]
        neg = NEG_ES if tgt == "es" else NEG_EN
        src_toks = raw_tokens(item["src"], src)
        src_neg = NEG_EN if src == "en" else NEG_ES
        src_has_neg = any(t in src_neg or t.endswith("n't") for t in src_toks)
        if _negated(toks, sp[0], neg) and not src_has_neg:
            return {"status": "unsure", "reason": f"accepted '{v}' near a negation", "matched": v}
        return {"status": "pass", "reason": f"accepted '{v}'", "matched": v}
    if forb_hits and not acc_hits:
        return {"status": "fail", "reason": f"forbidden '{forb_hits[0][0]}'", "matched": None}
    if forb_hits and acc_hits:
        return {
            "status": "unsure",
            "reason": f"accepted '{acc_hits[0][0]}' and forbidden '{forb_hits[0][0]}'",
            "matched": acc_hits[0][0],
        }
    return {"status": "unsure", "reason": "no accepted or forbidden variant found", "matched": None}


# ---------------------------------------------------------------------------
# Judge for unsure items
# ---------------------------------------------------------------------------

JudgeFn = Callable[[list[dict]], list[dict]]

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"pass": {"type": "boolean"}, "reason": {"type": "string"}},
                "required": ["pass", "reason"],
            },
        }
    },
    "required": ["results"],
}


def _judge_prompt(chunk: Sequence[dict]) -> str:
    lang_name = {"en-es": ("English", "Spanish"), "es-en": ("Spanish", "English")}
    parts = [
        "You check theological terminology in machine translation of church sermons "
        "(Brethren assembly, Reina-Valera 1960 conventions).",
        "For each item decide if the translation renders the key term correctly: right sense, "
        "right agreement (number, gender), and not negated or distorted. Synonyms outside the accepted "
        "list are fine when they are valid and fit the sense. A forbidden form, a wrong sense, or "
        "a missing term is a fail.",
        'Reply as JSON {"results":[{"pass":bool,"reason":"short"}]}, one result per item, in order.',
        "",
    ]
    for i, it in enumerate(chunk, 1):
        s, t = lang_name[it["dir"]]
        parts.append(
            f"[{i}] {s} source: {it['src']}\n    {t} translation: {it['hyp']}\n"
            f"    key term: {it['term']}\n    accepted: {it['accepted']}\n    forbidden: {it['forbidden']}\n"
            f"    why unsure: {it['why']}"
        )
    return "\n".join(parts)


TERM_JUDGE_VERSION = 1  # bump when the prompt or the schema changes: stored verdicts are keyed on it


def _item_key(model: str, it: dict) -> str:
    import hashlib

    keep = {k: it.get(k) for k in ("id", "dir", "src", "hyp", "term", "accepted", "forbidden", "why")}
    blob = json.dumps({"v": TERM_JUDGE_VERSION, "model": model, **keep}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def hydrogen_judge(model: str = "hydrogen", batch_size: int = 20) -> JudgeFn:
    """Return a judge function that uses `evals.llm.batch_json` (cached).

    Each verdict is also stored per item (item fields + output) under `<llm cache>/term_items/`. A stored
    verdict is reused whatever batch the item is in, so an arm gets the same term score in every pair.
    """

    from evals import judge_calibration, llm

    if problems := judge_calibration.check_judges([model]):
        raise RuntimeError(f"term judge {model!r} has no passing calibration: {'; '.join(problems)}")
    model_id = llm.resolve_model(model)[1]  # stored verdicts are keyed on the model id, not the alias

    def judge(chunk: list[dict]) -> list[dict]:
        from evals.llm import batch_json, cache_dir

        store = cache_dir() / "term_items"
        keys = [_item_key(model_id, it) for it in chunk]
        got = {k: json.loads((store / f"{k}.json").read_text()) for k in keys if (store / f"{k}.json").exists()}
        miss = list({k: it for k, it in zip(keys, chunk, strict=True) if k not in got}.items())
        if miss:
            res = batch_json(model, [it for _, it in miss], _judge_prompt, JUDGE_SCHEMA, batch_size=batch_size)
            store.mkdir(parents=True, exist_ok=True)
            for (k, _), r in zip(miss, res, strict=True):
                tmp = store / f"{k}.json.tmp"
                tmp.write_text(json.dumps(r, ensure_ascii=False))
                tmp.replace(store / f"{k}.json")
                got[k] = r
        return [got[k] for k in keys]

    return judge


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


def _hyp_list(items: Sequence[dict], hyps: Sequence[str] | dict[str, str]) -> list[str]:
    if isinstance(hyps, dict):
        missing = [it["id"] for it in items if it["id"] not in hyps]
        if missing:
            raise KeyError(f"{len(missing)} items have no hypothesis, first: {missing[:3]}")
        return [hyps[it["id"]] for it in items]
    if len(hyps) != len(items):
        raise ValueError("hyps and items differ in length")
    return list(hyps)


def score_terms(
    items: Sequence[dict],
    hyps: Sequence[str] | dict[str, str],
    judge: JudgeFn | None = None,
    lem: Lemmatizer | None = None,
    reuse: dict[tuple[str, str], dict] | None = None,
) -> list[dict]:
    """Score every item. Return one dict per item, in order.

    Keys: id, pass (bool), reason, decided_by ("matcher"|"judge"|"unsure_no_judge"), matched.
    With no `judge`, an unsure item counts as a fail and decided_by says so.
    `reuse` maps (item id, hyp) to a result already scored: the same output gets the same verdict.
    """
    hl = _hyp_list(items, hyps)
    out: list[dict] = []
    pending: list[tuple[int, dict]] = []
    for i, (it, h) in enumerate(zip(items, hl, strict=True)):
        if reuse and (it["id"], h) in reuse:
            out.append(dict(reuse[(it["id"], h)]))
            continue
        m = match_item(it, h, lem)
        res = {
            "id": it["id"],
            "pass": m["status"] == "pass",
            "reason": m["reason"],
            "decided_by": "matcher",
            "matched": m["matched"],
        }
        out.append(res)
        if m["status"] == "unsure":
            if judge is None:
                res["decided_by"] = "unsure_no_judge"
            else:
                pending.append(
                    (
                        i,
                        {
                            "id": it["id"],
                            "dir": it["dir"],
                            "src": it["src"],
                            "hyp": h,
                            "term": it["term"],
                            "accepted": it["accepted"],
                            "forbidden": it.get("forbidden", []),
                            "why": m["reason"],
                        },
                    )
                )
    if pending:
        verdicts = judge([p[1] for p in pending])
        if len(verdicts) != len(pending):
            raise ValueError("judge returned the wrong number of results")
        for (i, _), v in zip(pending, verdicts, strict=True):
            out[i]["pass"] = bool(v["pass"])
            out[i]["reason"] = f"judge: {v.get('reason', '')} (matcher: {out[i]['reason']})"
            out[i]["decided_by"] = "judge"
    return out


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _acc(k: int, n: int) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "acc": None, "ci_low": None, "ci_high": None}
    lo, hi = stats.wilson_ci(k, n)
    return {"k": k, "n": n, "acc": k / n, "ci_low": lo, "ci_high": hi}


def accuracy_report(items: Sequence[dict], results: Sequence[dict]) -> dict:
    """Accuracy k/n with a Wilson CI: overall, per direction, per class, per direction and class, per set."""
    groups: dict[str, dict[str, list[int]]] = {"by_dir": defaultdict(list), "by_class": defaultdict(list),
                                                "by_dir_class": defaultdict(list), "by_set": defaultdict(list)}  # fmt: skip
    allv = []
    for it, r in zip(items, results, strict=True):
        v = int(r["pass"])
        allv.append(v)
        groups["by_dir"][it["dir"]].append(v)
        groups["by_class"][it["cls"]].append(v)
        groups["by_dir_class"][f"{it['dir']}/{it['cls']}"].append(v)
        groups["by_set"]["ambiguity" if it.get("ambiguity") else "term"].append(v)
    rep: dict[str, Any] = {"overall": _acc(sum(allv), len(allv))}
    for g, d in groups.items():
        rep[g] = {k: _acc(sum(v), len(v)) for k, v in sorted(d.items())}
    judged = sum(r["decided_by"] == "judge" for r in results)
    unsure = sum(r["decided_by"] == "unsure_no_judge" for r in results)
    rep["judge_decided"] = judged
    rep["unsure_no_judge"] = unsure
    return rep


def consistency(items: Sequence[dict], results: Sequence[dict]) -> dict:
    """Document-level consistency: one source term gets one target within a sermon.

    A group is (doc, term, direction) with at least two items whose matched variant is known.
    It is consistent when all items used the same accepted variant (folded).
    """
    g: dict[tuple, list[str]] = defaultdict(list)
    for it, r in zip(items, results, strict=True):
        if it.get("doc") and r.get("matched"):
            g[(it["doc"], it["term"], it["dir"])].append(fold(r["matched"]))
    multi = {k: v for k, v in g.items() if len(v) >= 2}
    ok = sum(len(set(v)) == 1 for v in multi.values())
    out = _acc(ok, len(multi))
    out["inconsistent"] = [[*k, sorted(set(v))] for k, v in multi.items() if len(set(v)) > 1][:20]
    return out


def _bounds(br) -> dict:
    """One-sided 95 % bounds of the paired delta, from a two-sided 90 % bootstrap interval."""
    return {"lower_bound_1s": br.ci_low, "upper_bound_1s": br.ci_high}


def compare_systems(items: Sequence[dict], res_a: Sequence[dict], res_b: Sequence[dict], alpha: float = 0.05) -> dict:
    """Paired exact McNemar per class and overall. A is the system, B the control.

    delta = acc(A) - acc(B). `regression` is the DESIGN guardrail: the one-sided 95 % lower bound of the
    delta (paired bootstrap, clustered by `doc`, no Holm) is below -2 pp. `improvement` is a claim:
    A is better and the Holm-adjusted one-sided p is below alpha. That p is the two-sided sermon-clustered
    paired bootstrap p (`p_value`); the unclustered exact McNemar p is kept as `mcnemar_p`, report only. The ambiguity set is its own row.
    """
    by: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    docs: dict[str, list] = defaultdict(list)
    for it, a, b in zip(items, res_a, res_b, strict=True):
        d = it.get("dir")
        keys = [it["cls"], *(["ambiguity_set"] if it.get("ambiguity") else [])]
        if d:  # per-direction rows: the SFT models train en-es only
            keys += [f"{d}:{it['cls']}", f"{d}:all"]
        for key in keys:
            by[key].append((a["pass"], b["pass"]))
            # a sermon is one cluster; an item without a doc is its own cluster
            docs[key].append(it.get("doc") or f"id:{it['id']}")
    classes = sorted(by)
    rows: dict[str, dict] = {}
    for c in classes:
        a_ok = [x for x, _ in by[c]]
        b_ok = [y for _, y in by[c]]
        mc = stats.mcnemar_exact(a_ok, b_ok)
        n_clusters = len(set(docs[c]))
        # the claim p is the sermon-clustered paired bootstrap (DESIGN rule 3), two-sided; one cluster cannot show it
        boot = stats.paired_bootstrap(a_ok, b_ok, 2000, 0, groups=docs[c], alpha=2 * alpha)
        rows[c] = {
            "n": len(a_ok),
            "acc_system": sum(a_ok) / len(a_ok),
            "acc_control": sum(b_ok) / len(b_ok),
            "delta": (sum(a_ok) - sum(b_ok)) / len(a_ok),
            **_bounds(boot),
            "clustered": any(not g.startswith("id:") for g in docs[c]),
            "n_clusters": n_clusters,
            "p_value": boot.p_value if n_clusters > 1 else 1.0,
            "only_system": mc["only_system"],
            "only_control": mc["only_control"],
            "mcnemar_p": mc["p_value"],  # report only: it ignores sermon clusters
        }
    # Holm runs inside each family: pooled classes, then each direction's rows
    families: dict[str, list[str]] = defaultdict(list)
    for c in classes:
        families[c.split(":")[0] if ":" in c else ""].append(c)
    for key, fam in families.items():
        # p_holm: pooled classes hold the Holm-adjusted ONE-SIDED p of a gain (a loss is p 1 and takes no rank), the
        # rule of gate.term_claim_p; direction rows hold the two-sided Holm p and never claim.
        raw = [gate.one_sided_p(rows[c]) if not key else rows[c]["p_value"] for c in fam]
        adj = stats.holm(raw)
        for c, p in zip(fam, adj, strict=True):
            rows[c]["p_holm"] = p
            # pooled classes: non-inferiority at -2 pp (DESIGN). Direction rows hold about half the items, too few
            # to show non-inferiority, so they fail only on a significant loss (DESIGN addendum 2026-12-17, night).
            if ":" in c:
                rows[c]["regression"] = bool(rows[c]["upper_bound_1s"] < 0)
            else:
                rows[c]["regression"] = bool(rows[c]["lower_bound_1s"] < -gate.TERM_MARGIN)
            # direction rows are guardrails only: they never add a chance to make the promotion claim
            rows[c]["improvement"] = bool(":" not in c and rows[c]["delta"] > 0 and p < alpha)
    a_all = [r["pass"] for r in res_a]
    b_all = [r["pass"] for r in res_b]
    overall = {
        "n": len(a_all),
        "acc_system": sum(a_all) / len(a_all) if a_all else None,
        "acc_control": sum(b_all) / len(b_all) if b_all else None,
        **stats.mcnemar_exact(a_all, b_all),
    }
    return {"overall": overall, "by_class": rows}


def gate_results(compare: dict) -> dict:
    """Shape `compare_systems` output for `evals.run.gate_verdict` (`--term-results`)."""
    keys = ("regression", "improvement", "delta", "p_value", "p_holm", "lower_bound_1s", "upper_bound_1s", "n")
    return {c: {k: r[k] for k in keys} for c, r in compare["by_class"].items()}  # fmt: skip


def alarm_canaries(hyps: Sequence[str]) -> dict:
    """The old 8 substring canaries. An alarm only: it never gates a decision."""
    if len(hyps) != len(CANARY_ALARM):
        raise ValueError(f"need {len(CANARY_ALARM)} hypotheses")
    hits = [exp.lower() in h.lower() for (_, exp), h in zip(CANARY_ALARM, hyps, strict=True)]
    return {"hits": sum(hits), "n": len(hits), "per_item": hits, "note": "alarm only, not a gate"}


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


def load_table(path: Path | None = None) -> dict:
    return json.loads(Path(path or TABLE_PATH).read_text(encoding="utf-8"))


def load_items(path: Path | None = None, subset: str = "full", exclude_splits: Sequence[str] = ()) -> list[dict]:
    """Load term items. `subset` is "full" or "smoke" (the 150-item smoke tier).

    Items whose ``split`` is in `exclude_splits` are left out (screens pass ``("test",)``).
    """
    p = Path(path) if path else data_dir() / "terms.jsonl"
    items = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = [it for it in items if it.get("split") not in set(exclude_splits)]
    if subset == "smoke":
        items = [it for it in items if it.get("smoke")]
    elif subset != "full":
        raise ValueError(f"unknown subset: {subset!r}")
    return items


def enforce_items(items_path, *, include_test: bool, release: bool, tier: str, system: str, flag: str) -> None:
    """Refuse test term items without `release`. Items of the test split are scored only with `include_test`
    (screens drop them), so only then do the rows count; a test file name always counts."""
    p = Path(items_path) if items_path else data_dir() / "terms.jsonl"
    if include_test or test_ledger.is_test_name(p):
        test_ledger.enforce([p], release=release, tier=tier, system=system, flag=flag)


def load_hyps(path: str | Path) -> dict[str, str]:
    """Read a system output JSONL: one {"id", "hyp"} per line."""
    out: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            out[o["id"]] = o["hyp"]
    return out


def items_sha256(items: Iterable[dict]) -> str:
    """sha256 over the full scoring records, sorted by id: what the gate compares to know which items were scored.

    The hash covers every field of each record (id, class, split, accepted and forbidden variants, ...), so a
    changed variant under the same id gives another hash. Canonical JSON: sorted keys, no spacing.
    """
    import hashlib

    rows = sorted(items, key=lambda it: str(it["id"]))
    blob = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_terms(
    items_path: str | Path | None,
    system_path: str | Path,
    control_path: str | Path,
    subset: str = "full",
    judge: JudgeFn | None = None,
    exclude_splits: Sequence[str] = (),
) -> dict:
    """Score a system and a control on the term items. Return the gate input and full report."""
    items = load_items(Path(items_path) if items_path else None, subset, exclude_splits)
    hc = load_hyps(control_path)
    # the control first, so its judge batches are the same in every pair; the system reuses its verdicts
    # where the outputs are identical (a batch-dependent judge must not split identical outputs)
    rc = score_terms(items, hc, judge)
    reuse = {(it["id"], h): r for it, h, r in zip(items, _hyp_list(items, hc), rc, strict=True)}
    rs = score_terms(items, load_hyps(system_path), judge, reuse=reuse)
    cmp = compare_systems(items, rs, rc)
    # The gate must know what was scored. The expected classes come from the whole items file (same split
    # filter, full subset), so a smaller subset or a hand-cut report cannot hide a class.
    whole = load_items(Path(items_path) if items_path else None, "full", exclude_splits)
    classes = {it["cls"] for it in whole} | {"ambiguity_set" for it in whole if it.get("ambiguity")}
    expected = sorted(classes)
    meta = {
        "subset": subset,
        "n_items": len(items),
        "expected_classes": expected,
        "excluded_splits": sorted(exclude_splits),
        "items_sha256": items_sha256(items),
        "system_sha256": sha256_file(Path(system_path)),  # binds the report to the model pair it scored
        "control_sha256": sha256_file(Path(control_path)),
        "lemmatizer": lemmatizer_name(),  # the gate refuses a report that spaCy did not score
    }
    return {
        "terms_judge": judge is not None,
        "gate": {**gate_results(cmp), "_meta": meta},
        "compare": cmp,
        "system": accuracy_report(items, rs),
        "control": accuracy_report(items, rc),
        "consistency_system": consistency(items, rs),
        "consistency_control": consistency(items, rc),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Score term outputs alone (no neural metric): `python -m evals.terms --system s --control c --out r.json`."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--items", help="term items JSONL (default: $STARK_EVAL_DATA/terms/terms.jsonl)")
    ap.add_argument("--system", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--subset", choices=("smoke", "full"), default="full")
    ap.add_argument("--include-test", action="store_true", help="score the test split too (release tier only)")
    ap.add_argument("--terms-judge", action="store_true", help="hydrogen decides items the matcher is unsure about")
    ap.add_argument("--release", action="store_true", help="allow test items (with --include-test); the run is logged")
    ap.add_argument(
        "--allow-stem", action="store_true", help="score without spaCy (fallback stemmer; not a gate input)"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not spacy_available() and not a.allow_stem:
        ap.error(
            "spaCy es_core_news_md is not installed in this interpreter (use the stark-eval venv) or pass --allow-stem"
        )
    enforce_items(
        a.items, include_test=a.include_test, release=a.release, tier="screen", system=a.system, flag="--release"
    )
    judge = hydrogen_judge() if a.terms_judge else None
    rep = run_terms(a.items, a.system, a.control, a.subset, judge, exclude_splits=() if a.include_test else ("test",))
    rep["lemmatizer"] = lemmatizer_name()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"terms {a.subset}: gate input -> {a.out}")
    return 0


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def register_set(name: str, path: Path, extra: dict | None = None) -> dict:
    """Record the sha256 of a set under its own key in `evals/registry/sets.json`."""
    reg = json.loads(SETS_PATH.read_text()) if SETS_PATH.exists() else {}
    reg[name] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size, **(extra or {})}
    SETS_PATH.write_text(json.dumps(reg, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    return reg[name]


def iter_unique(xs: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
