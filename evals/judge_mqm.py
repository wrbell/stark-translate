"""GEMBA-MQM-style error-span judge.

For each segment a judge lists error spans with a category and a severity.
Score = (minor 1, major 5, critical 10) summed, per 100 source words.
Two judges (hydrogen, neon) run independently. The module reports each score,
a combined score and the agreement between the judges.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from evals import judge_common as jc

WEIGHTS = {"minor": 1, "major": 5, "critical": 10}
CATEGORIES = ("accuracy", "fluency", "terminology", "style", "locale")
SUBCATEGORIES = ("mistranslation", "omission", "addition", "untranslated", "none")
SEVERITIES = tuple(WEIGHTS)
JUDGES = ("hydrogen", "neon")

SCHEMA = {
    "type": "object",
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "errors"],
                "properties": {
                    "id": {"type": "string"},
                    "errors": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["span", "category", "severity", "explanation"],
                            "properties": {
                                "span": {"type": "string"},
                                "category": {"type": "string", "enum": list(CATEGORIES)},
                                "subcategory": {"type": "string", "enum": list(SUBCATEGORIES)},
                                "severity": {"type": "string", "enum": list(SEVERITIES)},
                                "explanation": {"type": "string"},
                            },
                        },
                    },
                },
            },
        }
    },
}


@dataclass
class MqmItem:
    id: str
    src: str
    hyp: str
    lang_pair: str = "en-es"
    prev: str = ""
    refs: tuple[str, ...] = ()
    group: str | None = None


@dataclass
class MqmResult:
    id: str
    errors: list[dict] = field(default_factory=list)
    words: int = 1

    @property
    def penalty(self) -> int:
        return sum(WEIGHTS[e["severity"]] for e in self.errors)

    @property
    def score(self) -> float:
        """Penalty per 100 source words."""
        return 100.0 * self.penalty / max(1, self.words)

    @property
    def has_major(self) -> bool:
        return any(e["severity"] in ("major", "critical") for e in self.errors)


def src_words(text: str) -> int:
    return max(1, len(text.split()))


def build_prompt(items: Sequence[dict]) -> str:
    langs = {"en-es": ("English", "Spanish"), "es-en": ("Spanish", "English")}
    head = [
        "You are a professional translation quality annotator (MQM).",
        jc.DOMAIN,
        "For each item, find every error in HYP, the translation of SRC.",
        "Rules:",
        "- Copy the error span exactly from HYP (or from SRC for an omission).",
        "- category: accuracy (set subcategory to mistranslation, omission, addition or untranslated),"
        " fluency, terminology, style, locale. Use subcategory none for the other categories.",
        "- severity: minor = small flaw, the meaning is kept. major = the meaning is wrong or lost for"
        " a listener. critical = the error reverses the meaning, names the wrong person, or"
        " would mislead about doctrine.",
        "- PREV is the previous caption. Use it only for context.",
        "- REFS, when present, are good translations. Other wording that keeps the meaning is not an error.",
        "- A correct item has an empty errors list. Do not invent errors.",
        'Return JSON {"results": [{"id": ..., "errors": [...]}]} with exactly one result per item id.',
        "Items (JSON lines):",
    ]
    for it in items:
        src_l, tgt_l = langs[it.get("lang_pair", "en-es")]
        row = {"id": it["id"], f"SRC ({src_l})": it["src"], f"HYP ({tgt_l})": it["hyp"], "PREV": it.get("prev", "")}
        if it.get("refs"):
            row["REFS"] = list(it["refs"])
        head.append(json.dumps(row, ensure_ascii=False))
    return "\n".join(head)


def _clean_errors(raw: dict) -> list[dict]:
    out = []
    for e in raw.get("errors") or []:
        sev = e.get("severity")
        if sev not in WEIGHTS:
            continue
        out.append(
            {
                "span": str(e.get("span", "")),
                "category": e.get("category") if e.get("category") in CATEGORIES else "accuracy",
                "subcategory": e.get("subcategory") if e.get("subcategory") in SUBCATEGORIES else "none",
                "severity": sev,
                "explanation": str(e.get("explanation", "")),
            }
        )
    return out


def judge_items(model: str, items: Sequence[MqmItem], *, batch_size: int = 15, complete=None) -> list[MqmResult]:
    """One judge over all items. Results come back in input order."""
    rows = [
        {"id": i.id, "src": i.src, "hyp": i.hyp, "prev": i.prev, "refs": list(i.refs), "lang_pair": i.lang_pair}
        for i in items
    ]
    got = jc.call_batches(model, rows, build_prompt, SCHEMA, batch_size=batch_size, complete=complete)
    return [MqmResult(i.id, _clean_errors(got[i.id]), src_words(i.src)) for i in items]


def corpus_score(results: Sequence[MqmResult]) -> float:
    """Penalty per 100 source words over the whole set."""
    return 100.0 * sum(r.penalty for r in results) / sum(r.words for r in results)


def critical_count(results: Sequence[MqmResult]) -> int:
    return sum(e["severity"] == "critical" for r in results for e in r.errors)


def agreement(a: Sequence[MqmResult], b: Sequence[MqmResult]) -> dict:
    """Segment-level agreement between two judges on the same items."""
    sa, sb = [r.score for r in a], [r.score for r in b]
    return {
        "kendall_tau_b": jc.kendall_tau_b(sa, sb),
        "spearman": jc.spearman(sa, sb),
        "kappa_major_critical": jc.cohen_kappa([r.has_major for r in a], [r.has_major for r in b]),
        "n": len(a),
    }


def ratio_bootstrap(sys_res, ctl_res, groups=None, n_resamples=2000, seed=0, alpha=0.05) -> dict:
    """Cluster bootstrap of the corpus score difference (system - control).

    Resamples groups (for example sermons). Each draw recomputes
    100 * sum(penalty) / sum(words) for both systems. `upper` is the one-sided
    (1 - alpha) bound, used for the non-inferiority guardrail.
    """
    n = len(sys_res)
    keys: dict = {}
    idx = np.array([keys.setdefault(g, len(keys)) for g in (groups or range(n))])
    m = len(keys)
    ps = np.bincount(idx, weights=[r.penalty for r in sys_res], minlength=m)
    pc = np.bincount(idx, weights=[r.penalty for r in ctl_res], minlength=m)
    w = np.bincount(idx, weights=[r.words for r in sys_res], minlength=m)
    draws = np.random.default_rng(seed).integers(0, m, size=(n_resamples, m))
    boot = 100.0 * (ps[draws].sum(1) - pc[draws].sum(1)) / w[draws].sum(1)
    delta = 100.0 * (ps.sum() - pc.sum()) / w.sum()
    return {
        "delta": float(delta),
        "ci_low": float(np.quantile(boot, alpha / 2)),
        "ci_high": float(np.quantile(boot, 1 - alpha / 2)),
        "upper": float(np.quantile(boot, 1 - alpha)),
        "n": n,
        "n_groups": m,
    }


def run_mqm(
    sys_items: Sequence[MqmItem],
    ctl_items: Sequence[MqmItem] | None = None,
    judges: Sequence[str] = JUDGES,
    *,
    margin: float = 0.5,
    complete=None,
    resamples: int = 2000,
) -> dict:
    """Run every judge over the system (and control) outputs and build the report.

    Guardrail per judge: upper bound of (system - control) score <= margin.
    Without a control the report has scores and agreement only.
    """
    groups = [i.group or i.id for i in sys_items]
    per, sys_all, ctl_all = {}, {}, {}
    for j in judges:
        s = judge_items(j, sys_items, complete=complete)
        sys_all[j] = s
        entry = {
            "score": corpus_score(s),
            "critical": critical_count(s),
            "major_rate": float(np.mean([r.has_major for r in s])),
        }
        if ctl_items is not None:
            c = judge_items(j, ctl_items, complete=complete)
            ctl_all[j] = c
            d = ratio_bootstrap(s, c, groups, resamples)
            entry |= {"control_score": corpus_score(c), "control_critical": critical_count(c), "delta": d,
                      "guardrail_pass": d["upper"] <= margin}  # fmt: skip
        per[j] = entry
    report = {"n": len(sys_items), "judges": per}
    report["combined_score"] = float(np.mean([p["score"] for p in per.values()]))
    if len(judges) >= 2:
        report["agreement"] = agreement(sys_all[judges[0]], sys_all[judges[1]])
    if ctl_items is not None:
        report["guardrail_pass"] = all(p["guardrail_pass"] for p in per.values())
        report["verdict"] = "pass" if report["guardrail_pass"] else "fail"
    return report


# ---------------------------------------------------------------- judge-family split
@dataclass
class FamilyResult:
    """A family's view of one segment: mean penalty over its judges; a major flag from any judge."""

    id: str
    penalty: float
    words: int
    has_major: bool

    @property
    def score(self) -> float:
        return 100.0 * self.penalty / max(1, self.words)


def family_results(per_judge: Sequence[Sequence[MqmResult]]) -> list[FamilyResult]:
    return [
        FamilyResult(
            rs[0].id,
            float(np.mean([r.penalty for r in rs])),
            rs[0].words,
            any(r.has_major for r in rs),
        )
        for rs in zip(*per_judge, strict=True)
    ]


def _delta(sys_res, ctl_res, groups, resamples) -> dict:
    return ratio_bootstrap(sys_res, ctl_res, groups, resamples)


def run_mqm_split(
    sys_items: Sequence[MqmItem],
    ctl_items: Sequence[MqmItem],
    families: dict[str, Sequence[str]] | None = None,
    *,
    overlap: float = jc.DEFAULT_OVERLAP,
    shares: Sequence[float] | None = None,
    calibrated: dict[str, bool] | None = None,
    margin: float = 0.5,
    complete=None,
    resamples: int = 2000,
) -> dict:
    """MQM with the judge load split between families (see `judge_pairwise.run_pairwise_split`).

    Items in `sys_items` and `ctl_items` must share ids and order. The guardrail is the same
    as `run_mqm`: the upper bound of (system - control) <= margin, on the combined result.
    The families are compared on the overlap: the delta CIs must overlap, and the report gives
    Spearman on the system scores, agreement and kappa on the major-error flag.
    """
    families = {f: tuple(js) for f, js in (families or jc.FAMILIES).items()}
    if [i.id for i in sys_items] != [i.id for i in ctl_items]:
        raise ValueError("system and control items must have the same ids in the same order")
    primary, shared = jc.assign_families([i.id for i in sys_items], list(families), overlap, shares)
    fam_sys, fam_ctl, judge_rep, fam_rep = {}, {}, {}, {}
    for f, js in families.items():
        ids = jc.family_ids(primary, shared, f)
        s_sub = [i for i in sys_items if i.id in ids]
        c_sub = [i for i in ctl_items if i.id in ids]
        if not s_sub:
            continue
        s_by = {j: judge_items(j, s_sub, complete=complete) for j in js}
        c_by = {j: judge_items(j, c_sub, complete=complete) for j in js}
        fam_sys[f] = {r.id: r for r in family_results(list(s_by.values()))}
        fam_ctl[f] = {r.id: r for r in family_results(list(c_by.values()))}
        groups = [i.group or i.id for i in s_sub]
        judge_rep[f] = {
            j: {"score": corpus_score(s_by[j]), "control_score": corpus_score(c_by[j]),
                "critical": critical_count(s_by[j]), "major_rate": float(np.mean([r.has_major for r in s_by[j]])),
                "delta": _delta(s_by[j], c_by[j], groups, resamples)}
            for j in js
        }  # fmt: skip
        fs, fc = list(fam_sys[f].values()), list(fam_ctl[f].values())
        fam_rep[f] = {"n": len(s_sub), "n_own": sum(primary[i.id] == f for i in s_sub),
                      "score": corpus_score(fs), "control_score": corpus_score(fc),
                      "delta": _delta(fs, fc, groups, resamples)}  # fmt: skip
    keep = [i for i in sys_items if primary[i.id] in fam_sys]
    cs = [fam_sys[primary[i.id]][i.id] for i in keep]
    cc = [fam_ctl[primary[i.id]][i.id] for i in keep]
    cgroups = [i.group or i.id for i in keep]
    combined = {"score": corpus_score(cs), "control_score": corpus_score(cc),
                "delta": _delta(cs, cc, cgroups, resamples)}  # fmt: skip
    reasons: list[str] = []
    ov = [i.id for i in sys_items if i.id in shared]
    cross: dict = {"n_overlap": len(ov), "overlap_fraction": len(ov) / len(sys_items) if sys_items else 0.0}
    fams = list(fam_sys)
    if len(ov) >= jc.MIN_OVERLAP and len(fams) >= 2:
        a_f, b_f = fams[0], fams[1]
        sa = [fam_sys[a_f][i] for i in ov]
        sb = [fam_sys[b_f][i] for i in ov]
        ca = [fam_ctl[a_f][i] for i in ov]
        cb = [fam_ctl[b_f][i] for i in ov]
        g = [i.group or i.id for i in sys_items if i.id in shared]
        da, db = _delta(sa, ca, g, resamples), _delta(sb, cb, g, resamples)
        flags_a, flags_b = [r.has_major for r in sa], [r.has_major for r in sb]
        cross |= {
            "families": [a_f, b_f],
            "delta": {a_f: da, b_f: db},
            "spearman": jc.spearman([r.score for r in sa], [r.score for r in sb]),
            "major_flag": jc.label_agreement(flags_a, flags_b),
            "kappa_major": jc.cohen_kappa(flags_a, flags_b),
            "disagree": jc.cis_disjoint(da, db),
        }
        if cross["disagree"]:
            reasons.append(
                f"families disagree on the overlap: score delta {a_f} {da['delta']:+.2f} "
                f"[{da['ci_low']:+.2f}, {da['ci_high']:+.2f}] vs {b_f} {db['delta']:+.2f} "
                f"[{db['ci_low']:+.2f}, {db['ci_high']:+.2f}]"
            )
    elif len(families) >= 2:
        cross["disagree"] = None
        reasons.append(f"overlap has {len(ov)} segments, fewer than {jc.MIN_OVERLAP}: families not compared")
    bad = jc.uncalibrated(families, calibrated)
    if bad:
        reasons.append("judges without a passing calibration: " + ", ".join(bad))
    guard = combined["delta"]["upper"] <= margin
    return {
        "n": len(sys_items),
        "mode": "split",
        "overlap": overlap,
        "primary_counts": {f: sum(p == f for p in primary.values()) for f in families},
        "families": families,
        "judges": judge_rep,
        "family": fam_rep,
        "combined": combined,
        "cross_family": cross,
        "guardrail_pass": guard,
        "reasons": reasons,
        "verdict": "incomplete" if reasons else ("pass" if guard else "fail"),
    }
