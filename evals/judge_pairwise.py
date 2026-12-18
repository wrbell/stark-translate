"""Blinded pairwise preference judge.

Each segment is judged twice with the order of the two outputs swapped. The
verdict "tie" is allowed. A segment score is the mean of its two outcomes for
the system (win 1, tie 0.5, loss 0). Win rate = mean segment score (ties split).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from evals import judge_common as jc
from evals import stats

JUDGES = ("hydrogen", "neon")
VERDICTS = ("A", "B", "tie")
GUARDRAIL_LOW = 0.45
CODEX_FRACTION = 0.2

SCHEMA = {
    "type": "object",
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "verdict"],
                "properties": {"id": {"type": "string"}, "verdict": {"type": "string", "enum": list(VERDICTS)}},
            },
        }
    },
}


@dataclass
class PairItem:
    """One segment: `sys` is the candidate output, `ctl` the control output."""

    id: str
    src: str
    sys: str
    ctl: str
    lang_pair: str = "en-es"
    prev: str = ""
    group: str | None = None


def build_prompt(items: Sequence[dict]) -> str:
    langs = {"en-es": ("English", "Spanish"), "es-en": ("Spanish", "English")}
    head = [
        "You compare two translations (A and B) of the same source. Pick the better one.",
        jc.DOMAIN,
        "Judge meaning first (names, negation, numbers, doctrine terms), then fluency for a live caption.",
        'Ignore the order and the length. Answer "tie" only if the two are equally good.',
        'Return JSON {"results": [{"id": ..., "verdict": "A"|"B"|"tie"}]} with exactly one result per id.',
        "Items (JSON lines):",
    ]
    for it in items:
        src_l, tgt_l = langs[it.get("lang_pair", "en-es")]
        head.append(
            json.dumps(
                {
                    "id": it["id"],
                    f"SRC ({src_l})": it["src"],
                    "PREV": it.get("prev", ""),
                    f"A ({tgt_l})": it["a"],
                    f"B ({tgt_l})": it["b"],
                },
                ensure_ascii=False,
            )
        )
    return "\n".join(head)


def make_rows(items: Sequence[PairItem], seed: int = 0) -> list[dict]:
    """Two rows per segment. Order 0 puts the system in A; order 1 puts it in B."""
    rows = []
    for it in items:
        for o in (0, 1):
            a, b = (it.sys, it.ctl) if o == 0 else (it.ctl, it.sys)
            rows.append({"id": f"{it.id}#{o}", "src": it.src, "prev": it.prev, "a": a, "b": b,
                         "lang_pair": it.lang_pair})  # fmt: skip
    return jc.stable_shuffle(rows, seed)  # both orders land in different batches


def _outcome(verdict: str, order: int) -> float:
    """System outcome: 1 win, 0.5 tie, 0 loss."""
    if verdict == "tie":
        return 0.5
    sys_side = "A" if order == 0 else "B"
    return 1.0 if verdict == sys_side else 0.0


def judge_items(model: str, items: Sequence[PairItem], *, batch_size: int = 20, complete=None) -> dict[str, tuple]:
    """Return {segment id: (outcome in order 0, outcome in order 1, first-position verdict count)}."""
    got = jc.call_batches(model, make_rows(items), build_prompt, SCHEMA, batch_size=batch_size, complete=complete)
    out = {}
    for it in items:
        v0, v1 = got[f"{it.id}#0"].get("verdict"), got[f"{it.id}#1"].get("verdict")
        if v0 not in VERDICTS or v1 not in VERDICTS:
            raise jc.MissingIdsError(f"{model}: bad verdict for {it.id}: {v0!r}, {v1!r}")
        out[it.id] = (_outcome(v0, 0), _outcome(v1, 1), (v0, v1))
    return out


def summarize(items: Sequence[PairItem], judged: dict[str, tuple], resamples: int = 2000, seed: int = 0) -> dict:
    """Win rate with CI (cluster bootstrap by group), sign test and position bias."""
    o0 = np.array([judged[i.id][0] for i in items])
    o1 = np.array([judged[i.id][1] for i in items])
    seg = (o0 + o1) / 2
    groups = [i.group or i.id for i in items]
    boot = stats.paired_bootstrap(seg, np.full(len(seg), 0.5), resamples, seed, groups=groups)
    # the guardrail bound: one-sided alpha 0.05 = the 5th percentile (DESIGN); ci_low is the two-sided 2.5th
    low_1s = stats.paired_bootstrap(seg, np.full(len(seg), 0.5), resamples, seed, groups=groups, alpha=0.10).ci_low
    wins, losses = int((seg > 0.5).sum()), int((seg < 0.5).sum())
    verdicts = [judged[i.id][2] for i in items]
    n = len(items)
    # A flip: the two orders prefer different outputs (system in one, control in the other).
    flips = int(((o0 == 1) & (o1 == 0)).sum() + ((o0 == 0) & (o1 == 1)).sum())
    first_a = sum(v[0] == "A" for v in verdicts) + sum(v[1] == "A" for v in verdicts)
    ties = sum(v[0] == "tie" for v in verdicts) + sum(v[1] == "tie" for v in verdicts)
    return {
        "n": n,
        "win_rate": float(seg.mean()),
        "ci_low": boot.ci_low + 0.5,
        "ci_high": boot.ci_high + 0.5,
        "lower_1s": low_1s + 0.5,
        "wins": wins,
        "losses": losses,
        "tied_segments": n - wins - losses,
        "sign_test_p": stats._binom_two_sided(wins, wins + losses),
        "position_bias": {
            "flip_rate": flips / n,
            "a_share": first_a / (2 * n),
            "tie_share": ties / (2 * n),
        },
    }


def direction(s: dict) -> str:
    """'better' if the CI is wholly above 0.5, 'worse' if wholly below, else 'none'."""
    if s["ci_low"] > 0.5:
        return "better"
    if s["ci_high"] < 0.5:
        return "worse"
    return "none"


def codex_sample(items: Sequence[PairItem], fraction: float = CODEX_FRACTION) -> list[PairItem]:
    """Deterministic sample by content hash of the segment id."""
    cut = int(fraction * 2**32)
    return [i for i in items if int(hashlib.sha256(i.id.encode()).hexdigest()[:8], 16) < cut]


def codex_reversal(gemini: Sequence[dict], codex: dict | None) -> bool:
    """True when codex is significantly opposite to both Gemini judges (DESIGN.md 'Bias guard')."""
    if codex is None:
        return False
    d = {direction(s) for s in gemini}
    c = direction(codex)
    return (c == "worse" and d == {"better"}) or (c == "better" and d == {"worse"})


def run_pairwise(
    items: Sequence[PairItem],
    judges: Sequence[str] = JUDGES,
    *,
    codex_fraction: float = CODEX_FRACTION,
    complete=None,
    resamples: int = 2000,
) -> dict:
    per = {j: summarize(items, judge_items(j, items, complete=complete), resamples) for j in judges}
    for s in per.values():
        s["guardrail_pass"] = s["lower_1s"] >= GUARDRAIL_LOW  # one-sided alpha 0.05 (DESIGN)
        s["promotion"] = s["win_rate"] > 0.5
    codex = None
    if codex_fraction > 0:
        sample = codex_sample(items, codex_fraction)
        if sample:
            codex = summarize(sample, judge_items("codex", sample, complete=complete), resamples)
    reversal = codex_reversal(list(per.values()), codex)
    guard = all(s["guardrail_pass"] for s in per.values()) and not reversal
    return {
        "n": len(items),
        "judges": per,
        "codex": codex,
        "codex_reversal": reversal,
        "guardrail_pass": guard,
        "promotion": all(s["promotion"] for s in per.values()),
        "verdict": "pass" if guard else "fail",
    }


# ---------------------------------------------------------------- judge-family split
def _label(seg: float) -> str:
    return "win" if seg > 0.5 else "loss" if seg < 0.5 else "tie"


def _family_judged(per_judge: Sequence[dict]) -> dict[str, tuple]:
    """Mean outcomes over a family's judges. The verdict pair of the first judge is kept for position stats."""
    return {
        i: (
            float(np.mean([j[i][0] for j in per_judge])),
            float(np.mean([j[i][1] for j in per_judge])),
            per_judge[0][i][2],
        )
        for i in per_judge[0]
    }


def _seg(judged: dict, ids: Sequence[str]) -> np.ndarray:
    return np.array([(judged[i][0] + judged[i][1]) / 2 for i in ids])


def run_pairwise_split(
    items: Sequence[PairItem],
    families: dict[str, Sequence[str]] | None = None,
    *,
    overlap: float = jc.DEFAULT_OVERLAP,
    shares: Sequence[float] | None = None,
    calibrated: dict[str, bool] | None = None,
    complete=None,
    resamples: int = 2000,
) -> dict:
    """Split segments between judge families by a stable id hash. Overlap segments go to every family.

    Report: per family and per judge summaries, a combined summary (each segment judged by its
    primary family), and a cross-family comparison on the overlap. Verdict: pass or fail on the
    combined result, or incomplete when a judge is uncalibrated or the families disagree.
    """
    families = {f: tuple(js) for f, js in (families or jc.FAMILIES).items()}
    primary, shared = jc.assign_families([i.id for i in items], list(families), overlap, shares)
    judged: dict[str, dict[str, dict]] = {}  # family -> judge -> judged
    fam_judged: dict[str, dict] = {}
    fam_sum: dict[str, dict] = {}
    judge_sum: dict[str, dict] = {}
    for f, js in families.items():
        ids = jc.family_ids(primary, shared, f)
        sub = [i for i in items if i.id in ids]
        judged[f] = {j: judge_items(j, sub, complete=complete) for j in js} if sub else {}
        if not sub:
            continue
        fam_judged[f] = _family_judged(list(judged[f].values()))
        fam_sum[f] = summarize(sub, fam_judged[f], resamples)
        judge_sum[f] = {j: summarize(sub, judged[f][j], resamples) for j in js}
        fam_sum[f]["position_bias"] = {
            k: float(np.mean([s["position_bias"][k] for s in judge_sum[f].values()]))
            for k in fam_sum[f]["position_bias"]
        }
        fam_sum[f]["n_own"] = sum(primary[i.id] == f for i in sub)
        fam_sum[f]["direction"] = direction(fam_sum[f])
    # combined: each segment is judged by its own family
    comb_judged = {i.id: fam_judged[primary[i.id]][i.id] for i in items if primary[i.id] in fam_judged}
    comb_items = [i for i in items if i.id in comb_judged]
    combined = summarize(comb_items, comb_judged, resamples)
    # cross-family comparison on the overlap
    ov = [i for i in items if i.id in shared]
    cross: dict = {"n_overlap": len(ov), "overlap_fraction": len(ov) / len(items) if items else 0.0}
    reasons: list[str] = []
    if len(ov) >= jc.MIN_OVERLAP and len(fam_judged) >= 2:
        ids = [i.id for i in ov]
        fams = list(fam_judged)
        a_f, b_f = fams[0], fams[1]
        a, b = _seg(fam_judged[a_f], ids), _seg(fam_judged[b_f], ids)
        groups = [i.group or i.id for i in ov]
        d = stats.paired_bootstrap(a, b, resamples, 0, groups=groups)
        sa, sb = summarize(ov, fam_judged[a_f], resamples), summarize(ov, fam_judged[b_f], resamples)
        cross |= {
            "families": [a_f, b_f],
            "win_rate": {a_f: sa, b_f: sb},
            "win_rate_delta": {"delta": d.delta, "ci_low": d.ci_low, "ci_high": d.ci_high},
            **jc.label_agreement([_label(x) for x in a], [_label(x) for x in b]),
            "spearman": jc.spearman(a, b),
            "position_bias": {f: fam_sum[f]["position_bias"] for f in fams[:2]},
            "judge_pairs": {},
        }
        flat = {j: judged[f][j] for f in fams for j in judged[f]}
        names = list(flat)
        for x in range(len(names)):
            for y in range(x + 1, len(names)):
                u, v = _seg(flat[names[x]], ids), _seg(flat[names[y]], ids)
                cross["judge_pairs"][f"{names[x]}|{names[y]}"] = {
                    **jc.label_agreement([_label(p) for p in u], [_label(p) for p in v]),
                    "spearman": jc.spearman(u, v),
                }
        cross["disagree"] = jc.cis_disjoint(sa, sb)
        if cross["disagree"]:
            reasons.append(
                f"families disagree on the overlap: win rate {a_f} {sa['win_rate']:.3f} "
                f"[{sa['ci_low']:.3f}, {sa['ci_high']:.3f}] vs {b_f} {sb['win_rate']:.3f} "
                f"[{sb['ci_low']:.3f}, {sb['ci_high']:.3f}]"
            )
    elif len(families) >= 2:
        cross["disagree"] = None
        reasons.append(f"overlap has {len(ov)} segments, fewer than {jc.MIN_OVERLAP}: families not compared")
    bad = jc.uncalibrated(families, calibrated)
    if bad:
        reasons.append("judges without a passing calibration: " + ", ".join(bad))
    guard = combined["lower_1s"] >= GUARDRAIL_LOW and all(s["direction"] != "worse" for s in fam_sum.values())
    verdict = "incomplete" if reasons else ("pass" if guard else "fail")
    return {
        "n": len(items),
        "mode": "split",
        "overlap": overlap,
        "primary_counts": {f: sum(p == f for p in primary.values()) for f in families},
        "families": families,
        "judges": judge_sum,
        "family": fam_sum,
        "combined": combined,
        "cross_family": cross,
        "guardrail_pass": guard,
        "promotion": combined["win_rate"] > 0.5,
        "reasons": reasons,
        "verdict": verdict,
    }
