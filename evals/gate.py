"""Guardrails and promotion claims of the automatic default gate.

DESIGN.md "Automatic default gate": guardrails are one-sided non-inferiority tests at alpha 0.05 with
no Holm correction; a promotion claim says the candidate is better at something. Metrics without a
margin in DESIGN (chrF++, BLEU, COMET-22, CometKiwi, WER) are report-only: they never fail the gate.
Bounds come from the paired bootstrap, clustered by sermon where the data has a group.
"""

from __future__ import annotations

import re

from evals import stats

ALPHA = 0.05
METRICX_MARGIN = 0.3  # 95 % upper bound of (candidate - control)
XCOMET_MARGIN = 0.01  # 95 % lower bound of (candidate - control) >= -0.01
TERM_MARGIN = 0.02  # lower bound of the term-accuracy delta >= -2 pp
PAIRWISE_MARGIN = 0.45  # lower bound of the judge win rate (ties split)
WER_MARGIN = (
    0.005  # STT: 95 % upper bound of the normalized-WER delta, absolute (0.5 pp); see DESIGN addendum 2026-12-17
)
MQM_MARGIN = 0.5  # upper bound of the severity-weighted score delta
MONITOR_MARGIN = 0.005  # candidate failure rate <= control rate + 0.5 pp
LATENCY_TOL, LATENCY_TOL_MS = 0.05, 100.0  # identity-screen tolerance: max(5 %, 100 ms)
GAIN_MIN = 0.15  # latency or memory gain needed for a promotion claim
SMALL_N = 30
_EPS = 1e-12


def row(name, bound, margin, kind, n=None, note=None):
    """One guardrail: `kind` is "upper" (bound <= margin passes) or "lower" (bound >= margin passes)."""
    ok = bound <= margin + _EPS if kind == "upper" else bound >= margin - _EPS
    if n is not None and n < SMALL_N:
        note = f"n={n}: a small sample gives a wide bound, so the margin is hard to meet" + (
            f"; {note}" if note else ""
        )
    return {"name": name, "bound": bound, "margin": margin, "kind": kind, "n": n, "pass": bool(ok), "note": note}


def holm_claims(results, names):
    """Names whose gain is significant after Holm across `names` (the claimed metrics only)."""
    names = [m for m in names if m in results]
    if not names:
        return []
    adj = stats.holm([results[m]["overall"]["p_value"] for m in names])
    return [m for m, p in zip(names, adj, strict=True) if p < ALPHA and results[m]["overall"]["delta"] > 0]


def required_metrics(tier_cfg, task):
    """Guardrail metrics the tier scores: they must appear in the results."""
    if task not in ("mt", "stt"):  # unknown task: nothing is required
        return []
    if task == "stt":
        return [m for m in tier_cfg.get("stt_metrics", []) if m == "wer"]
    names = tier_cfg.get("require_mt_metrics", tier_cfg.get("mt_metrics", []))  # a re-gate scores fewer
    return [m for m in names if m.startswith("xcomet") or (m.startswith("metricx") and m.endswith("-ref"))]


def _leaves(judge):
    """(name, summary) for each judge summary of a pairwise or MQM report, split or not."""
    rep = (judge or {}).get("report") or {}
    out = []
    for k, v in (rep.get("judges") or {}).items():
        if isinstance(v, dict) and ("win_rate" in v or "delta" in v):
            out.append((k, v))
        elif isinstance(v, dict):
            out += [(j, s) for j, s in v.items() if isinstance(s, dict)]
    comb = rep.get("combined")
    if isinstance(comb, dict) and ("win_rate" in comb or "delta" in comb):
        out.append(("combined", comb))
    return out


def evaluate(results, term_results=None, judge=None, monitors=None, latency=None, budgets=None):
    """Return {"guardrails": [row], "claims": [...], "report_only": [...], "legacy": [reasons]}."""
    rows, claims, legacy, report_only = [], [], [], []
    for m, r in results.items():
        o = r["overall"]
        if m.startswith("metricx") and m.endswith("-qe"):  # reference-free: report-only for clean-source MT
            report_only.append(m)
        elif m.startswith("metricx"):  # delta is improvement-positive, so the candidate - control upper bound is -lower
            rows.append(row(m, -o["lower_1s"], METRICX_MARGIN, "upper"))
        elif m == "wer":  # normalized WER only; raw_wer stays report-only
            rows.append(row(m, -o["lower_1s"], WER_MARGIN, "upper"))
        elif m.startswith("xcomet"):
            rows.append(row(m, o["lower_1s"], -XCOMET_MARGIN, "lower"))
        else:
            report_only.append(m)
    for cls, t in (term_results or {}).items():
        if ":" in cls and t.get("upper_bound_1s") is not None:  # direction row: a significant-loss check only
            note = "direction row: fails only when the upper bound of the loss is below 0"
            rows.append(row(f"term loss check: {cls}", t["upper_bound_1s"], 0.0, "lower", t.get("n"), note))
        elif t.get("lower_bound_1s") is not None:
            rows.append(
                row(f"term accuracy: {cls}", t["lower_bound_1s"], -TERM_MARGIN, "lower", t.get("n") or t.get("n_clips"))
            )
        elif t.get("regression") or (t.get("ci_high") is not None and t["ci_high"] < 0):
            legacy.append(f"term class '{cls}' regressed")
    for name, s in _leaves(judge):
        if "win_rate" in s:
            # one-sided 5 % bound (DESIGN); reports written before it have only the stricter two-sided ci_low
            rows.append(row(f"judge pairwise: {name}", s.get("lower_1s", s["ci_low"]), PAIRWISE_MARGIN, "lower"))
        elif "upper" in (s.get("delta") or {}):
            rows.append(row(f"judge mqm: {name}", s["delta"]["upper"], MQM_MARGIN, "upper"))
    if monitors:
        for k, rate in monitors["system"].items():
            rows.append(row(f"4-bit monitor: {k}", rate, monitors["control"][k] + MONITOR_MARGIN, "upper"))
    gain = []
    if latency:
        for k in ("latency_p95_ms", "peak_mem_mb"):
            sv, cv = latency["system"].get(k), latency["control"].get(k)
            if budgets and sv is not None and budgets.get(k) is not None:
                rows.append(row(k, sv, budgets[k], "upper"))
            if sv is not None and budgets and budgets.get(k) is None:
                report_only.append(f"{k} (no budget set: report only)")
            if sv is not None and cv:
                gain.append((k, (cv - sv) / cv))
    pair = [m for m in results if m.startswith("xcomet") or (m.startswith("metricx") and m.endswith("-ref"))]
    won = holm_claims(results, pair)
    # DESIGN principle 5 ("two metric families must agree; no candidate wins on one metric alone"):
    # both MetricX-ref and XCOMET-XL must show a significant gain, Holm across the pair
    claims.append(
        {
            "name": "gain on MetricX and XCOMET (both significant, Holm across the pair)",
            "holds": len(pair) == 2 and sorted(won) == sorted(pair),
            "detail": won,
        }
    )
    if "wer" in results:  # one-sided significant reduction (alone among STT claims, so no Holm)
        w = results["wer"]["overall"]
        claims.append({"name": "significant WER reduction (one-sided)", "holds": w["lower_1s"] > 0, "detail": []})
    t_won = [c for c, t in (term_results or {}).items() if t.get("improvement")]
    claims.append({"name": "gain on term accuracy", "holds": bool(t_won), "detail": t_won})
    wins = [(n, s) for n, s in _leaves(judge) if "win_rate" in s]
    comb = [(n, s) for n, s in wins if n == "combined"]
    use = comb or wins  # one judge's slice of a split run cannot promote alone
    j_won = [n for n, _ in use] if use and all(s["ci_low"] > 0.5 for _, s in use) else []
    claims.append({"name": "judge pairwise win rate > 0.5 (lower bound)", "holds": bool(j_won), "detail": j_won})
    if latency:
        g_won = [f"{k} {g:.0%}" for k, g in gain if g >= GAIN_MIN]
        sl, cl = latency["system"].get("latency_p95_ms"), latency["control"].get("latency_p95_ms")
        if g_won and sl is not None and cl and sl - cl > max(LATENCY_TOL * cl, LATENCY_TOL_MS):
            g_won = []  # a memory gain does not count when the system is clearly slower
        claims.append({"name": "latency or memory gain >= 15 %", "holds": bool(g_won), "detail": g_won})
    return {"guardrails": rows, "claims": claims, "report_only": report_only, "legacy": legacy}


# ---- 4-bit failure monitors
_STOP = {
    "en": set(
        [
            "the",
            "of",
            "and",
            "to",
            "in",
            "is",
            "that",
            "for",
            "it",
            "with",
            "as",
            "was",
            "on",
            "are",
            "this",
            "be",
            "by",
            "not",
            "from",
            "at",
            "or",
            "have",
            "you",
        ]
    ),
    "es": set(
        [
            "el",
            "la",
            "los",
            "las",
            "de",
            "del",
            "y",
            "que",
            "en",
            "un",
            "una",
            "es",
            "por",
            "con",
            "para",
            "no",
            "se",
            "lo",
            "su",
            "al",
            "como",
            "más",
            "pero",
            "sus",
            "le",
            "ya",
            "o",
            "fue",
        ]
    ),
}


def _words(text):
    return re.findall(r"[^\W\d_]+", text.lower())


def failure_flags(src, hyp, lang_pair):
    """Heuristic 4-bit failure flags for one output: empty, truncated, repeated n-grams, wrong language, overlong.

    Overlong (more than 2x the source + 40 characters) catches a prompt echo or invented text."""
    w = _words(hyp)
    tgt = lang_pair.split("-")[1]
    other = "es" if tgt == "en" else "en"
    n_t, n_o = sum(x in _STOP[tgt] for x in w), sum(x in _STOP[other] for x in w)
    grams = [tuple(w[i : i + 3]) for i in range(len(w) - 2)]
    return {
        "empty": not hyp.strip(),
        "truncated": bool(hyp.strip()) and len(hyp.strip()) < 0.4 * len(src.strip()),
        "repeated": any(grams.count(g) >= 3 for g in set(grams)),
        "wrong_language": n_o >= 3 and n_o > n_t,
        "overlong": len(hyp.strip()) > 2 * len(src.strip()) + 40,
    }


def failure_rates(srcs, sys_hyps, ctl_hyps, lang_pairs):
    """Failure rates of system and control, per monitor, for `evaluate(monitors=...)`."""
    out = {"n": len(srcs)}
    for side, hyps in (("system", sys_hyps), ("control", ctl_hyps)):
        flags = [failure_flags(s, h, p) for s, h, p in zip(srcs, hyps, lang_pairs, strict=True)]
        out[side] = {
            k: sum(f[k] for f in flags) / max(1, len(flags))
            for k in ("empty", "truncated", "repeated", "wrong_language", "overlong")
        }
    return out
