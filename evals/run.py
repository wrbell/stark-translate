"""Eval v2 runner.

    python -m evals.run --tier smoke --set data.jsonl --system sys.jsonl \
        --control ctl.jsonl --out out_dir [--task mt|stt] [--device cuda]
        [--term-results terms.json] [--judge-verdict judge.json]
        [--terms-system t_sys.jsonl --terms-control t_ctl.jsonl [--terms-items items.jsonl] [--terms-judge]]

Writes report.json and report.md. The default-gate verdict has three inputs:
  1. no metric is significantly worse than the control (Holm-adjusted p < alpha
     and delta < 0 after direction normalization);
  2. no term class regressed (`--term-results`: {class: {"ci_high": float}} or
     {class: {"regression": bool}}; ci_high < 0 counts as a regression). `--terms-system` and
     `--terms-control` compute this input with `evals.terms` (McNemar per class, Holm);
  3. the judge verdict (`--judge-verdict`: {"verdict": "pass"|"fail"|...}).
A missing input that the tier requires gives "incomplete", never "pass".
A judge verdict counts only when it names its judges (`"judges": [...]`) and every
named judge has a passing latest calibration (`evals/judge_calibration.py`);
otherwise it is a missing input. `--run-judges` runs the tier judge (screen:
pairwise, release: MQM) and fills this slot. By default the judge load is split between the
Gemini family (hydrogen, neon-high) and the terra family (`--judge-split gemini,terra`): each
segment goes to one family by a hash of its id and `--judge-overlap` (0.2) of the segments go to
both. The verdict is `incomplete` when a family is uncalibrated or the families disagree on the
overlap.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evals import judge_calibration, judge_common, judge_mqm, judge_pairwise, metrics_mt, metrics_stt, schema, stats
from evals.tiers import TIERS

ALPHA = 0.05


def _stt_scores(name, segs, hyps, normalizer):
    refs = [s.refs[0] for s in segs]
    norm = normalizer if name == "wer" else None
    return metrics_stt.per_segment_wer(refs, hyps, norm)


def score_all(task, metric_names, pairing, device="cpu", scorers=None, normalizer=None):
    """Return {metric: (values, higher_is_better)}. `scorers` injects fakes in tests."""
    segs, hyps = pairing.segments, pairing.hyps
    out = {}
    for name in metric_names:
        if task == "stt":
            if name == "wer" and normalizer is None:
                normalizer = metrics_stt.get_normalizer(segs[0].lang_pair.split("-")[0])
            out[name] = (_stt_scores(name, segs, hyps, normalizer), False)
        else:
            injected = (scorers or {}).get(name)
            sc = injected or metrics_mt.build_scorer(name, device)
            try:
                vals = sc.score([s.src for s in segs], hyps, [list(s.refs) for s in segs])
            finally:
                if injected is None:
                    sc.close()  # free a 14 GB XL checkpoint before the next metric loads
            out[name] = (vals, sc.higher_is_better)
    return out


TERM_MARGIN = 0.02  # DESIGN guardrail: the lower bound of the term-recall delta must be >= -2 pp


def stt_term_results(segs, ps, pc, resamples, table=None, margin=TERM_MARGIN, seed=0):
    """Glossary-term recall of system and control, per clip, for the STT gate (`gate_verdict` term input).

    Clip recall = hits / reference terms, over the clips whose reference holds a tier2 term (the same clips
    for both systems). Delta = system - control, paired by clip, bootstrap clustered by sermon (like WER).
    Returns {"all": ..., <class>: ...}. `regression` is true when the one-sided 95 % lower bound of the delta
    (`lower_bound_1s`, the DESIGN guardrail: no Holm) is below -`margin`.
    """
    from evals import stats, terms

    table = table or terms.load_table()
    per_class: dict[str, list[tuple[float, float, str | None]]] = defaultdict(list)
    for s, hs, hc in zip(segs, ps.hyps, pc.hyps, strict=True):
        lang = s.lang_pair.split("-")[0]
        a = metrics_stt.clip_term_hits(s.refs[0], hs, lang, table)
        b = metrics_stt.clip_term_hits(s.refs[0], hc, lang, table)
        total = [sum(v[0] for v in a.values()), sum(v[1] for v in a.values()), sum(v[1] for v in b.values())]
        for cls, (exp, hit) in a.items():
            per_class[cls].append((hit / exp, b[cls][1] / exp, s.group))
        if total[0]:
            per_class["all"].append((total[1] / total[0], total[2] / total[0], s.group))
    out = {}
    for cls, rows in sorted(per_class.items()):
        sv, cv = [r[0] for r in rows], [r[1] for r in rows]
        groups = [r[2] for r in rows] if all(r[2] for r in rows) else None
        bs = stats.paired_bootstrap(sv, cv, resamples, seed, groups=groups).as_dict()
        # one-sided non-inferiority at alpha 0.05 = the 5th percentile = the lower end of a 90 % interval
        lower = stats.paired_bootstrap(sv, cv, resamples, seed, groups=groups, alpha=0.10).ci_low
        out[cls] = {
            "n_clips": len(rows),
            "system_recall": sum(sv) / len(sv),
            "control_recall": sum(cv) / len(cv),
            **bs,
            "lower_bound_1s": lower,
            "margin": -margin,
            "regression": bool(lower < -margin),
        }
    return out


def compare(task, metric_names, segs, sys_scores, ctl_scores, resamples, seed=0):
    """Paired bootstrap per metric, overall and per stratum. Deltas are 'improvement positive'."""
    groups = [s.group for s in segs] if all(s.group for s in segs) else None
    results = {}
    for name in metric_names:
        sv, hib = sys_scores[name]
        cv, _ = ctl_scores[name]
        sign = 1.0 if hib else -1.0
        a = [sign * x for x in sv]
        b = [sign * x for x in cv]
        overall = stats.paired_bootstrap(a, b, resamples, seed, groups=groups).as_dict()
        strata = {}
        by = defaultdict(list)
        for i, s in enumerate(segs):
            by[s.stratum].append(i)
        for st, idx in sorted(by.items()):
            g = [groups[i] for i in idx] if groups else None
            strata[st] = stats.paired_bootstrap(
                [a[i] for i in idx], [b[i] for i in idx], resamples, seed, groups=g
            ).as_dict()
            strata[st]["system_mean"] = sum(sv[i] for i in idx) / len(idx)
            strata[st]["control_mean"] = sum(cv[i] for i in idx) / len(idx)
        overall["system_mean"] = sum(sv) / len(sv)
        overall["control_mean"] = sum(cv) / len(cv)
        overall["higher_is_better"] = hib
        results[name] = {"overall": overall, "strata": strata}
    adj = stats.holm([results[m]["overall"]["p_value"] for m in metric_names])
    for m, p in zip(metric_names, adj, strict=True):
        results[m]["overall"]["p_holm"] = p
    return results


def gate_verdict(results, tier_cfg, term_results=None, judge=None, calibration_path=None):
    reasons, missing = [], []
    for m, r in results.items():
        o = r["overall"]
        if o["delta"] < 0 and o["p_holm"] < ALPHA:
            reasons.append(f"{m} significantly worse (delta {o['delta']:.4f}, p_holm {o['p_holm']:.3g})")
    if term_results is None:
        if tier_cfg["require_term_suite"]:
            missing.append("term_suite")
    else:
        for cls, t in term_results.items():
            if t.get("regression") or (t.get("ci_high") is not None and t["ci_high"] < 0):
                reasons.append(f"term class '{cls}' regressed")
    if judge is None:
        if tier_cfg["require_judge"]:
            missing.append("judge")
    elif str(judge.get("verdict", "")).lower() == "fail":
        reasons.append("judge verdict fail")
    elif str(judge.get("verdict", "")).lower() == "incomplete":
        missing.append("judge (incomplete: " + "; ".join(judge.get("report", {}).get("reasons", [])) + ")")
    elif not [j for j in judge.get("judges", []) if j not in ("codex", "claude")]:
        # No human gate exists, so a verdict must name the calibrated LLM judges that made it.
        missing.append("judge (verdict names no judge)")
    elif problems := judge_calibration.check_judges(
        judge.get("judges", []), calibration_path or judge_calibration.DEFAULT_PATH
    ):
        missing.append("judge (not calibrated: " + "; ".join(problems) + ")")
    verdict = "fail" if reasons else ("incomplete" if missing else "pass")
    return {"verdict": verdict, "reasons": reasons, "missing_inputs": missing}


def _judge_sample(segs, ps, pc, n):
    """Evenly spaced sample of n segments, each with the previous segment as context."""
    idx = list(range(len(segs)))
    if n and len(idx) > n:
        idx = [idx[int(i * len(idx) / n)] for i in range(n)]
    rows = []
    for i in idx:
        s = segs[i]
        prev = segs[i - 1].src if i and segs[i - 1].group == s.group else ""
        rows.append((s, prev, ps.hyps[i], pc.hyps[i]))
    return rows


# neon Medium failed calibration (2026-12-16); neon High passed. See docs/evaluation/eval_v2/judge_calibration_20261216.md.
GATE_JUDGES = ("hydrogen", "neon-high")


# Families that share the judge load by default (terra passed calibration 2026-12-16, see
# docs/evaluation/eval_v2/judge_split_terra_20261216.md). `--judge-split none` gives the older
# setup: the two Gemini judges on all segments plus the codex sample.
DEFAULT_SPLIT: list[str] = ["gemini", "terra"]


def _split_families(split):
    """Map family names (for example ["gemini", "terra"]) to their judges."""
    unknown = [f for f in split if f not in judge_common.FAMILIES]
    if unknown:
        raise ValueError(f"unknown judge family {unknown}; known: {sorted(judge_common.FAMILIES)}")
    return {f: judge_common.FAMILIES[f] for f in split}


def run_judges(
    tier_cfg,
    segs,
    ps,
    pc,
    complete=None,
    judges=GATE_JUDGES,
    split=None,
    overlap=judge_common.DEFAULT_OVERLAP,
    calibration_path=None,
):
    """Run the tier judge. Return the dict that fills the judge slot of the gate.

    With `split` (family names) each segment goes to one family by a hash of its id, and `overlap`
    of the segments go to every family (see `judge_pairwise.run_pairwise_split`).
    """
    mode = tier_cfg.get("judge_mode")
    if not mode:
        return None
    rows = _judge_sample(segs, ps, pc, tier_cfg.get("judge_n") or 0)
    if split:
        fams = _split_families(split)
        names = [j for js in fams.values() for j in js]
        cal_path = calibration_path or judge_calibration.DEFAULT_PATH
        calibrated = {j: not judge_calibration.check_judges([j], cal_path) for j in names}
        kw = {"overlap": overlap, "calibrated": calibrated, "complete": complete}
        if mode == "pairwise":
            items = [judge_pairwise.PairItem(s.id, s.src, h, c, s.lang_pair, prev, s.group) for s, prev, h, c in rows]
            rep = judge_pairwise.run_pairwise_split(items, fams, **kw)
        elif mode == "mqm":
            mk = lambda pick: [
                judge_mqm.MqmItem(s.id, s.src, pick(h, c), s.lang_pair, prev, s.refs, s.group) for s, prev, h, c in rows
            ]
            rep = judge_mqm.run_mqm_split(mk(lambda h, c: h), mk(lambda h, c: c), fams, **kw)
        else:
            raise ValueError(f"unknown judge_mode {mode!r}")
        return {"verdict": rep["verdict"], "judges": names, "mode": mode, "split": list(fams), "report": rep}
    if mode == "pairwise":
        items = [judge_pairwise.PairItem(s.id, s.src, h, c, s.lang_pair, prev, s.group) for s, prev, h, c in rows]
        rep = judge_pairwise.run_pairwise(items, judges, complete=complete)
    elif mode == "mqm":
        mk = lambda pick: [
            judge_mqm.MqmItem(s.id, s.src, pick(h, c), s.lang_pair, prev, s.refs, s.group) for s, prev, h, c in rows
        ]
        rep = judge_mqm.run_mqm(mk(lambda h, c: h), mk(lambda h, c: c), judges, complete=complete)
    else:
        raise ValueError(f"unknown judge_mode {mode!r}")
    return {"verdict": rep["verdict"], "judges": list(judges), "mode": mode, "report": rep}


def render_md(report):
    lines = [
        f"# Eval v2 report ({report['tier']}, {report['task']})",
        "",
        f"n = {report['n']}, resamples = {report['resamples']}",
        "",
    ]
    lines += ["| metric | system | control | delta (+ is better) | 95% CI | p_holm |", "|---|---|---|---|---|---|"]
    for m, r in report["metrics"].items():
        o = r["overall"]
        lines.append(
            f"| {m} | {o['system_mean']:.4f} | {o['control_mean']:.4f} | {o['delta']:+.4f} "
            f"| [{o['ci_low']:+.4f}, {o['ci_high']:+.4f}] | {o['p_holm']:.3g} |"
        )
    lines += ["", "## Per stratum (delta, 95% CI)", ""]
    for m, r in report["metrics"].items():
        lines.append(
            f"- {m}: "
            + "; ".join(
                f"{st} {v['delta']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]" for st, v in r["strata"].items()
            )
        )
    if report.get("stt_terms"):
        lines += ["", "## Glossary-term recall (clips whose reference has a term; delta = system - control)", ""]
        lines += [
            "| class | clips | system | control | delta | 95% CI | lower bound (1-sided) | guardrail (>= -2 pp) |"
        ]
        lines += ["|---|---|---|---|---|---|---|---|"]
        for c, t in report["stt_terms"].items():
            lines.append(
                f"| {c} | {t['n_clips']} | {t['system_recall']:.4f} | {t['control_recall']:.4f} | {t['delta']:+.4f} "
                f"| [{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] | {t['lower_bound_1s']:+.4f} | {'FAIL' if t['regression'] else 'ok'} |"
            )
    g = report["gate"]
    lines += ["", f"## Default gate: {g['verdict']}", ""]
    lines += [f"- {x}" for x in g["reasons"]] + [f"- missing input: {x}" for x in g["missing_inputs"]]
    return "\n".join(lines) + "\n"


def run_eval(
    task,
    tier,
    segs,
    sys_out,
    ctl_out,
    device="cpu",
    scorers=None,
    normalizer=None,
    term_results=None,
    judge=None,
    tier_cfg=None,
    do_judges=False,
    judge_complete=None,
    calibration_path=None,
    judges=GATE_JUDGES,
    split=None,
    overlap=judge_common.DEFAULT_OVERLAP,
):
    cfg = tier_cfg or TIERS[tier]
    if cfg.get("max_segments"):
        segs = segs[: cfg["max_segments"]]
    names = cfg["stt_metrics" if task == "stt" else "mt_metrics"]
    ps, pc = schema.pair(segs, sys_out, "system"), schema.pair(segs, ctl_out, "control")
    stt_terms = None
    if task == "stt" and term_results is None:
        stt_terms = stt_term_results(segs, ps, pc, cfg["resamples"]) or None
        term_results = stt_terms
    s = score_all(task, names, ps, device, scorers, normalizer)
    c = score_all(task, names, pc, device, scorers, normalizer)
    results = compare(task, names, segs, s, c, cfg["resamples"])
    if judge is None and do_judges and task == "mt":
        judge = run_judges(cfg, segs, ps, pc, judge_complete, judges, split, overlap, calibration_path)
    return {
        "tier": tier,
        "task": task,
        "n": len(segs),
        "resamples": cfg["resamples"],
        "metrics": results,
        "gate": gate_verdict(results, cfg, term_results, judge, calibration_path),
        "judge": judge,
        **({"stt_terms": stt_terms} if stt_terms else {}),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=sorted(TIERS), required=True)
    ap.add_argument("--task", choices=["mt", "stt"], default="mt")
    ap.add_argument("--set", dest="data", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tier-config", help="YAML file that overrides the tier keys")
    ap.add_argument("--term-results")
    ap.add_argument("--terms-system", help="term-suite outputs of the system (JSONL id, hyp)")
    ap.add_argument("--terms-control", help="term-suite outputs of the control (JSONL id, hyp)")
    ap.add_argument(
        "--term-subset",
        choices=("smoke", "full"),
        help="term items to score; default from the tier (use smoke when only the smoke subset was generated)",
    )
    ap.add_argument("--terms-items", help="term items JSONL (default: $STARK_EVAL_DATA/terms/terms.jsonl)")
    ap.add_argument("--terms-judge", action="store_true", help="let hydrogen judge unsure term items")
    ap.add_argument("--judge-verdict")
    ap.add_argument("--run-judges", action="store_true", help="run the tier judge (screen: pairwise, release: MQM)")
    ap.add_argument(
        "--judges", nargs="+", default=list(GATE_JUDGES), help="judge aliases for --run-judges when the split is off"
    )
    ap.add_argument("--judge-split", help="comma list of judge families, for example gemini,terra; 'none' turns it off")
    ap.add_argument("--judge-overlap", type=float, default=judge_common.DEFAULT_OVERLAP,
                    help="fraction of segments that every family judges")  # fmt: skip
    ap.add_argument("--judge-n", type=int, help="segments for the judge (default: tier setting)")
    a = ap.parse_args(argv)
    cfg = dict(TIERS[a.tier])
    split = DEFAULT_SPLIT if a.judge_split is None else [f for f in a.judge_split.split(",") if f and f != "none"]
    if a.tier_config:
        import yaml

        cfg.update(yaml.safe_load(Path(a.tier_config).read_text()))
    if a.judge_n is not None:
        cfg["judge_n"] = a.judge_n
    load = lambda p: json.loads(Path(p).read_text()) if p else None
    term_results, term_report = load(a.term_results), None
    if a.terms_system or a.terms_control:
        if not (a.terms_system and a.terms_control):
            ap.error("--terms-system and --terms-control go together")
        from evals import terms

        term_report = terms.run_terms(
            a.terms_items,
            a.terms_system,
            a.terms_control,
            a.term_subset or cfg.get("term_subset", "full"),
            terms.hydrogen_judge() if a.terms_judge else None,
            exclude_splits=() if a.tier == "release" else ("test",),  # screens never score test items
        )
        term_results = term_report["gate"]
    report = run_eval(
        a.task,
        a.tier,
        schema.load_dataset(a.data),
        schema.load_outputs(a.system),
        schema.load_outputs(a.control),
        a.device,
        term_results=term_results,
        judge=load(a.judge_verdict),
        tier_cfg=cfg,
        do_judges=a.run_judges,
        judges=tuple(a.judges),
        split=split,
        overlap=a.judge_overlap,
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if term_report is not None:
        report["terms"] = term_report
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_md(report))
    print(f"gate: {report['gate']['verdict']}  ->  {out}")
    return 0 if report["gate"]["verdict"] != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
