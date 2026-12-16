"""Eval v2 runner.

    python -m evals.run --tier smoke --set data.jsonl --system sys.jsonl \
        --control ctl.jsonl --out out_dir [--task mt|stt] [--device cuda]
        [--term-results terms.json] [--judge-verdict judge.json]

Writes report.json and report.md. The default-gate verdict has three inputs:
  1. no metric is significantly worse than the control (Holm-adjusted p < alpha
     and delta < 0 after direction normalization);
  2. no term class regressed (`--term-results`: {class: {"ci_high": float}} or
     {class: {"regression": bool}}; ci_high < 0 counts as a regression);
  3. the judge verdict (`--judge-verdict`: {"verdict": "pass"|"fail"|...}).
A missing input that the tier requires gives "incomplete", never "pass".
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evals import metrics_mt, metrics_stt, schema, stats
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
            sc = (scorers or {}).get(name) or metrics_mt.build_scorer(name, device)
            vals = sc.score([s.src for s in segs], hyps, [list(s.refs) for s in segs])
            out[name] = (vals, sc.higher_is_better)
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


def gate_verdict(results, tier_cfg, term_results=None, judge=None):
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
    verdict = "fail" if reasons else ("incomplete" if missing else "pass")
    return {"verdict": verdict, "reasons": reasons, "missing_inputs": missing}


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
):
    cfg = tier_cfg or TIERS[tier]
    if cfg.get("max_segments"):
        segs = segs[: cfg["max_segments"]]
    names = cfg["stt_metrics" if task == "stt" else "mt_metrics"]
    ps, pc = schema.pair(segs, sys_out, "system"), schema.pair(segs, ctl_out, "control")
    s = score_all(task, names, ps, device, scorers, normalizer)
    c = score_all(task, names, pc, device, scorers, normalizer)
    results = compare(task, names, segs, s, c, cfg["resamples"])
    return {
        "tier": tier,
        "task": task,
        "n": len(segs),
        "resamples": cfg["resamples"],
        "metrics": results,
        "gate": gate_verdict(results, cfg, term_results, judge),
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
    ap.add_argument("--judge-verdict")
    a = ap.parse_args(argv)
    cfg = dict(TIERS[a.tier])
    if a.tier_config:
        import yaml

        cfg.update(yaml.safe_load(Path(a.tier_config).read_text()))
    load = lambda p: json.loads(Path(p).read_text()) if p else None
    report = run_eval(
        a.task,
        a.tier,
        schema.load_dataset(a.data),
        schema.load_outputs(a.system),
        schema.load_outputs(a.control),
        a.device,
        term_results=load(a.term_results),
        judge=load(a.judge_verdict),
        tier_cfg=cfg,
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_md(report))
    print(f"gate: {report['gate']['verdict']}  ->  {out}")
    return 0 if report["gate"]["verdict"] != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
