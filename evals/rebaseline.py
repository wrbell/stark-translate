"""Eval v2 re-baseline: score many arms against one control and build the report data.

    python -m evals.rebaseline score  --root RUNS --control ARM [--device cuda]
    python -m evals.rebaseline report --root RUNS --control ARM --out data.json
    python -m evals.rebaseline judge  --root RUNS --arm A --control B --set sermon_en_es --out j.json
    python -m evals.rebaseline regate --root RUNS --arm A --control B --set sermon_en_es --out gate.json \
        [--judge-verdict j.json]   # re-gate from cached scores: no model loads, no judge calls

`RUNS/<arm>/` holds the files of `evals.gen_mt`. Per-segment scores are cached in
`RUNS/scores/<arm>__<set>.json`, so the control and each model are scored once.
The comparison code is `evals.run.compare` (paired, sermon-clustered bootstrap, Holm
across metrics), the same as `python -m evals.run --tier screen`. Metrics that need a
gated model (XCOMET-XL, CometKiwi) are left out and the report says so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from evals import run, schema, stats, terms, test_ledger, tiers
from evals.tiers import TIERS

METRICS = ["chrf", "bleu", "comet22", "xcomet-xl", "metricx-xl-ref", "metricx-xl-qe"]
SETS = {"sermon_en_es": "mt_sermon_en_es", "scripture": "mt_scripture", "sermon_es_en": "mt_sermon_es_en"}
RESAMPLES = TIERS["screen"]["resamples"]


def dev_file(set_name):
    """Dev file of a set: `dev.jsonl`, or the one named in $STARK_MT_DEV_FILES ("sermon_en_es=dev_v2.jsonl,...")."""
    for pair in filter(None, os.environ.get("STARK_MT_DEV_FILES", "").split(",")):
        name, sep, fname = pair.partition("=")
        if not (sep and name and fname):
            raise ValueError(f"STARK_MT_DEV_FILES: expected name=file, got {pair!r}")
        if name == set_name:
            return fname
    return "dev.jsonl"


def data_path(set_name, eval_root=None):
    root = Path(eval_root or os.environ.get("STARK_EVAL_DATA", "/mnt/e/data/eval_v2"))
    return root / SETS[set_name] / dev_file(set_name)


def list_arms(root):
    """Arm folders with a meta.json. A folder renamed <arm>.void_<reason> (a harness defect) is not an arm."""
    return sorted(p.name for p in Path(root).iterdir() if (p / "meta.json").exists() and ".void" not in p.name)


def _sha(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def score_binding(segs, hyps):
    """Hashes of what a score list was computed on: hypotheses and ids in segment order, and source plus references."""
    return {
        "hyps_sha256": _sha(list(hyps)),
        "ids_sha256": _sha([x.id for x in segs]),
        "inputs_sha256": _sha([[x.src, list(x.refs)] for x in segs]),
    }


def score_state(root, arm, s, metric, binding):
    """bound, mismatch, or unbound (a legacy file with no binding) for one cached metric against `binding`."""
    saved = json.loads((Path(root) / "scores" / f"{arm}__{s}.json").read_text())[metric].get("binding")
    return "unbound" if not saved else "bound" if saved == binding else "mismatch"


def score_arms(root, control, device="cuda", build=None, eval_root=None, metrics=METRICS):
    """Score every arm on every set it has. The metric loop is outermost: one model in memory at a time."""
    from evals import metrics_mt

    build = build or metrics_mt.build_scorer
    root = Path(root)
    (root / "scores").mkdir(exist_ok=True)
    arms = [control] + [a for a in list_arms(root) if a != control]
    jobs = []
    for arm in arms:
        for s in SETS:
            if (root / arm / f"{s}.jsonl").exists():
                jobs.append((arm, s))
    store = {}
    for arm, s in jobs:
        f = root / "scores" / f"{arm}__{s}.json"
        store[(arm, s)] = json.loads(f.read_text()) if f.exists() else {}
    for m in metrics:
        scorer = None
        for arm, s in jobs:
            if m in store[(arm, s)]:
                continue
            segs = schema.load_dataset(data_path(s, eval_root))
            outs = schema.load_outputs(root / arm / f"{s}.jsonl")
            p = schema.pair(segs, outs, arm)
            scorer = scorer or build(m, device)
            vals = scorer.score([x.src for x in p.segments], p.hyps, [list(x.refs) for x in p.segments])
            entry = {
                "values": [float(v) for v in vals],
                "higher_is_better": bool(scorer.higher_is_better),
                "binding": score_binding(p.segments, p.hyps),
            }
            per_ref = getattr(scorer, "last_ref_scores", None)
            if per_ref is not None:  # lets a later re-gate recompute mean or best without a GPU
                entry["ref_scores"] = [[float(x) for x in r] for r in per_ref]
                entry["ref_agg"] = getattr(scorer, "ref_agg", "mean")
            store[(arm, s)][m] = entry
            (root / "scores" / f"{arm}__{s}.json").write_text(json.dumps(store[(arm, s)]))
            print(f"scored {m} {arm} {s}", flush=True)
        if scorer is not None and hasattr(scorer, "close"):
            scorer.close()  # free the model before the next metric loads
        del scorer
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
    return store


def load_scores(root, arm, s):
    f = Path(root) / "scores" / f"{arm}__{s}.json"
    d = json.loads(f.read_text())
    return {m: (v["values"], v["higher_is_better"]) for m, v in d.items()}


def load_merged(roots, arm, s):
    """Scores of one arm merged over `roots` (later roots win per metric) and {metric: root it came from}."""
    merged, src = {}, {}
    for r in roots:
        f = Path(r) / "scores" / f"{arm}__{s}.json"
        if f.exists():
            for m, v in load_scores(r, arm, s).items():
                merged[m], src[m] = v, str(r)
    if not merged:
        raise FileNotFoundError(f"no score file for {arm}__{s} under {[str(r) for r in roots]}")
    return merged, src


def load_term_results(path):
    """Per-class term results from a report.json, or a terms json, written by evals.run / evals.terms."""
    d = json.loads(Path(path).read_text())
    d = d.get("terms", d) if isinstance(d.get("terms"), dict) else d
    lem = d.get("lemmatizer")
    if lem is not None and not str(lem).startswith("spacy"):  # a stemmer report is not a gate input (#279)
        raise SystemExit(f"{path} was scored with the {lem} lemmatizer; re-score it with spaCy (stark-eval venv)")
    return d.get("gate", d)


def reaggregate(entry, mode):
    """Recompute one saved metric entry with `mean` or `best`. None when the file has no per-reference scores."""
    if "ref_scores" not in entry:
        return None
    from evals.metrics_mt import aggregate_refs

    hib = entry["higher_is_better"]
    return {**entry, "values": aggregate_refs(entry["ref_scores"], mode, hib), "ref_agg": mode}


def mean_ci(values, groups, resamples=RESAMPLES):
    """Mean with a 95% cluster-bootstrap CI."""
    r = stats.paired_bootstrap(values, [0.0] * len(values), resamples, 0, groups=groups)
    return {"mean": r.delta, "ci_low": r.ci_low, "ci_high": r.ci_high}


def pilot_stats(delta_sd, n, n_groups, ci_low, ci_high):
    """Minimum detectable effect from the plain formula and from the clustered CI width."""
    se_cluster = (ci_high - ci_low) / (2 * 1.96)
    z = stats._NORM.inv_cdf(0.975) + stats._NORM.inv_cdf(0.8)
    return {
        "delta_sd": delta_sd,
        "n": n,
        "n_groups": n_groups,
        "mde_iid": stats.min_detectable_effect(delta_sd, n),
        "mde_clustered": z * se_cluster,
        "design_effect": (se_cluster / (delta_sd / math.sqrt(n))) ** 2 if delta_sd > 0 else None,
    }


def term_accuracy(items, hyps_path, judge=None):
    hy = terms.load_hyps(hyps_path)
    items = [it for it in items if it["id"] in hy]
    res = terms.score_terms(items, hy, judge)
    return items, res, terms.accuracy_report(items, res)


def build_report(root, control, resamples=RESAMPLES, eval_root=None):
    root = Path(root)
    out = {"control": control, "resamples": resamples, "arms": {}, "sets": list(SETS)}
    for arm in list_arms(root):
        meta = json.loads((root / arm / "meta.json").read_text())
        entry = {"meta": meta, "sets": {}}
        for s in SETS:
            if not (root / "scores" / f"{arm}__{s}.json").exists():
                continue
            segs = schema.load_dataset(data_path(s, eval_root))
            groups = [x.group for x in segs] if all(x.group for x in segs) else None
            sc = load_scores(root, arm, s)
            names = [m for m in METRICS if m in sc]
            absolute = {m: mean_ci(sc[m][0], groups, resamples) for m in names}
            res = {"absolute": absolute}
            if arm != control and (root / "scores" / f"{control}__{s}.json").exists():
                cc = load_scores(root, control, s)
                res["vs_control"] = run.compare("mt", names, segs, sc, cc, resamples)
                if "metricx-xl-ref" in names:
                    d = [a - b for a, b in zip(sc["metricx-xl-ref"][0], cc["metricx-xl-ref"][0], strict=True)]
                    sd = float(np.std(d, ddof=1))
                    o = res["vs_control"]["metricx-xl-ref"]["overall"]
                    res["pilot"] = pilot_stats(sd, len(d), o["n_groups"], o["ci_low"], o["ci_high"])
            entry["sets"][s] = res
        out["arms"][arm] = entry
    return out


def term_tables(root, control, items_path=None, judge=None):
    """Term accuracy per arm (smoke subset, and the full set where generated) and McNemar vs control."""
    root = Path(root)
    items_all = terms.load_items(Path(items_path) if items_path else None, "full")
    items_all = [it for it in items_all if it.get("split") != "test"]
    out = {}
    for kind, fname in (("smoke", "terms_smoke.jsonl"), ("full", "terms_full.jsonl")):
        ctl_path = root / control / fname
        ctl = term_accuracy(items_all, ctl_path, judge)[:2] if ctl_path.exists() else None
        out[kind] = {}
        for arm in list_arms(root):
            f = root / arm / fname
            if not f.exists():
                continue
            items, res, rep = term_accuracy(items_all, f, judge)
            row = {"report": rep}
            if ctl and arm != control:
                ids = {it["id"] for it in items}
                ci = [(it, r) for it, r in zip(*ctl, strict=True) if it["id"] in ids]
                row["vs_control"] = terms.compare_systems([x for x, _ in ci], res, [r for _, r in ci])
            row["failed_ids"] = [r["id"] for r in res if not r["pass"]]
            row["pass_by_id"] = {it["id"]: r["pass"] for it, r in zip(items, res, strict=True)}
            out[kind][arm] = row
    return out


SHOW = [
    ("chrf", "chrF++"),
    ("comet22", "COMET-22"),
    ("xcomet-xl", "XCOMET-XL"),
    ("metricx-xl-ref", "MetricX ref (lower better)"),
    ("metricx-xl-qe", "MetricX QE (lower better)"),
]


def _ci(v, d=2):
    return f"{v['mean']:.{d}f} [{v['ci_low']:.{d}f}, {v['ci_high']:.{d}f}]"


def render_tables(rep, set_name, order=None):
    """Markdown: absolute means with CI, then paired deltas (improvement is positive) with Holm p."""
    arms = order or list(rep["arms"])
    ctl = rep["control"]
    lines = [
        f"Absolute scores, set `{set_name}`, mean and 95% sermon-cluster CI.",
        "",
        "| arm | " + " | ".join(n for _, n in SHOW) + " |",
        "|---|" + "---|" * len(SHOW),
    ]
    for a in arms:
        s = rep["arms"][a]["sets"].get(set_name)
        if s:
            lines.append(
                f"| {a}{' (control)' if a == ctl else ''} | "
                + " | ".join(_ci(s["absolute"][m]) if m in s["absolute"] else "-" for m, _ in SHOW)
                + " |"
            )
    lines += [
        "",
        f"Delta against the control `{ctl}` (positive = better than control), 95% CI, Holm p.",
        "",
        "| arm | " + " | ".join(n.split(" (")[0] for _, n in SHOW) + " |",
        "|---|" + "---|" * len(SHOW),
    ]
    for a in arms:
        s = rep["arms"][a]["sets"].get(set_name)
        if not s or "vs_control" not in s:
            continue
        cells = []
        for m, _ in SHOW:
            o = s["vs_control"][m]["overall"]
            cells.append(f"{o['delta']:+.2f} [{o['ci_low']:+.2f}, {o['ci_high']:+.2f}] p={o['p_holm']:.2g}")
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def pair_table(root, ref, arms, set_name, resamples=RESAMPLES, eval_root=None):
    """Markdown: paired deltas of `arms` against `ref` on one set (same format as `render_tables`)."""
    segs = schema.load_dataset(data_path(set_name, eval_root))
    groups_ok = all(x.group for x in segs)
    rc = load_scores(root, ref, set_name)
    rows = []
    for a in arms:
        sc = load_scores(root, a, set_name)
        names = [m for m, _ in SHOW]
        res = run.compare("mt", names, segs, sc, rc, resamples) if groups_ok else None
        cells = []
        for m in names:
            o = res[m]["overall"]
            cells.append(f"{o['delta']:+.2f} [{o['ci_low']:+.2f}, {o['ci_high']:+.2f}] p={o['p_holm']:.2g}")
        rows.append(f"| {a} | " + " | ".join(cells) + " |")
    head = [
        "| arm vs " + ref + " | " + " | ".join(n.split(" (")[0] for _, n in SHOW) + " |",
        "|---|" + "---|" * len(SHOW),
    ]
    return "\n".join(head + rows) + "\n"


def judge_binding(arm, control, set_name, set_file):
    """The pair and dataset a judge verdict belongs to. `set_sha256` hashes the dataset file bytes."""
    import hashlib

    sha = hashlib.sha256(Path(set_file).read_bytes()).hexdigest()
    return {"arm": arm, "control": control, "set": set_name, "set_sha256": sha}


def output_hashes(root, arms, set_name):
    """sha256 of each arm's output file: a verdict is stale once either output is regenerated."""
    import hashlib

    return {arm: hashlib.sha256((Path(root) / arm / f"{set_name}.jsonl").read_bytes()).hexdigest() for arm in arms}


def load_judge_verdict(path, segs, expect=None):
    """Read a saved judge slot: a bare slot or a full report (its `judge` key).

    Return an "incomplete" slot, with the reason, when the slot is missing, has no judged segment ids
    (a file from before ids were saved) or judged segments that are not in the set being gated. With
    `expect` (a `judge_binding`), the full report must carry the same `judge_binding`: a verdict from
    another pair, or from a subset file such as dev.jsonl gated on dev_v2.jsonl, is incomplete.
    """
    raw = json.loads(Path(path).read_text())
    slot = raw
    if isinstance(slot, dict) and "judge" in slot and "verdict" not in slot:
        slot = slot["judge"]
    if expect is not None:
        got = raw.get("judge_binding") if isinstance(raw, dict) else None
        if got != expect:
            reason = f"{path} was judged for {got}, not {expect}; re-run the judge for this pair and set"
            return {"verdict": "incomplete", "judges": [], "report": {"reasons": [reason]}}

    def bad(reason):
        return {"verdict": "incomplete", "judges": [], "report": {"reasons": [reason]}}

    if not isinstance(slot, dict):
        return bad(f"{path} holds no judge verdict")
    ids = slot.get("ids")
    if not ids:
        return bad(f"{path} lists no judged segment ids; re-run the judge")
    extra = sorted(set(ids) - {s.id for s in segs})
    if extra:
        return bad(f"{len(extra)} judged segments are not in the gated set (first: {extra[0]}); judged another set")
    return slot


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("score", "report", "judge", "regate", "render", "pairs"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True)
        p.add_argument("--control", required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--out")
        if name == "score":
            p.add_argument("--ref-agg", choices=["mean", "best"], default="mean", help="multi-reference aggregation")
            p.add_argument("--metrics", nargs="+", default=METRICS)
        p.add_argument("--terms-judge", action="store_true", help="hydrogen decides unsure term items")
        if name in ("score", "judge", "regate", "report", "pairs"):
            p.add_argument(
                "--release", action="store_true", help="allow a test set; the run is logged in the test ledger"
            )
        if name == "pairs":
            p.add_argument("--ref", required=True)
            p.add_argument("--arms", nargs="+", required=True)
            p.add_argument("--set", default="sermon_en_es", choices=list(SETS))
        if name == "regate":
            p.add_argument("--judge-verdict", help="saved judge slot (JSON) to gate with")
            p.add_argument("--scores-root", action="append", help="repeatable; later roots win per metric")
            p.add_argument("--terms-report", help="report.json or terms json of this arm vs this control")
            p.add_argument("--terms-items", help="term items JSONL the report scored (default: the data dir's)")
            p.add_argument("--terms-system", help="term outputs of this arm (JSONL) the report scored")
            p.add_argument("--terms-control", help="term outputs of the control (JSONL) the report scored")
        if name in ("judge", "regate"):
            p.add_argument("--set-file", help="dataset JSONL (default: data_path of --set)")
            p.add_argument("--arm", required=True)
            p.add_argument("--set", default="sermon_en_es", choices=list(SETS))
            p.add_argument("--judge-n", type=int, default=200)
            p.add_argument("--hw-tier", choices=sorted(tiers.TIER_BUDGETS), default=tiers.DEFAULT_HW_TIER)
    a = ap.parse_args(argv)
    if a.cmd in ("score", "judge", "regate", "report", "pairs"):
        if a.cmd in ("score", "report"):
            sets, who = [data_path(s) for s in SETS], a.root
        elif a.cmd == "pairs":
            sets, who = [data_path(a.set)], a.root
        else:
            sets, who = [getattr(a, "set_file", None) or data_path(a.set)], a.arm
        test_ledger.enforce(sets, release=a.release, tier=f"rebaseline {a.cmd}", system=who, flag="--release")
    if a.cmd == "score":
        from evals import metrics_mt

        build = lambda m, device: metrics_mt.build_scorer(m, device, ref_agg=a.ref_agg)
        score_arms(a.root, a.control, a.device, build=build, metrics=a.metrics)
    elif a.cmd == "pairs":
        print(pair_table(a.root, a.ref, a.arms, a.set))
    elif a.cmd == "render":
        rep = json.loads(Path(a.out).read_text())
        for st in SETS:
            print(f"### {st}\n\n" + render_tables(rep, st))
    elif a.cmd == "report":
        rep = build_report(a.root, a.control)
        rep["terms"] = term_tables(a.root, a.control, judge=terms.hydrogen_judge() if a.terms_judge else None)
        Path(a.out).write_text(json.dumps(rep, indent=1))
    else:
        set_file = getattr(a, "set_file", None) or data_path(a.set)
        segs = schema.load_dataset(set_file)
        binding = judge_binding(a.arm, a.control, a.set, set_file)
        binding["outputs_sha256"] = output_hashes(a.root, (a.arm, a.control), a.set)
        root = Path(a.root)
        so = schema.load_outputs(root / a.arm / f"{a.set}.jsonl")
        co = schema.load_outputs(root / a.control / f"{a.set}.jsonl")
        roots = [Path(r) for r in (getattr(a, "scores_root", None) or [])] or [root]
        merged = {arm: load_merged(roots, arm, a.set) for arm in (a.arm, a.control)}
        cached = {arm: m[0] for arm, m in merged.items()}
        present, state, extra_missing = [], {a.arm: {}, a.control: {}}, []
        for m in cached[a.arm]:
            if m not in cached[a.control]:
                continue  # gate on what both arms have
            for arm, o in ((a.arm, so), (a.control, co)):
                bind = score_binding(segs, [o[x.id] for x in segs])
                state[arm][m] = score_state(merged[arm][1][m], arm, a.set, m, bind)
            if "mismatch" in (state[a.arm][m], state[a.control][m]):
                extra_missing.append(f"metric {m} (cached scores do not match the current outputs)")
            elif "unbound" in (state[a.arm][m], state[a.control][m]):
                extra_missing.append(f"metric {m} (cached scores carry no binding; re-score to bind them)")
            else:
                present.append(m)
        base = TIERS["screen"]
        # --judge-n sets how many segments the run judges; the gate keeps the screen tier's need
        cfg = dict(
            base,
            judge_n_run=a.judge_n,
            mt_metrics=present,
            require_mt_metrics=base["mt_metrics"],
            extra_missing=extra_missing,
        )
        # A saved term report counts only when bound to the item and hypothesis files it was scored on, so
        # --terms-items/--terms-system/--terms-control give the hashes. Without them the term suite is incomplete.
        scorers = {
            m: _ScoreLookup({k: v[m] for k, v in cached.items()}, segs, {a.arm: so, a.control: co}) for m in present
        }
        tr = load_term_results(a.terms_report) if getattr(a, "terms_report", None) else None
        saved = load_judge_verdict(a.judge_verdict, segs, binding) if getattr(a, "judge_verdict", None) else None
        rep = run.run_eval(
            "mt",
            "screen",
            segs,
            so,
            co,
            "cpu",
            scorers=scorers,
            tier_cfg=cfg,
            do_judges=a.cmd == "judge",
            judge=saved,
            term_results=tr,
            term_items_sha=run.term_items_hash(
                getattr(a, "terms_items", None), cfg.get("term_subset", "full"), run.term_exclude_splits(cfg)
            ),
            term_hyp_sha=run.term_hyp_hashes(getattr(a, "terms_system", None), getattr(a, "terms_control", None)),
            latency=run.latency_from_meta(root / a.arm, root / a.control, a.set),
            hw_tier=a.hw_tier,
        )
        rep["score_sources"] = {arm: m[1] for arm, m in merged.items()}
        rep["score_binding"] = state  # unbound = a legacy file: counted, but not proven to match the outputs
        if a.cmd == "judge":
            rep["judge_binding"] = binding
        Path(a.out).write_text(json.dumps(rep, indent=1))
        if a.cmd == "regate":
            Path(a.out).with_suffix(".md").write_text(run.render_md(rep))
            print(f"gate: {rep['gate']['verdict']}")
        else:
            print(json.dumps(rep["judge"]["report"] if rep.get("judge") else None)[:2000])
    return 0


class _ScoreLookup:
    """Serve cached per-segment scores to `run.score_all` instead of loading a model."""

    def __init__(self, by_arm, segs, outs):
        self.by_arm, self.segs, self.outs = by_arm, segs, outs
        self.higher_is_better = next(iter(by_arm.values()))[1]

    def score(self, src, hyp, refs):
        for arm, o in self.outs.items():
            if list(hyp) == [o[s.id] for s in self.segs] and arm in self.by_arm:
                return self.by_arm[arm][0]
        raise KeyError("hypotheses match no cached arm")


if __name__ == "__main__":
    raise SystemExit(main())
