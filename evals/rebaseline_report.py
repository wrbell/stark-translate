"""Markdown tables and the Pareto plot for the re-baseline report.

    python -m evals.rebaseline_report --data rep.json --root RUNS --judges RUNS/judges --png out.png

Reads the JSON of `evals.rebaseline report`. Prints the markdown tables.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from evals import rebaseline

SET_FOR_LATENCY = "sermon_en_es"


def fmt_ci(a):
    return f"{100 * a['acc']:.1f} % [{100 * a['ci_low']:.1f}, {100 * a['ci_high']:.1f}] ({a['k']}/{a['n']})"


def arm_table(rep):
    ctl = rep["control"]
    lines = [
        "| arm | build | model sha256 | VRAM peak (GB) | p50 (ms) | p95 (ms) | chrF++ | COMET-22 | MetricX ref | MetricX QE |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a, v in rep["arms"].items():
        m = v["meta"]
        sc = v["sets"][SET_FOR_LATENCY]["absolute"]
        lat = m["sets"][SET_FOR_LATENCY]
        build = (m.get("server_build") or "CTranslate2 4.9 CUDA").replace(", commit", ";")
        sha = (m.get("model_sha256") or "n/a")[:12]
        cells = [rebaseline._ci(sc[k]) for k in ("chrf", "comet22", "metricx-xl-ref", "metricx-xl-qe")]
        lines.append(
            f"| {a}{' (control)' if a == ctl else ''} | {build} | {sha} | {m['vram_peak_gb']:.2f} | "
            f"{lat['latency_ms_p50']:.0f} | {lat['latency_ms_p95']:.0f} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines) + "\n"


def term_table(rep, kind):
    t = rep["terms"][kind]
    lines = [
        "| arm | accuracy (Wilson 95 % CI) | en-es only | es-en only | delta vs control (pp) | McNemar p | unsure left |",
        "|---|---|---|---|---|---|---|",
    ]
    for a, v in t.items():
        o = v["report"]["overall"]
        vc = v.get("vs_control", {}).get("overall")
        d = f"{100 * (vc['acc_system'] - vc['acc_control']):+.1f}" if vc else "-"
        p = f"{vc['p_value']:.2g}" if vc else "-"
        bd = v["report"]["by_dir"]
        e, x = (
            f"{100 * bd[k]['acc']:.1f} % ({bd[k]['k']}/{bd[k]['n']})" if k in bd else "-" for k in ("en-es", "es-en")
        )
        lines.append(f"| {a} | {fmt_ci(o)} | {e} | {x} | {d} | {p} | {v['report']['unsure_no_judge']} |")
    return "\n".join(lines) + "\n"


def class_table(rep, kind, arms):
    t = rep["terms"][kind]
    classes = sorted({c for a in arms for c in t[a]["report"]["by_class"]})
    lines = ["| arm | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
    for a in arms:
        bc = t[a]["report"]["by_class"]
        lines.append(
            f"| {a} | "
            + " | ".join(f"{100 * bc[c]['acc']:.0f} % (n={bc[c]['n']})" if c in bc else "-" for c in classes)
            + " |"
        )
    return "\n".join(lines) + "\n"


def set_table(rep, kind):
    t = rep["terms"][kind]
    lines = ["| arm | term items | ambiguity items |", "|---|---|---|"]
    for a, v in t.items():
        bs = v["report"]["by_set"]
        lines.append(f"| {a} | " + " | ".join(fmt_ci(bs[k]) if k in bs else "-" for k in ("term", "ambiguity")) + " |")
    return "\n".join(lines) + "\n"


def discriminating(rep, kind, top=15):
    """Items that some arms pass and others fail, most split first. Also the items every arm fails."""
    t = rep["terms"][kind]
    arms = list(t)
    ids = list(next(iter(t.values()))["pass_by_id"])
    fails = Counter()
    for a in arms:
        for i, ok in t[a]["pass_by_id"].items():
            fails[i] += not ok
    n = len(arms)
    split = sorted(((min(f, n - f), i, f) for i, f in fails.items() if 0 < f < n), reverse=True)[:top]
    return {
        "n_arms": n,
        "all_fail": [i for i in ids if fails[i] == n],
        "all_pass": sum(fails[i] == 0 for i in ids),
        "split": [(i, f) for _, i, f in split],
        "n_items": len(ids),
    }


def judge_table(judge_dir):
    lines = ["| comparison | judge | win rate (95 % CI) | wins / losses / tied | guardrail |", "|---|---|---|---|---|"]
    for f in sorted(Path(judge_dir).glob("*.json")):
        d = json.loads(f.read_text())["judge"]["report"]
        for j, r in d["judges"].items():
            lines.append(
                f"| {f.stem} | {j} | {r['win_rate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | "
                f"{r['wins']} / {r['losses']} / {r['tied_segments']} | {'pass' if r['guardrail_pass'] else 'FAIL'} |"
            )
    return "\n".join(lines) + "\n"


def pilot_table(rep):
    lines = [
        "| arm | set | n | sermons | SD of MetricX delta | MDE (iid) | MDE (clustered) | design effect |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rows = {}
    for a, v in rep["arms"].items():
        for s, r in v["sets"].items():
            if "pilot" in r:
                rows.setdefault(s, []).append(r["pilot"])
    for s, ps in rows.items():
        sd = sum(p["delta_sd"] for p in ps) / len(ps)
        mi = sum(p["mde_iid"] for p in ps) / len(ps)
        mc = sum(p["mde_clustered"] for p in ps) / len(ps)
        de = sum(p["design_effect"] for p in ps) / len(ps)
        lines.append(
            f"| mean of {len(ps)} arms | {s} | {ps[0]['n']} | {ps[0]['n_groups']} | {sd:.2f} | {mi:.2f} | {mc:.2f} | {de:.1f} |"
        )
    return "\n".join(lines) + "\n"


def pareto(rep, png=None):
    """Quality (MetricX ref on sermon en-es, lower is better) against p50 latency. Mark non-dominated arms."""
    pts = []
    for a, v in rep["arms"].items():
        pts.append(
            (
                a,
                v["meta"]["sets"][SET_FOR_LATENCY]["latency_ms_p50"],
                v["sets"][SET_FOR_LATENCY]["absolute"]["metricx-xl-ref"]["mean"],
                v["meta"]["vram_peak_gb"],
            )
        )
    front = {a for a, l, q, _ in pts if not any((l2 <= l and q2 <= q) and (l2 < l or q2 < q) for _, l2, q2, _ in pts)}
    lines = ["| arm | p50 (ms) | MetricX ref (sermon en-es) | VRAM (GB) | on the frontier |", "|---|---|---|---|---|"]
    for a, l, q, g in sorted(pts, key=lambda x: x[1]):
        lines.append(f"| {a} | {l:.0f} | {q:.2f} | {g:.2f} | {'yes' if a in front else ''} |")
    if png:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5))
        for a, l, q, g in pts:
            ax.scatter(l, q, s=30 + 25 * g, color="#1f4e79" if a in front else "#9aa5b1")
            ax.annotate(
                a.replace("_v120", "").replace("control_", "ctl_"),
                (l, q),
                fontsize=6,
                xytext=(3, 3),
                textcoords="offset points",
            )
        fl = sorted((l, q) for a, l, q, _ in pts if a in front)
        ax.plot([x for x, _ in fl], [y for _, y in fl], color="#1f4e79", lw=1)
        ax.set_xlabel("p50 latency per segment (ms), sermon en-es dev")
        ax.set_ylabel("MetricX-24 XL ref (lower is better)")
        ax.set_title("Quality against latency (dot size = VRAM)")
        fig.tight_layout()
        fig.savefig(png, dpi=140)
    return "\n".join(lines) + "\n", front


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--judges")
    ap.add_argument("--png")
    a = ap.parse_args(argv)
    rep = json.loads(Path(a.data).read_text())
    print("## ARMS\n" + arm_table(rep))
    for st in rebaseline.SETS:
        print(f"## DELTAS {st}\n" + rebaseline.render_tables(rep, st))
    for kind in [k for k in rep["terms"] if rep["terms"][k]]:
        print(f"## TERMS {kind}\n" + term_table(rep, kind))
        print(f"## TERM CLASSES {kind}\n" + class_table(rep, kind, list(rep["terms"][kind])))
        print(f"## TERM SETS {kind}\n" + set_table(rep, kind))
        print(f"## TERM DISCRIMINATION {kind}\n{discriminating(rep, kind)}\n")
    if a.judges:
        print("## JUDGES\n" + judge_table(a.judges))
    print("## PILOT\n" + pilot_table(rep))
    tbl, front = pareto(rep, a.png)
    print("## PARETO\n" + tbl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
