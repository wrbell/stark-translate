#!/usr/bin/env python3
"""Soak report for scripts/cuda/soak_replay.sh: `python tools/soak_report.py <OUT>`.

Reads OUT/samples.csv (sampler), OUT/metrics/diagnostics_*.jsonl (telemetry lines) and
OUT/metrics/ab_metrics_*.csv. Writes OUT/report.json and OUT/report.md. It prints numbers and
PROPOSED thresholds only; it never returns a pass or fail verdict.

Telemetry lines hold cumulative per-stage counters (count, sum_ms, max_ms, p50/p95/p99 over the
whole run, no bucket counts). Per-window count and mean are exact (differences of count and
sum_ms). Per-window percentiles are not derivable, so the cumulative p95 and max at the end of
each window are reported and labelled cumulative.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

WINDOW_S = 900
STEADY_SKIP_S = 600
KIB_PER_MIB = 1024.0
THRESHOLDS = {
    "py_rss_slope_mib_per_h_below": 50.0,
    "llama_rss_slope_mib_per_h_below": 50.0,
    "gpu_used_slope_mib_per_h_below": 50.0,
    "p95_last_over_first_below": 1.2,
    "note": "Proposals only. The orchestrator decides.",
}


# The p95 ratio compares the first and last windows with at least this many finals, so a
# start-up or shutdown window with a handful of finals cannot set the ratio.
MIN_RATIO_N = 50


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile; None for no data."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(p * len(ordered))) - 1]


def slope(points: list[tuple[float, float]]) -> float:
    """Least-squares slope dy/dx; 0.0 when there are fewer than 2 points or no x spread."""
    n = len(points)
    if n < 2:
        return 0.0
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    den = sum((x - mx) ** 2 for x, _ in points)
    return sum((x - mx) * (y - my) for x, y in points) / den if den > 1e-12 else 0.0


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def read_samples(path: Path) -> list[dict[str, float]]:
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                out.append({k: float(v) for k, v in row.items() if v not in ("", None)})
            except ValueError:
                continue
    return out


def _latencies(rows: list[dict[str, str]]) -> list[tuple[float, float]]:
    out = []
    for r in rows:
        try:
            out.append((datetime.fromisoformat(r["timestamp"]).timestamp(), float(r["e2e_latency_ms"])))
        except (KeyError, ValueError, TypeError):
            continue
    return out


def telemetry_windows(lines: list[dict[str, Any]], t0: float, window_s: float, stage: str) -> dict[int, dict[str, Any]]:
    """Per-window stats from cumulative telemetry lines of one stage (see the module docstring)."""
    ordered = sorted((ln for ln in lines if stage in ln.get("stages", {})), key=lambda ln: ln["t"])
    out: dict[int, dict[str, Any]] = {}
    prev_count, prev_sum = 0, 0.0
    for ln in ordered:
        s = ln["stages"][stage]
        idx = int((ln["t"] - t0) // window_s)
        count, total = s.get("count", 0), s.get("sum_ms", 0.0)
        d_count, d_sum = count - prev_count, total - prev_sum
        base = out.get(idx, {"count": 0, "_sum": 0.0})
        n, sm = base["count"] + d_count, base["_sum"] + d_sum
        out[idx] = {
            "count": n,
            "_sum": sm,
            "mean_ms": round(sm / n, 3) if n else None,
            "cum_p95_ms": s.get("p95_ms"),
            "cum_max_ms": s.get("max_ms"),
        }
        prev_count, prev_sum = count, total
    for v in out.values():
        v.pop("_sum")
    return out


def build_report(
    samples: list[dict[str, float]],
    metric_rows: list[dict[str, str]],
    telemetry: list[dict[str, Any]],
    window_s: int = WINDOW_S,
    min_ratio_n: int = MIN_RATIO_N,
) -> dict[str, Any]:
    t0 = samples[0]["epoch"] if samples else 0.0
    lat = [((t - t0), v) for t, v in _latencies(metric_rows)]
    lag = telemetry_windows(telemetry, t0, window_s, "loop_lag")
    last = max(
        [int((s["epoch"] - t0) // window_s) for s in samples] + [int(t // window_s) for t, _ in lat if t >= 0] + [-1]
    )
    windows = []
    for i in range(last + 1):
        ss = [s for s in samples if int((s["epoch"] - t0) // window_s) == i]
        lv = [v for t, v in lat if t >= 0 and int(t // window_s) == i]

        def mean_of(key: str, scale: float = 1.0, rows: list[dict[str, float]] = ss) -> float | None:
            m = _mean([r[key] / scale for r in rows if key in r])
            return None if m is None else round(m, 2)

        w = {
            "index": i,
            "start_min": i * window_s / 60,
            "n_samples": len(ss),
            "py_rss_mib_mean": mean_of("py_rss_kib", KIB_PER_MIB),
            "llama_rss_mib_mean": mean_of("llama_rss_kib", KIB_PER_MIB),
            "gpu_used_mib_mean": mean_of("gpu_used_mib"),
            "n_latency": len(lv),
            "e2e_p50_ms": percentile(lv, 0.5),
            "e2e_p95_ms": percentile(lv, 0.95),
        }
        tl = lag.get(i)
        if tl:
            w.update(
                loop_lag_count=tl["count"],
                loop_lag_mean_ms=tl["mean_ms"],
                loop_lag_cum_p95_ms=tl["cum_p95_ms"],
                loop_lag_cum_max_ms=tl["cum_max_ms"],
            )
        windows.append(w)
    steady = [s for s in samples if s["epoch"] - t0 >= STEADY_SKIP_S]

    def sl(key: str, scale: float = 1.0) -> float | None:
        pts = [((s["epoch"] - t0) / 3600.0, s[key] / scale) for s in steady if key in s]
        return round(slope(pts), 4) if len(pts) >= 2 else None

    full = [w for w in windows if w["e2e_p95_ms"] is not None and w["n_latency"] >= min_ratio_n]
    ratio = ratio_windows = None
    if len(full) >= 2 and full[0]["e2e_p95_ms"]:
        ratio = full[-1]["e2e_p95_ms"] / full[0]["e2e_p95_ms"]
        ratio_windows = [full[0]["index"], full[-1]["index"]]
    return {
        "window_s": window_s,
        "steady_skip_s": STEADY_SKIP_S,
        "duration_s": (samples[-1]["epoch"] - t0) if samples else 0.0,
        "n_samples": len(samples),
        "slopes_mib_per_h": {
            "py_rss": sl("py_rss_kib", KIB_PER_MIB),
            "llama_rss": sl("llama_rss_kib", KIB_PER_MIB),
            "gpu_used": sl("gpu_used_mib"),
        },
        "p95_last_over_first": ratio,
        "p95_ratio_windows": ratio_windows,
        "p95_ratio_min_n": min_ratio_n,
        "last_threads": samples[-1].get("threads") if samples else None,
        "last_fds": samples[-1].get("fds") if samples else None,
        "windows": windows,
        "loop_lag_note": "loop_lag p95 and max are cumulative over the run (telemetry has no bucket counts); count and mean are per window.",
        "proposed_thresholds": THRESHOLDS,
    }


def render_md(rep: dict[str, Any]) -> str:
    def f(v: Any) -> str:
        return "-" if v is None else str(v)

    lines = [
        "# Soak report",
        "",
        f"Duration {rep['duration_s'] / 60:.1f} min, {rep['n_samples']} samples, window {rep['window_s'] // 60} min.",
        "",
    ]
    lines += [
        "| win | start min | py RSS MiB | llama RSS MiB | GPU MiB | n | e2e p50 | e2e p95 | lag mean | lag p95 (cumulative) | lag max (cumulative) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for w in rep["windows"]:
        cells = [
            w["index"],
            w["start_min"],
            w["py_rss_mib_mean"],
            w["llama_rss_mib_mean"],
            w["gpu_used_mib_mean"],
            w["n_latency"],
            w["e2e_p50_ms"],
            w["e2e_p95_ms"],
            w.get("loop_lag_mean_ms"),
            w.get("loop_lag_cum_p95_ms"),
            w.get("loop_lag_cum_max_ms"),
        ]
        lines.append("| " + " | ".join(f(c) for c in cells) + " |")
    s = rep["slopes_mib_per_h"]
    lines += [
        "",
        f"{rep['loop_lag_note']}",
        "",
        f"Slopes after the first {rep['steady_skip_s'] // 60} min (MiB/h): python RSS {f(s['py_rss'])}, llama-server RSS {f(s['llama_rss'])}, GPU used {f(s['gpu_used'])}.",
        f"p95 last/first window (windows {rep['p95_ratio_windows']}, each with >= {rep['p95_ratio_min_n']} finals): {f(rep['p95_last_over_first'])}. Last threads {f(rep['last_threads'])}, fds {f(rep['last_fds'])}.",
        "",
    ]
    t = rep["proposed_thresholds"]
    lines += ["## Proposed thresholds (not applied; no verdict here)", ""] + [f"- {k}: {v}" for k, v in t.items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if args and args[0] in ("-h", "--help") else 2
    out = Path(args[0])
    samples = read_samples(out / "samples.csv")
    rows: list[dict[str, str]] = []
    for p in sorted(glob.glob(str(out / "metrics" / "ab_metrics_*.csv"))):
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    tele: list[dict[str, Any]] = []
    for p in sorted(glob.glob(str(out / "metrics" / "diagnostics_*.jsonl"))):
        for ln in Path(p).read_text().splitlines():
            try:
                rec = json.loads(ln)
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("event") == "telemetry":
                tele.append(rec)
    rep = build_report(samples, rows, tele)
    (out / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    (out / "report.md").write_text(render_md(rep))
    print(render_md(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
