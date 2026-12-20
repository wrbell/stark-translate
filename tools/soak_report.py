#!/usr/bin/env python3
"""Soak report for scripts/cuda/soak_replay.sh: `python tools/soak_report.py <OUT>`.

Reads OUT/samples.csv (sampler), OUT/metrics/diagnostics_*.jsonl (telemetry lines) and
OUT/metrics/ab_metrics_*.csv. When OUT/faults.jsonl or OUT/ws_clients/ exist (FAULTS runs of
soak_replay.sh) it adds a "Faults" section with numbers only. Writes OUT/report.json and OUT/report.md. It prints numbers and
PROPOSED thresholds only; it never returns a pass or fail verdict.

Telemetry lines hold cumulative per-stage counters (count, sum_ms, max_ms, p50/p95/p99 over the
whole run, no bucket counts). Per-window count and mean are exact (differences of count and
sum_ms). Per-window percentiles are not derivable, so the cumulative p95 and max at the end of
each window are reported and labelled cumulative.
"""

from __future__ import annotations

import csv
import glob
import itertools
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


# --- Fault runs (OUT/faults.jsonl, OUT/ws_clients/) -----------------------------------------------
# A translation that failed shows in the metrics CSV in one of four ways (dry_run_ab.py and
# engines/llamacpp_engine.py): finish_reason_a is "translation_error" with an empty spanish_a (the
# non-strict engine; the display gets English only; counted as marked_error); spanish_a starts with one of ERROR_TEXTS
# (older runs, which wrote the error text as the translation); spanish_a is empty with no marker
# (English only); or the chunk has no row at all (the engine raised, "ERROR in chunk #N
# translation" goes to the replay log).
ERROR_TEXTS = ("(llama-server error", "(no response from llama-server")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in path.read_text().splitlines():
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _final_class(row: dict[str, str]) -> str:
    text = (row.get("spanish_a") or "").strip()
    if row.get("finish_reason_a") == "translation_error":
        return "marked_error"  # English only on screen, with the error marker
    if not text:
        return "english_only"
    if text.startswith(ERROR_TEXTS):
        return "error_text"
    return "translated"


def _final_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        try:
            ts = datetime.fromisoformat(r["timestamp"]).timestamp()
        except (KeyError, ValueError, TypeError):
            continue
        try:
            cid: int | None = int(r["chunk_id"])
        except (KeyError, ValueError, TypeError):
            cid = None
        out.append({"ts": ts, "cid": cid, "cls": _final_class(r)})
    return sorted(out, key=lambda x: x["ts"])


def client_caption_stats(directory: Path | None, k_ep: float, r_ep: float | None) -> dict[str, Any] | None:
    """What client_0 (first client that is neither slow nor stalled) received for finals between kill and ready.

    None when there is no such client or its log lacks the caption fields (older runs).
    """
    if directory is None or not directory.is_dir():
        return None
    for path in sorted(directory.glob("client_*.jsonl")):
        recs = _read_jsonl(path)
        start = next((r for r in recs if r.get("ev") == "start"), {})
        if (start.get("slow_s") or 0) > 0 or start.get("stall"):
            continue
        msgs = [r for r in recs if r.get("ev") == "msg" and r.get("type") == "translation" and "epoch" in r]
        if not any("es_empty" in r for r in msgs):
            return None
        end = r_ep if r_ep is not None else float("inf")
        finals = [r for r in msgs if r.get("stage") == "complete" and k_ep <= r["epoch"] <= end]
        stale = sorted(
            {
                f.get("chunk_id")
                for f in finals
                if any(
                    p.get("stage") == "partial" and p.get("chunk_id") == f.get("chunk_id") and p["epoch"] > f["epoch"]
                    for p in msgs
                )
            },
            key=lambda c: (c is None, c),
        )
        return {
            "client": path.stem,
            "finals": len(finals),
            "es_empty": sum(1 for f in finals if f.get("es_empty")),
            "translation_error": sum(1 for f in finals if f.get("translation_error")),
            "es_paren": sum(1 for f in finals if str(f.get("es_head") or "").startswith("(")),
            "stale_preview_chunks": stale,
        }
    return None


def llama_kill_stats(
    events: list[dict[str, Any]], rows: list[dict[str, str]], ws_dir: Path | None = None
) -> list[dict[str, Any]]:
    """One entry per llama-server kill in faults.jsonl. Times are epoch seconds; CSV timestamps are local time."""
    finals = _final_rows(rows)
    out = []
    for kill in (e for e in events if e.get("event") == "kill"):
        n = kill.get("n")
        k_ep = float(kill["epoch"])
        restart = next((e for e in events if e.get("event") == "restart" and e.get("n") == n), None)
        ready = next((e for e in events if e.get("event") == "ready" and e.get("n") == n), None)
        r_ep = float(ready["epoch"]) if ready else None
        good = None
        if r_ep is not None:
            good = next((f for f in finals if f["ts"] >= r_ep and f["cls"] == "translated"), None)
        end = good["ts"] if good else float("inf")
        gap = [f for f in finals if k_ep <= f["ts"] < end]
        before = [f for f in finals if f["ts"] < k_ep and f["cid"] is not None]
        absent: list[int] = []
        if good and good["cid"] is not None and before:
            seen = {f["cid"] for f in finals}
            absent = [c for c in range(before[-1]["cid"] + 1, good["cid"]) if c not in seen]
        counts = {
            c: sum(1 for f in gap if f["cls"] == c)
            for c in ("english_only", "marked_error", "error_text", "translated")
        }
        out.append(
            {
                "n": n,
                "kill_epoch": k_ep,
                "restart_epoch": float(restart["epoch"]) if restart else None,
                "ready_epoch": r_ep,
                "down_s": round(r_ep - k_ep, 3) if r_ep is not None else None,
                "restart_to_ready_s": round(r_ep - float(restart["epoch"]), 3)
                if restart and r_ep is not None
                else None,
                "recovery_s": round(good["ts"] - r_ep, 3) if good and r_ep is not None else None,
                "finals_in_gap": {"total": len(gap), **counts},
                "chunk_ids_absent": absent,
                "client_captions": client_caption_stats(ws_dir, k_ep, r_ep),
                "pipeline_alive_at_ready": ready.get("pipeline_alive") if ready else None,
            }
        )
    return out


def ws_client_stats(directory: Path) -> dict[str, Any]:
    """Per-client message count, largest gap, reconnects; lag of the slow client against the fastest receive."""
    clients = []
    recv: dict[str, dict[str, float]] = {}
    slow_name = None
    for path in sorted(directory.glob("client_*.jsonl")):
        recs = _read_jsonl(path)
        name = path.stem
        msgs = sorted(r["epoch"] for r in recs if r.get("ev") == "msg" and "epoch" in r)
        connects = sum(1 for r in recs if r.get("ev") == "connect")
        start = next((r for r in recs if r.get("ev") == "start"), {})
        if (start.get("slow_s") or 0) > 0:
            slow_name = name
        gaps = [b - a for a, b in itertools.pairwise(msgs)]
        clients.append(
            {
                "client": name,
                "slow_s": start.get("slow_s"),
                "stall": bool(start.get("stall")),
                "close_codes": [r.get("code") for r in recs if r.get("ev") == "disconnect"],
                "messages": len(msgs),
                "max_gap_s": round(max(gaps), 3) if gaps else None,
                "connects": connects,
                "reconnects": max(connects - 1, 0),
                "connect_fails": sum(1 for r in recs if r.get("ev") == "connect_fail"),
            }
        )
        recv[name] = {str(r["event_id"]): r["epoch"] for r in recs if r.get("ev") == "msg" and "event_id" in r}
    lag = None
    if slow_name:
        fast: dict[str, float] = {}
        for name, m in recv.items():
            if name != slow_name:
                for eid, t in m.items():
                    fast[eid] = min(t, fast.get(eid, t))
        diffs = [m - fast[eid] for eid, m in recv[slow_name].items() if eid in fast]
        lag = {
            "client": slow_name,
            "n_matched": len(diffs),
            "n_unmatched": len(fast) - len(diffs),
            "mean_s": round(sum(diffs) / len(diffs), 3) if diffs else None,
            "p95_s": round(p95, 3) if (p95 := percentile(diffs, 0.95)) is not None else None,
            "max_s": round(max(diffs), 3) if diffs else None,
        }
    return {"clients": clients, "slow_lag": lag}


def build_faults(out: Path, rows: list[dict[str, str]]) -> dict[str, Any] | None:
    """Faults section from OUT/faults.jsonl and OUT/ws_clients/; None when neither exists."""
    fpath, wdir = out / "faults.jsonl", out / "ws_clients"
    if not fpath.exists() and not wdir.is_dir():
        return None
    section: dict[str, Any] = {}
    if fpath.exists():
        section["llama_kills"] = llama_kill_stats(_read_jsonl(fpath), rows, wdir if wdir.is_dir() else None)
        errs = 0
        for lg in glob.glob(str(out / "replay" / "replay_*.log")):
            errs += sum(1 for ln in Path(lg).read_text(errors="replace").splitlines() if "ERROR in chunk #" in ln)
        section["translation_error_log_lines"] = errs
    if wdir.is_dir():
        section["ws"] = ws_client_stats(wdir)
    return section


def render_faults_md(fl: dict[str, Any]) -> list[str]:
    def f(v: Any) -> str:
        return "-" if v is None else str(v)

    lines = ["", "## Faults (numbers only; no verdict)", ""]
    kills = fl.get("llama_kills")
    if kills is not None:
        lines += [
            "| kill | down s (kill to ready) | restart to ready s | recovery s (ready to first translated final) | finals in gap | english only | marked error (english only) | error text | translated | chunk ids absent | pipeline alive at ready |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for k in kills:
            g = k["finals_in_gap"]
            cells = [
                k["n"],
                k["down_s"],
                k["restart_to_ready_s"],
                k["recovery_s"],
                g["total"],
                g["english_only"],
                g["marked_error"],
                g["error_text"],
                g["translated"],
                k["chunk_ids_absent"],
                k["pipeline_alive_at_ready"],
            ]
            lines.append("| " + " | ".join(f(c) for c in cells) + " |")
        lines += ["", f"Replay-log lines with 'ERROR in chunk #': {fl['translation_error_log_lines']}."]
        for k in kills:
            c = k.get("client_captions")
            if c is None:
                lines.append(f"Kill {k['n']} client captions in the kill-to-ready gap: not recorded.")
                continue
            lines.append(
                f"Kill {k['n']} {c['client']} finals received in the kill-to-ready gap: {c['finals']}; "
                f"empty Spanish {c['es_empty']}; translation_error set {c['translation_error']}; "
                f"Spanish starts with '(' {c['es_paren']}; chunk ids with a preview after the final "
                f"{c['stale_preview_chunks']}."
            )
    ws = fl.get("ws")
    if ws is not None:
        lines += [
            "",
            "| client | slow s | stall | close codes | messages | max gap s | connects | reconnects | connect fails |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in ws["clients"]:
            cells = [
                c["client"],
                c["slow_s"],
                "yes" if c["stall"] else "no",
                ",".join(str(x) for x in c["close_codes"]) or None,
                c["messages"],
                c["max_gap_s"],
                c["connects"],
                c["reconnects"],
                c["connect_fails"],
            ]
            lines.append("| " + " | ".join(f(x) for x in cells) + " |")
        lag = ws["slow_lag"]
        if lag:
            lines += [
                "",
                f"Slow client {lag['client']} receive lag against the earliest receive of the same event_id: "
                f"n {lag['n_matched']} (unmatched {lag['n_unmatched']}), mean {f(lag['mean_s'])} s, "
                f"p95 {f(lag['p95_s'])} s, max {f(lag['max_s'])} s.",
            ]
    return lines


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
    windows: list[dict[str, Any]] = []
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
    ratio: float | None = None
    ratio_windows: list[int] | None = None
    if len(full) >= 2 and full[0]["e2e_p95_ms"]:
        ratio = float(full[-1]["e2e_p95_ms"]) / float(full[0]["e2e_p95_ms"])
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
    if "faults" in rep:
        lines += render_faults_md(rep["faults"])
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
    faults = build_faults(out, rows)
    if faults is not None:
        rep["faults"] = faults
    (out / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    (out / "report.md").write_text(render_md(rep))
    print(render_md(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
