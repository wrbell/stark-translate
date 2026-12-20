"""`tools/soak_report.py`: per-window soak statistics from synthetic samples, metrics and telemetry. Stdlib only."""

from __future__ import annotations

import csv
import json
from datetime import datetime

from tools import soak_report as sr

T0 = 1_800_000_000.0
MIB = 1024


def _samples(path, minutes, rss_of, gpu_of=lambda m: 5000):
    cols = ["epoch", "py_rss_kib", "llama_rss_kib", "gpu_used_mib", "gpu_py_mib", "gpu_llama_mib", "threads", "fds"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for m in range(minutes + 1):
            w.writerow([T0 + m * 60, rss_of(m) * MIB, 1000 * MIB, gpu_of(m), 100, 4000, 20, 30])


def test_slope_matches_simple_reference():
    pts = [(0.0, 10.0), (1.0, 12.0), (2.0, 14.0), (3.0, 16.0)]
    assert abs(sr.slope(pts) - 2.0) < 1e-9
    assert sr.slope([(1.0, 5.0)]) == 0.0
    assert sr.slope([(1.0, 5.0), (1.0, 7.0)]) == 0.0  # no x spread


def test_percentile_nearest_rank():
    assert sr.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.95) == 10
    assert sr.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.5) == 5
    assert sr.percentile([], 0.5) is None


def test_window_bucketing_and_latency_percentiles(tmp_path):
    _samples(tmp_path / "samples.csv", 44, lambda m: 2000)
    rows = []
    for sec, lat in [(10, 100), (500, 200), (899, 300), (900, 1000), (1700, 2000)]:
        iso = datetime.fromtimestamp(T0 + sec).isoformat()
        rows.append({"timestamp": iso, "e2e_latency_ms": str(lat)})
    rows.append({"timestamp": datetime.fromtimestamp(T0 + 5).isoformat(), "e2e_latency_ms": ""})  # ignored
    rep = sr.build_report(sr.read_samples(tmp_path / "samples.csv"), rows, [], window_s=900)
    w = rep["windows"]
    assert [x["index"] for x in w] == [0, 1, 2]
    assert w[0]["n_latency"] == 3 and w[0]["e2e_p50_ms"] == 200 and w[0]["e2e_p95_ms"] == 300
    assert w[1]["n_latency"] == 2 and w[1]["e2e_p95_ms"] == 2000
    assert w[2]["n_latency"] == 0 and w[2]["e2e_p95_ms"] is None
    assert w[0]["py_rss_mib_mean"] == 2000
    assert rep["p95_last_over_first"] is None or rep["p95_last_over_first"] > 0


def test_steady_slope_skips_first_ten_minutes(tmp_path):
    # RSS jumps during warm-up, then grows 60 MiB per hour (1 MiB per minute)
    _samples(tmp_path / "s.csv", 120, lambda m: 500 + 10 * m if m < 10 else 1000 + (m - 10))
    rep = sr.build_report(sr.read_samples(tmp_path / "s.csv"), [], [], window_s=900)
    assert abs(rep["slopes_mib_per_h"]["py_rss"] - 60.0) < 1e-6
    assert abs(rep["slopes_mib_per_h"]["gpu_used"]) < 1e-9
    assert rep["steady_skip_s"] == 600


def test_first_vs_last_p95_ratio(tmp_path):
    _samples(tmp_path / "s.csv", 30, lambda m: 1)
    rows = [
        {"timestamp": datetime.fromtimestamp(T0 + t).isoformat(), "e2e_latency_ms": str(v)}
        for t, v in [(10, 100), (1000, 150)]
    ]
    rep = sr.build_report(sr.read_samples(tmp_path / "s.csv"), rows, [], window_s=900, min_ratio_n=1)
    assert abs(rep["p95_last_over_first"] - 1.5) < 1e-9


def test_p95_ratio_skips_windows_with_few_finals(tmp_path):
    # Windows 0 and 1 hold 60 finals each; window 2 (the shutdown tail) holds 2 fast finals.
    _samples(tmp_path / "s.csv", 40, lambda m: 1)
    pts = [(10 + i, 100) for i in range(60)] + [(910 + i, 120) for i in range(60)] + [(1810, 10), (1811, 10)]
    rows = [{"timestamp": datetime.fromtimestamp(T0 + t).isoformat(), "e2e_latency_ms": str(v)} for t, v in pts]
    rep = sr.build_report(sr.read_samples(tmp_path / "s.csv"), rows, [], window_s=900)
    assert rep["p95_ratio_min_n"] == sr.MIN_RATIO_N == 50
    assert rep["p95_ratio_windows"] == [0, 1]
    assert abs(rep["p95_last_over_first"] - 1.2) < 1e-9


def test_p95_ratio_none_without_two_full_windows(tmp_path):
    _samples(tmp_path / "s.csv", 20, lambda m: 1)
    rows = [{"timestamp": datetime.fromtimestamp(T0 + 10 + i).isoformat(), "e2e_latency_ms": "100"} for i in range(60)]
    rep = sr.build_report(sr.read_samples(tmp_path / "s.csv"), rows, [], window_s=900)
    assert rep["p95_last_over_first"] is None and rep["p95_ratio_windows"] is None


def test_telemetry_cumulative_to_window_differences():
    def line(sec, count, total, p95, mx):
        return {
            "event": "telemetry",
            "t": T0 + sec,
            "stages": {"loop_lag": {"count": count, "sum_ms": total, "max_ms": mx, "p95_ms": p95}},
        }

    lines = [line(60, 10, 100.0, 12.0, 30.0), line(840, 100, 1000.0, 15.0, 30.0), line(960, 150, 2500.0, 40.0, 90.0)]
    out = sr.telemetry_windows(lines, T0, 900, "loop_lag")
    assert out[0]["count"] == 100 and out[0]["mean_ms"] == 10.0  # window 0 ends at the 840 s line, from zero
    assert out[1]["count"] == 50 and out[1]["mean_ms"] == 30.0  # (2500-1000)/(150-100)
    assert out[1]["cum_p95_ms"] == 40.0 and out[1]["cum_max_ms"] == 90.0


def test_cli_writes_report_files_and_no_verdict(tmp_path):
    _samples(tmp_path / "samples.csv", 30, lambda m: 2000)
    (tmp_path / "metrics").mkdir()
    with open(tmp_path / "metrics" / "ab_metrics_soak_x_en.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "e2e_latency_ms"])
        w.writeheader()
        w.writerow({"timestamp": datetime.fromtimestamp(T0 + 30).isoformat(), "e2e_latency_ms": "900"})
    (tmp_path / "metrics" / "diagnostics_soak_x.jsonl").write_text(
        json.dumps(
            {
                "event": "telemetry",
                "t": T0 + 100,
                "stages": {"loop_lag": {"count": 5, "sum_ms": 5.0, "max_ms": 2.0, "p95_ms": 1.5}},
            }
        )
        + "\nnot json\n"
    )
    assert sr.main([str(tmp_path)]) == 0
    data = json.loads((tmp_path / "report.json").read_text())
    md = (tmp_path / "report.md").read_text()
    assert "proposed_thresholds" in data and "Proposed thresholds" in md
    assert "pass" not in data and "verdict" not in data
    assert "cumulative" in md
