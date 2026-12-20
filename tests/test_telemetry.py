"""Tests for tools/telemetry.py (opt-in stage histograms and event-loop lag probe)."""

import asyncio
import json
import math
import random
import time

import pytest

from tools.telemetry import BUCKET_FACTOR, LoopLagProbe, StageHistogram, add_telemetry_args


def _reference_percentile(values, p):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)]


def test_percentiles_match_sorted_list_within_bucket_resolution():
    rng = random.Random(7)
    values = [rng.lognormvariate(4.0, 1.0) for _ in range(2000)]
    hist = StageHistogram()
    for value in values:
        hist.record("stt_final", value)
    stats = hist.snapshot()["stt_final"]
    assert stats["count"] == len(values)
    assert stats["sum_ms"] == pytest.approx(sum(values), rel=1e-9)
    assert stats["max_ms"] == pytest.approx(max(values))
    for key, p in (("p50_ms", 0.5), ("p95_ms", 0.95), ("p99_ms", 0.99)):
        reference = _reference_percentile(values, p)
        assert reference <= stats[key] * (1 + 1e-9)
        assert stats[key] <= reference * BUCKET_FACTOR * (1 + 1e-9)


def test_snapshot_is_json_safe_and_stages_are_separate():
    hist = StageHistogram()
    hist.record("a", 3.0)
    hist.record("b", 1e9)  # beyond the last bound goes to the overflow bucket
    hist.record("a", -1.0)  # negative values clamp to zero
    snapshot = hist.snapshot()
    assert json.loads(json.dumps(snapshot, allow_nan=False)) == snapshot
    assert snapshot["a"]["count"] == 2 and snapshot["b"]["count"] == 1
    assert snapshot["b"]["p99_ms"] == snapshot["b"]["max_ms"] == 1e9
    assert StageHistogram().snapshot() == {}


def test_probe_records_a_blocked_loop():
    async def scenario():
        hist = StageHistogram()
        probe = LoopLagProbe(hist, interval_s=0.01)
        probe.start()
        await asyncio.sleep(0.03)
        time.sleep(0.08)  # block the loop
        await asyncio.sleep(0.03)
        await probe.stop()
        return hist.snapshot()["loop_lag"]

    stats = asyncio.run(scenario())
    assert stats["count"] >= 2
    assert stats["max_ms"] >= 50


def test_probe_never_raises_into_the_loop():
    def bad_clock():
        raise RuntimeError("clock failed")

    async def scenario():
        probe = LoopLagProbe(StageHistogram(), interval_s=0.005, clock=bad_clock)
        probe.start()
        await asyncio.sleep(0.03)
        await probe.stop()  # stop() after the task ended must not raise
        await probe.stop()

    asyncio.run(scenario())


def test_telemetry_flag_defaults_off():
    import argparse

    parser = argparse.ArgumentParser()
    add_telemetry_args(parser)
    defaults = parser.parse_args([])
    assert defaults.telemetry is False and defaults.telemetry_interval == 30.0
    args = parser.parse_args(["--telemetry", "--telemetry-interval", "5"])
    assert args.telemetry is True and args.telemetry_interval == 5.0
