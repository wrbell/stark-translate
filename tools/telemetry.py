"""Opt-in stage latency histograms and an asyncio event-loop lag probe.

Pure module: no model, audio or network imports. The live pipeline uses it only
when started with ``--telemetry``; it never changes captions or timing decisions.

Percentiles come from fixed log-spaced buckets, not a reservoir: memory is
bounded, recording is O(log n) and deterministic, and a 24-hour soak cannot
drop the tail. A reported percentile is the upper bound of its bucket (clamped
to the observed max), so it is at most BUCKET_FACTOR above the true value.
"""

from __future__ import annotations

import asyncio
import bisect
import math
import threading
import time
from collections.abc import Callable
from typing import Any

BUCKET_FACTOR = 1.25
_FIRST_BOUND_MS = 0.05
_LAST_BOUND_MS = 120_000.0
_BOUNDS: list[float] = []
_bound = _FIRST_BOUND_MS
while _bound < _LAST_BOUND_MS:
    _BOUNDS.append(_bound)
    _bound *= BUCKET_FACTOR
_BOUNDS.append(_bound)  # the last bucket's upper bound; larger values overflow


class _Stage:
    __slots__ = ("count", "counts", "peak", "total")

    def __init__(self) -> None:
        self.counts = [0] * (len(_BOUNDS) + 1)  # last slot: overflow
        self.count = 0
        self.total = 0.0
        self.peak = 0.0


class StageHistogram:
    """Durations in ms per stage name. Safe to call from executor threads."""

    def __init__(self) -> None:
        self._stages: dict[str, _Stage] = {}
        self._lock = threading.Lock()

    def record(self, stage: str, ms: float) -> None:
        ms = max(0.0, float(ms))
        index = bisect.bisect_left(_BOUNDS, ms)
        with self._lock:
            entry = self._stages.get(stage)
            if entry is None:
                entry = self._stages[stage] = _Stage()
            entry.counts[index] += 1
            entry.count += 1
            entry.total += ms
            entry.peak = max(entry.peak, ms)

    @staticmethod
    def _percentile(entry: _Stage, p: float) -> float:
        target = max(1, math.ceil(p * entry.count))
        seen = 0
        for index, n in enumerate(entry.counts):
            seen += n
            if seen >= target:
                upper = _BOUNDS[index] if index < len(_BOUNDS) else entry.peak
                return min(upper, entry.peak)
        return entry.peak

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                name: {
                    "count": e.count,
                    "sum_ms": round(e.total, 3),
                    "max_ms": e.peak,
                    "p50_ms": self._percentile(e, 0.5),
                    "p95_ms": self._percentile(e, 0.95),
                    "p99_ms": self._percentile(e, 0.99),
                }
                for name, e in self._stages.items()
            }


class LoopLagProbe:
    """Sleeps ``interval_s`` and records how late each wake-up is, as "loop_lag"."""

    def __init__(
        self,
        histogram: StageHistogram,
        interval_s: float = 0.1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._histogram = histogram
        self._interval = interval_s
        self._clock = clock
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _run(self) -> None:
        try:
            while True:
                expected = self._clock() + self._interval
                await asyncio.sleep(self._interval)
                self._histogram.record("loop_lag", (self._clock() - expected) * 1000.0)
        except asyncio.CancelledError:
            raise
        except Exception:  # a probe must never disturb the pipeline
            return


def add_telemetry_args(parser: Any) -> None:
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Opt in: log event-loop lag and per-stage latency histograms to the diagnostics file",
    )
    parser.add_argument(
        "--telemetry-interval",
        type=float,
        default=30.0,
        help="Seconds between telemetry lines (default: 30)",
    )
