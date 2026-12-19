"""vram_sampler.py — continuous nvidia-smi sampling.

Extracted from ``bench_translate_t1_t4.py`` so multiple benchmarks (translation,
STT) can share one source of truth.

Why not ``torch.cuda.max_memory_allocated()``? It misses bnb scratch and the
bf16 PLE embeddings on Gemma 4, and is useless for out-of-process processes
(llama-server). End-of-run nvidia-smi misses transient KV-cache peaks that
shrink back. Continuous sampling at a fixed interval catches both.
"""

from __future__ import annotations

import statistics
import subprocess
import threading
import time


def nvidia_smi_used_mib(gpu_index: int = 0) -> int:
    """Total VRAM used on a single GPU in MiB. Returns 0 on any error."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu_index),
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return int(out.decode().strip().splitlines()[0])
    except Exception:
        return 0


class VramSampler:
    """Samples nvidia-smi at a fixed interval, tracking the samples and their health.

    Mode ``lms`` (default): one long-running ``nvidia-smi -lms`` child process; a reader thread
    parses its lines. A blocking ``readline`` releases the GIL and nvidia-smi keeps its own cadence,
    so a busy Python process does not drop samples. If the child cannot start, mode ``poll`` runs one
    ``nvidia-smi`` per interval in a thread (the old behavior).

    Use as a context manager *or* explicit start/stop pair:

        with VramSampler() as sampler:
            ...
        result = sampler.last_result   # populated by __exit__

    or:

        sampler = VramSampler(interval_s=0.5)
        sampler.start()
        ...
        result = sampler.stop()

    Result dict keys: ``max_mib``, ``max_gb``, ``n_samples``, ``median_mib``. After ``start()`` the
    ``stop()`` result and a ``window()`` between two ``mark()`` calls also hold the health keys
    ``n_failed``, ``elapsed_s``, ``interval_s``, ``expected_samples`` and ``mode``.
    """

    def __init__(self, interval_s: float = 1.0, gpu_index: int = 0):
        self._interval = float(interval_s)
        self._gpu_index = gpu_index
        self._max_mib = 0
        self._samples: list[int] = []
        self._n_failed = 0
        self._mode = "lms"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None
        self._t0: float | None = None
        self._marks: dict[int, tuple[int, float]] = {}  # mark id -> (sample index, time)
        self.last_result: dict | None = None

    def _add(self, m: int) -> None:
        self._samples.append(m)
        if m > self._max_mib:
            self._max_mib = m

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            m = nvidia_smi_used_mib(self._gpu_index)
            if m > 0:
                self._add(m)
            else:
                self._n_failed += 1
            self._stop.wait(self._interval)

    def _read_loop(self, proc: subprocess.Popen) -> None:
        for raw in proc.stdout:  # blocking read: releases the GIL
            line = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
            line = line.strip()
            if not line:
                continue
            try:
                m = int(line.splitlines()[0])
            except ValueError:
                m = 0
            if m > 0:
                self._add(m)
            else:
                self._n_failed += 1

    def start(self) -> None:
        self._t0 = time.monotonic()
        try:
            self._proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    "-i",
                    str(self._gpu_index),
                    "-lms",
                    str(max(1, round(self._interval * 1000))),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            self._mode = "lms"
            target = self._read_loop
            args: tuple = (self._proc,)
        except (OSError, ValueError):
            self._proc = None
            self._mode = "poll"
            target = self._poll_loop
            args = ()
        self._thread = threading.Thread(target=target, args=args, daemon=True)
        self._thread.start()

    def _stop_child(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is not None and proc.returncode != 0:
            self._n_failed += 1  # the child died before we asked it to stop
        try:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        except Exception:
            pass

    @staticmethod
    def _summary(samples: list[int]) -> dict:
        peak = max(samples) if samples else 0
        return {
            "max_mib": peak,
            "max_gb": round(peak / 1024, 2),
            "n_samples": len(samples),
            "median_mib": int(statistics.median(samples)) if samples else 0,
        }

    def _health(self, elapsed: float, n_failed: int) -> dict:
        return {
            "n_failed": n_failed,
            "elapsed_s": round(elapsed, 3),
            "interval_s": self._interval,
            # a real elapsed time expects at least one sample, so a stall (0 samples) cannot read as dense
            "expected_samples": max(1, int(elapsed / self._interval)) if self._interval > 0 and elapsed > 0 else 0,
            "mode": self._mode,
        }

    def mark(self) -> int:
        """Record the sample count and time now. Returns the mark id: pass two ids to ``window``."""
        mark_id = len(self._marks) + 1
        self._marks[mark_id] = (len(self._samples), time.monotonic())
        return mark_id

    def window(self, start: int, end: int | None = None) -> dict:
        """Result dict (same keys as ``stop``) for the samples taken between two marks.

        ``start`` and ``end`` are ids from ``mark()``; ``end=None`` means up to now. Each mark keeps
        its own time, so two marks with no sample between them still give the real elapsed time.
        Health keys are added when both ends have a time. The ``n_failed`` count is the whole run's,
        as failures have no position.
        """
        i0, t0 = self._marks[start]
        if end is None:
            i1, t1 = len(self._samples), time.monotonic()
        else:
            i1, t1 = self._marks[end]
        out = self._summary(self._samples[i0:i1])
        if self._t0 is not None:
            out.update(self._health(t1 - t0, self._n_failed))
        return out

    def stop(self) -> dict:
        self._stop.set()
        self._stop_child()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        result = self._summary(self._samples)
        if self._t0 is not None:
            result.update(self._health(time.monotonic() - self._t0, self._n_failed))
        self.last_result = result
        return result

    def __enter__(self) -> VramSampler:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
