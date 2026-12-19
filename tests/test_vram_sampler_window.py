"""VramSampler.mark() and window(): a slice of the running samples, no second thread."""

from __future__ import annotations

from scripts.benchmarks.vram_sampler import VramSampler


def _sampler(values):
    s = VramSampler()
    s._samples = list(values)
    return s


def test_mark_is_the_count_of_samples_so_far():
    s = _sampler([1, 2, 3])
    assert s.mark() == 3
    s._samples.append(4)
    assert s.mark() == 4


def test_window_reports_max_median_and_count_between_marks():
    s = _sampler([100, 900, 300, 500, 200])
    w = s.window(1, 4)  # 900, 300, 500
    assert w == {"max_mib": 900, "max_gb": 0.88, "n_samples": 3, "median_mib": 500}


def test_window_to_the_end_and_empty_window():
    s = _sampler([10, 20, 30])
    assert s.window(1)["n_samples"] == 2 and s.window(1)["max_mib"] == 30
    assert s.window(3) == {"max_mib": 0, "max_gb": 0.0, "n_samples": 0, "median_mib": 0}


class _FakeProc:
    def __init__(self, lines, returncode=None):
        self.stdout = iter(lines)
        self.returncode = returncode
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def test_lms_mode_parses_lines_counts_garbage_and_reports_health(monkeypatch):
    import scripts.benchmarks.vram_sampler as vs

    proc = _FakeProc([b"216\n", b"3100\n", b"garbage\n", b"\n", b"2900\n"])
    seen = {}

    def fake_popen(cmd, **kw):
        seen["cmd"] = cmd
        return proc

    monkeypatch.setattr(vs.subprocess, "Popen", fake_popen)
    s = VramSampler(interval_s=0.2)
    s.start()
    s._thread.join(timeout=2)
    r = s.stop()
    assert "-lms" in seen["cmd"] and seen["cmd"][seen["cmd"].index("-lms") + 1] == "200"
    assert r["n_samples"] == 3 and r["max_mib"] == 3100 and r["median_mib"] == 2900
    assert r["n_failed"] == 1 and r["mode"] == "lms" and r["interval_s"] == 0.2
    assert r["elapsed_s"] >= 0 and r["expected_samples"] >= 0
    assert proc.terminated is True
    assert s.last_result == r


def test_window_in_lms_mode_has_health_keys(monkeypatch):
    import scripts.benchmarks.vram_sampler as vs

    monkeypatch.setattr(vs.subprocess, "Popen", lambda cmd, **kw: _FakeProc([b"100\n", b"200\n"]))
    s = VramSampler(interval_s=0.2)
    s.start()
    s._thread.join(timeout=2)
    m0 = s.mark()
    s._samples.append(900)
    w = s.window(m0, s.mark())
    s.stop()
    assert w["n_samples"] == 1 and w["max_mib"] == 900
    assert w["mode"] == "lms" and "expected_samples" in w and "n_failed" in w


def test_falls_back_to_poll_when_nvidia_smi_cannot_start(monkeypatch):
    import scripts.benchmarks.vram_sampler as vs

    def boom(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(vs.subprocess, "Popen", boom)
    reads = iter([500, 700, 0])
    monkeypatch.setattr(vs, "nvidia_smi_used_mib", lambda i=0: next(reads, 600))
    s = VramSampler(interval_s=0.01)
    s.start()
    import time

    time.sleep(0.15)
    r = s.stop()
    assert r["mode"] == "poll" and r["n_samples"] >= 2 and r["max_mib"] == 700
    assert r["n_failed"] >= 1
