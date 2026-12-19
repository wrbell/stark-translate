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
