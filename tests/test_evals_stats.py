"""Tests for evals.stats against simple reference implementations."""

import itertools
import math

import numpy as np
import pytest

from evals import stats


def test_bootstrap_delta_and_ci_contain_truth():
    rng = np.random.default_rng(1)
    b = rng.normal(0, 1, 300)
    a = b + 0.5 + rng.normal(0, 0.3, 300)
    r = stats.paired_bootstrap(a, b, 1000, seed=3)
    assert r.delta == pytest.approx(np.mean(a - b))
    assert r.ci_low < 0.5 < r.ci_high
    assert r.p_value < 0.01
    assert stats.paired_bootstrap(a, b, 1000, seed=3) == r  # seeded


def test_bootstrap_null_is_not_significant():
    rng = np.random.default_rng(2)
    x = rng.normal(size=200)
    y = x + rng.normal(0, 1, 200) * 0.0 + np.where(np.arange(200) % 2, 0.1, -0.1)
    assert stats.paired_bootstrap(x, y, 1000).p_value > 0.05


def test_cluster_bootstrap_is_wider_with_correlated_groups():
    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(10), 30)
    d = np.repeat(rng.normal(0, 1, 10), 30) + rng.normal(0, 0.1, 300)
    plain = stats.paired_bootstrap(d, np.zeros(300), 1000)
    clus = stats.paired_bootstrap(d, np.zeros(300), 1000, groups=groups.tolist())
    assert clus.n_groups == 10
    assert (clus.ci_high - clus.ci_low) > 2 * (plain.ci_high - plain.ci_low)


def test_holm_matches_reference():
    p = [0.01, 0.04, 0.03, 0.005]
    # reference: sort ascending, multiply by (m - rank), cumulative max
    order = sorted(range(4), key=lambda i: p[i])
    ref, run = [0.0] * 4, 0.0
    for rank, i in enumerate(order):
        run = max(run, (4 - rank) * p[i])
        ref[i] = min(1.0, run)
    assert stats.holm(p) == pytest.approx(ref)
    assert stats.holm([0.5]) == [0.5]


def test_wilson_known_value():
    lo, hi = stats.wilson_ci(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)
    assert stats.wilson_ci(0, 10)[0] == pytest.approx(0.0, abs=1e-12)


def test_mcnemar_exact_matches_binomial():
    a = [1] * 9 + [0] * 1 + [1] * 5
    b = [0] * 9 + [1] * 1 + [1] * 5
    r = stats.mcnemar_exact(a, b)
    assert (r["only_system"], r["only_control"]) == (9, 1)
    expected = min(1.0, 2 * (1 + 10) / 2**10)
    assert r["p_value"] == pytest.approx(expected)
    assert stats.mcnemar_exact([1, 0], [1, 0])["p_value"] == 1.0


def test_permutation_matches_exhaustive_enumeration():
    d = np.array([0.5, 0.7, 0.2, 0.9, 0.4, 0.6])
    obs = abs(d.mean())
    flips = [abs((np.array(s) * d).mean()) for s in itertools.product([-1, 1], repeat=len(d))]
    exact = sum(f >= obs - 1e-12 for f in flips) / len(flips)  # = 2 / 64
    p = stats.permutation_test(d, np.zeros_like(d), n_resamples=20000, seed=0)
    assert exact == pytest.approx(2 / 64)
    assert p == pytest.approx(exact, abs=0.01)


def test_min_detectable_effect():
    # (1.96 + 0.8416) * sd / sqrt(n)
    assert stats.min_detectable_effect(2.0, 100) == pytest.approx(2.8016 * 2 / 10, abs=1e-3)
    assert stats.min_detectable_effect(1.0, 400) == pytest.approx(stats.min_detectable_effect(1.0, 100) / 2)
    assert not math.isnan(stats.min_detectable_effect(1.0, 5, alpha=0.01, power=0.9))


def test_ratio_bootstrap_is_corpus_ratio_and_matches_mean_with_equal_weights():
    # control 1+0+6 = 7 errors, system 1+0+0 = 1 error, 3+3+20 = 26 reference words
    ctl, sysm, w = [1, 0, 6], [1, 0, 0], [3, 3, 20]
    r = stats.paired_ratio_bootstrap(ctl, sysm, w, 200)
    assert r.delta == pytest.approx((sum(ctl) - sum(sysm)) / sum(w))
    eq = stats.paired_ratio_bootstrap([1, 4, 2, 0], [0, 1, 2, 3], [5, 5, 5, 5], 300, seed=3)
    ref = stats.paired_bootstrap([0.2, 0.8, 0.4, 0.0], [0.0, 0.2, 0.4, 0.6], 300, seed=3)
    assert (eq.delta, eq.ci_low, eq.ci_high) == pytest.approx(
        (ref.delta, ref.ci_low, ref.ci_high)
    )  # p differs only by float ties at 0
