"""Statistics for paired system comparisons. numpy plus the standard library.

scipy is not used: tests/conftest.py replaces it with a mock, and the two
functions needed (normal quantile, exact binomial) are short.

Convention: every paired function takes `a` (system) and `b` (control) and
reports a - b. A positive delta means the system scores higher.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_NORM = NormalDist()


@dataclass(frozen=True)
class BootstrapResult:
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int
    n_groups: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def paired_bootstrap(
    a,
    b,
    n_resamples: int = 2000,
    seed: int = 0,
    groups=None,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Paired bootstrap of mean(a - b).

    With `groups` (for example a sermon id per segment) the resampling unit is
    the group (cluster bootstrap); each draw is the mean of the drawn groups'
    segments. The p-value is two-sided: 2 * min(P(d* <= 0), P(d* >= 0)), with
    a +1 correction so it is never 0.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = d.size
    if n == 0:
        raise ValueError("no segments")
    if groups is None:
        sums, counts = d, np.ones(n)
    else:
        if len(groups) != n:
            raise ValueError("groups must have one key per segment")
        keys: dict = {}
        idx = np.array([keys.setdefault(g, len(keys)) for g in groups])
        sums = np.bincount(idx, weights=d, minlength=len(keys))
        counts = np.bincount(idx, minlength=len(keys)).astype(float)
    m = sums.size
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, m, size=(n_resamples, m))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    p_le = (np.sum(boot <= 0) + 1) / (n_resamples + 1)
    p_ge = (np.sum(boot >= 0) + 1) / (n_resamples + 1)
    p = float(min(1.0, 2 * min(p_le, p_ge)))
    return BootstrapResult(float(d.mean()), float(lo), float(hi), p, n, m)


def paired_ratio_bootstrap(
    num_a,
    num_b,
    den,
    n_resamples: int = 2000,
    seed: int = 0,
    groups=None,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Paired bootstrap of sum(num_a) / sum(den) - sum(num_b) / sum(den).

    For corpus WER: `num` is the word errors per segment, `den` the reference words. The
    resampling unit is the segment, or the group when `groups` is set. Same convention and
    p-value as `paired_bootstrap`. With every `den` equal it matches the mean-based result.
    """
    na, nb, w = (np.asarray(x, dtype=float) for x in (num_a, num_b, den))
    n = w.size
    if n == 0:
        raise ValueError("no segments")
    if groups is None:
        idx, m = np.arange(n), n
    else:
        if len(groups) != n:
            raise ValueError("groups must have one key per segment")
        keys: dict = {}
        idx = np.array([keys.setdefault(g, len(keys)) for g in groups])
        m = len(keys)
    sa, sb, sw = (np.bincount(idx, weights=x, minlength=m) for x in (na, nb, w))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, m, size=(n_resamples, m))
    total = sw[draws].sum(axis=1)
    diff = sa[draws].sum(axis=1) - sb[draws].sum(axis=1)
    boot = np.divide(diff, total, out=np.zeros(n_resamples), where=total > 0)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    p_le = (np.sum(boot <= 0) + 1) / (n_resamples + 1)
    p_ge = (np.sum(boot >= 0) + 1) / (n_resamples + 1)
    p = float(min(1.0, 2 * min(p_le, p_ge)))
    delta = float((na.sum() - nb.sum()) / w.sum()) if w.sum() > 0 else 0.0
    return BootstrapResult(delta, float(lo), float(hi), p, n, m)


def holm(p_values) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n <= 0:
        raise ValueError("n must be positive")
    z = _NORM.inv_cdf(1 - alpha / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def _binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided p for k of n under p = 0.5: min(1, 2 * P(X <= min(k, n - k)))."""
    if n == 0:
        return 1.0
    low = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(low + 1)) / 2**n
    return min(1.0, 2 * tail)


def mcnemar_exact(a_ok, b_ok) -> dict:
    """Exact McNemar test for paired binary outcomes (two-sided binomial)."""
    a_ok = np.asarray(a_ok, dtype=bool)
    b_ok = np.asarray(b_ok, dtype=bool)
    only_a = int(np.sum(a_ok & ~b_ok))
    only_b = int(np.sum(~a_ok & b_ok))
    disc = only_a + only_b
    p = _binom_two_sided(only_a, disc)
    return {"only_system": only_a, "only_control": only_b, "p_value": p}


def permutation_test(a, b, n_resamples: int = 10000, seed: int = 0) -> float:
    """Approximate randomization (paired sign-flip) two-sided p-value for mean(a - b)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, d.size))
    stat = np.abs((signs * d).mean(axis=1))
    return float((np.sum(stat >= abs(d.mean()) - 1e-12) + 1) / (n_resamples + 1))


def min_detectable_effect(deltas_sd: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest mean paired difference detectable at `alpha` (two-sided) and `power`.

    Normal approximation: (z_{1-alpha/2} + z_power) * sd / sqrt(n).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    z = _NORM.inv_cdf(1 - alpha / 2) + _NORM.inv_cdf(power)
    return float(z * deltas_sd / np.sqrt(n))
