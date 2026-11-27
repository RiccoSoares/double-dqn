"""Paired tests over seeds (SPEC.md §9.1, §9.4)."""
import itertools
import math

import numpy as np


def wilcoxon_exact_greater(d):
    """One-sided exact Wilcoxon signed-rank p-value for H1: median(d) > 0, by enumerating all 2^n sign patterns.

    Zeros are dropped; ties in |d| get average ranks."""
    d = np.asarray([x for x in d if x != 0 and not math.isnan(x)], dtype=float)
    n = len(d)
    if n == 0:
        return float('nan')
    ranks = _avg_ranks(np.abs(d))
    w_obs = ranks[d > 0].sum()
    count = 0
    total = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(r for r, s in zip(ranks, signs) if s)
        count += w >= w_obs - 1e-12
        total += 1
    return count / total


def _avg_ranks(x):
    order = np.argsort(x)
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def t_ci(x, level=0.95):
    """Mean and two-sided t confidence interval."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, float('nan'), float('nan')
    h = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return m, m - h, m + h


def wilson(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)      # clamp float error at p = 0 or 1
