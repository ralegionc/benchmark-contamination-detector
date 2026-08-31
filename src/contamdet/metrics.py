"""Evaluation: how well does a signal separate memorised items from unseen ones?

AUROC is computed from ranks (Mann-Whitney U) rather than via sklearn, because
sklearn drags in pandas -> pyarrow, which cannot share a process with torch on
this machine.
"""
from __future__ import annotations

import numpy as np


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a random positive scores above a random negative). Ties count a half."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    both = np.concatenate([pos, neg])
    ranks = _rankdata(both)
    r_pos = ranks[: len(pos)].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1, dtype=float)
    # average ranks within tied groups
    s = a[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks


def auroc_ci(pos, neg, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI, resampling both groups independently."""
    rng = np.random.default_rng(seed)
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        p = rng.choice(pos, size=len(pos), replace=True)
        n = rng.choice(neg, size=len(neg), replace=True)
        boots[b] = auroc(p, n)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return auroc(pos, neg), float(lo), float(hi)


def permutation_p(pos, neg, n_perm: int = 5000, seed: int = 0) -> float:
    """Two-sided p-value for AUROC != 0.5 by shuffling group labels."""
    rng = np.random.default_rng(seed)
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    obs = abs(auroc(pos, neg) - 0.5)
    both = np.concatenate([pos, neg])
    k = len(pos)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(both)
        if abs(auroc(both[:k], both[k:]) - 0.5) >= obs:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def bootstrap_mean_diff(pos, neg, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    d = np.empty(n_boot)
    for b in range(n_boot):
        d[b] = rng.choice(pos, len(pos), True).mean() - rng.choice(neg, len(neg), True).mean()
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return float(pos.mean() - neg.mean()), float(lo), float(hi)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for a proportion (used for accuracy)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - h) / d), float((c + h) / d)
