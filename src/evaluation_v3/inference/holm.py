"""Audited Holm-Bonferroni step-down multiple-testing correction.

Preserves exact family size m (never drops failed/NaN tests to inflate significance).
Matches statsmodels.stats.multitest.multipletests(pvals, method='holm') on all finite inputs.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def holm_bonferroni(
    pvalues: Sequence[float],
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Holm step-down adjusted p-values and rejection indicators.

    Invalid / NaN p-values are treated conservatively: they retain NaN as their
    adjusted p-value and reject=False, while STILL counting toward family size m
    so valid tests never gain artificial power from dropped/failed tests.
    """
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float), np.array([], dtype=bool)

    valid_mask = np.isfinite(p) & (p >= 0.0) & (p <= 1.0)
    adj = np.full(m, np.nan, dtype=float)
    reject = np.zeros(m, dtype=bool)

    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        return adj, reject

    # Sort valid p-values ascending; multiplier uses FULL family size m (conservative)
    order_local = np.argsort(p[valid_idx], kind="mergesort")
    sorted_idx = valid_idx[order_local]
    sorted_p = p[sorted_idx]

    running_max = 0.0
    for rank, (orig_i, pv) in enumerate(zip(sorted_idx, sorted_p)):
        mult = m - rank
        val = min(1.0, float(pv) * mult)
        running_max = max(running_max, val)
        adj[orig_i] = running_max
        reject[orig_i] = bool(running_max <= alpha)

    return adj, reject

