"""Vectorized Künsch moving-block bootstrap (reused and audited from sequence_inference.py).

Guarantees:
- Consecutive moving blocks sampled with replacement from [0, T - b] inclusive.
- Final block truncated cleanly to exact length T.
- Memory-safe batch processing (never allocates all B x T x K replicates at once).
- Deterministic numpy Generator seeded with explicit integer seed.
- Reports BOTH finite-sample Monte Carlo p-value (exceedances + 1)/(B + 1) AND
  legacy p-value (exceedances / B) so legacy V2 reproduction and V3 production
  conventions are transparent and auditable.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def draw_moving_block_indices(
    T: int,
    block_length: int,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Generate (n_boot, T) integer index matrix for Künsch moving-block bootstrap."""
    b = max(1, min(int(block_length), int(T)))
    n_blocks = int(np.ceil(T / b))
    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, T - b + 1, size=(int(n_boot), n_blocks))
    offsets = np.arange(b)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(int(n_boot), n_blocks * b)[:, :T]
    return idx


def bootstrap_empirical_pvalues(
    exceedances: int,
    n_boot: int,
    convention: str = "finite_mc",
) -> Dict[str, float]:
    """Compute both finite-sample (exceedances+1)/(B+1) and legacy exceedances/B p-values."""
    exc = int(exceedances)
    B = int(n_boot)
    p_finite = (exc + 1.0) / (B + 1.0) if B > 0 else float("nan")
    p_legacy = exc / float(B) if B > 0 else float("nan")
    p_primary = p_legacy if convention == "legacy" else p_finite
    return {
        "exceedances": exc,
        "n_boot": B,
        "pvalue": float(p_primary),
        "pvalue_finite_mc": float(p_finite),
        "pvalue_legacy": float(p_legacy),
    }


def vectorized_bartlett_hac_wald(
    centered_X: np.ndarray,
    R: np.ndarray,
    idx: np.ndarray,
    bandwidth: int,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute batched moving-block bootstrap Wald statistics with re-estimated Bartlett HAC.

    Exact vectorized equivalent of newey_west_covariance + wald_test per bootstrap draw.
    """
    X = np.asarray(centered_X, dtype=float)
    T, K = X.shape
    L = min(int(bandwidth), max(0, T - 1))
    n_boot = idx.shape[0]
    out = np.empty(n_boot, dtype=float)

    for s in range(0, n_boot, int(batch_size)):
        e = min(n_boot, s + int(batch_size))
        xb = X[idx[s:e]]  # (B_chunk, T, K)
        means = xb.mean(axis=1)  # (B_chunk, K)
        u = xb - means[:, None, :]
        u_t = np.swapaxes(u, 1, 2)  # (B_chunk, K, T)
        omega = np.matmul(u_t, u) / T
        for lag in range(1, L + 1):
            w = 1.0 - lag / (L + 1.0)
            gamma = np.matmul(u_t[:, :, lag:], u[:, :-lag, :]) / T
            omega += w * (gamma + np.swapaxes(gamma, 1, 2))
        omega = 0.5 * (omega + np.swapaxes(omega, 1, 2))

        cov_means = omega / T
        r_diff = means @ R.T  # (B_chunk, q)
        # v_eff = R @ cov_means @ R.T via BLAS matmul
        v_eff = np.matmul(np.matmul(R[None, :, :], cov_means), R.T[None, :, :])
        # Solve batched; fall back per-draw to pinv only if singular
        try:
            sol = np.linalg.solve(v_eff, r_diff[..., None])[..., 0]
            stats_chunk = np.sum(r_diff * sol, axis=1)
        except np.linalg.LinAlgError:
            stats_chunk = np.empty(e - s, dtype=float)
            for j in range(e - s):
                try:
                    stats_chunk[j] = float(r_diff[j] @ np.linalg.solve(v_eff[j], r_diff[j]))
                except np.linalg.LinAlgError:
                    stats_chunk[j] = float(r_diff[j] @ np.linalg.pinv(v_eff[j]) @ r_diff[j])
        out[s:e] = np.maximum(0.0, stats_chunk)

    return out

