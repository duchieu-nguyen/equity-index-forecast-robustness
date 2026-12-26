"""Audited Newey-West HAC covariance and Wald test with full conditioning diagnostics.

Reuses the verified Bartlett HAC formula from src/evaluation/hypothesis_tests/hac.py
while adding explicit symmetry, positive-semidefiniteness, rank, eigenvalue, and
condition-number diagnostics. Never silently reduces effective degrees of freedom
via pseudoinverse without flagging rank deficiency.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy import stats


def newey_west_covariance(
    X: np.ndarray,
    bandwidth: int,
    demean: bool = True,
) -> np.ndarray:
    """Compute Bartlett-kernel Newey-West long-run covariance matrix Omega_hat."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    T, k = arr.shape
    if T == 0:
        return np.full((k, k), np.nan, dtype=float)

    u = arr - arr.mean(axis=0, keepdims=True) if demean else arr
    L = min(int(bandwidth), max(0, T - 1))

    omega = (u.T @ u) / T
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma = (u[lag:].T @ u[:-lag]) / T
        omega = omega + w * (gamma + gamma.T)
    # Symmetrize floating-point rounding asymmetry
    omega = 0.5 * (omega + omega.T)
    return omega


def covariance_diagnostics(V: np.ndarray, tol: float = 1e-12) -> Dict[str, Any]:
    mat = np.asarray(V, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or not np.all(np.isfinite(mat)):
        return {
            "dim": int(mat.shape[0]) if mat.ndim == 2 else 0,
            "is_symmetric": False,
            "max_asymmetry": float("nan"),
            "min_eig": float("nan"),
            "max_eig": float("nan"),
            "is_psd": False,
            "rank": 0,
            "condition_number": float("inf"),
            "is_full_rank": False,
        }
    dim = mat.shape[0]
    max_asym = float(np.max(np.abs(mat - mat.T)))
    sym = 0.5 * (mat + mat.T)
    eigs = np.linalg.eigvalsh(sym)
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    scale = max(abs(max_eig), 1.0)
    rank = int(np.sum(eigs > tol * scale))
    cond = float(max_eig / min_eig) if (min_eig > tol * scale) else float("inf")
    return {
        "dim": dim,
        "is_symmetric": bool(max_asym <= 1e-10 * scale),
        "max_asymmetry": max_asym,
        "min_eig": min_eig,
        "max_eig": max_eig,
        "is_psd": bool(min_eig >= -1e-10 * scale),
        "rank": rank,
        "condition_number": cond,
        "is_full_rank": bool(rank == dim),
    }


def wald_test(
    theta: np.ndarray,
    cov_theta: np.ndarray,
    R: Optional[np.ndarray] = None,
    r: Optional[np.ndarray] = None,
    allow_pinv_on_rank_deficiency: bool = False,
) -> Dict[str, Any]:
    """Wald test of H0: R @ theta = r with full matrix diagnostics.

    If R is None, tests H0: theta = 0.
    Never silently drops rank: if V_eff = R @ cov_theta @ R.T is singular or
    non-positive-definite, reports status='singular_covariance' (or
    'rank_deficient_pinv' with explicit effective_df when allow_pinv_on_rank_deficiency=True).
    """
    th = np.asarray(theta, dtype=float).ravel()
    cov = np.asarray(cov_theta, dtype=float)
    if R is None:
        R_mat = np.eye(len(th), dtype=float)
    else:
        R_mat = np.asarray(R, dtype=float)
        if R_mat.ndim == 1:
            R_mat = R_mat[None, :]
    q = R_mat.shape[0]
    r_vec = np.zeros(q, dtype=float) if r is None else np.asarray(r, dtype=float).ravel()

    diff = R_mat @ th - r_vec
    V_eff = R_mat @ cov @ R_mat.T
    diag = covariance_diagnostics(V_eff)

    if not np.all(np.isfinite(diff)) or not np.all(np.isfinite(V_eff)):
        return {
            "stat": float("nan"),
            "df": q,
            "effective_df": 0,
            "pvalue": float("nan"),
            "status": "non_finite_input",
            **diag,
        }

    if diag["is_full_rank"] and diag["min_eig"] > 0.0:
        try:
            sol = np.linalg.solve(V_eff, diff)
            stat = float(diff @ sol)
            if stat < 0.0 and stat > -1e-10:
                stat = 0.0
            if stat < 0.0 or not np.isfinite(stat):
                return {
                    "stat": float("nan"),
                    "df": q,
                    "effective_df": diag["rank"],
                    "pvalue": float("nan"),
                    "status": "negative_quadratic_form",
                    **diag,
                }
            pval = float(stats.chi2.sf(stat, df=q))
            return {
                "stat": stat,
                "df": q,
                "effective_df": q,
                "pvalue": pval,
                "status": "ok",
                **diag,
            }
        except np.linalg.LinAlgError:
            pass

    if allow_pinv_on_rank_deficiency and diag["rank"] > 0 and diag["is_psd"]:
        V_inv = np.linalg.pinv(V_eff)
        stat = float(max(0.0, diff @ V_inv @ diff))
        eff_df = int(diag["rank"])
        pval = float(stats.chi2.sf(stat, df=eff_df))
        return {
            "stat": stat,
            "df": q,
            "effective_df": eff_df,
            "pvalue": pval,
            "status": "rank_deficient_pinv",
            **diag,
        }

    return {
        "stat": float("nan"),
        "df": q,
        "effective_df": int(diag["rank"]),
        "pvalue": float("nan"),
        "status": "singular_covariance" if not diag["is_full_rank"] else "non_psd_covariance",
        **diag,
    }

