"""H1: Multi-horizon predictive performance tests (Manuscript Equations 13-15).

Tests H0: E[d_tilde_{m,1D}] = E[d_tilde_{m,5D}] = ... = E[d_tilde_{m,120D}]
using:
1. Asymptotic joint HAC Wald test across bandwidths L in [5, 20, 60, 119].
2. Synchronized moving-block bootstrap (B=4,999, block lengths [20, 40, 60, 80, 120])
   preserving contemporaneous cross-horizon dependence.
3. Optional jointly-resampled-denominator sensitivity check assessing the
   fixed-denominator assumption (estimating MSE_HM,h inside each bootstrap draw).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..bootstrap.mbb import (
    bootstrap_empirical_pvalues,
    draw_moving_block_indices,
    vectorized_bartlett_hac_wald,
)
from .hac_wald import newey_west_covariance, wald_test
from .holm import holm_bonferroni


def build_contrast_matrix(n_horizons: int) -> np.ndarray:
    """Build (K-1) x K contrast matrix comparing consecutive horizons."""
    if n_horizons < 2:
        raise ValueError("H1 multi-horizon test requires at least 2 horizons.")
    R = np.zeros((n_horizons - 1, n_horizons), dtype=float)
    for i in range(n_horizons - 1):
        R[i, i] = -1.0
        R[i, i + 1] = 1.0
    return R


def build_synchronized_matrix(
    panel_df: pd.DataFrame,
    model: str,
    horizons: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Construct synchronized T x K matrices of normalized d_tilde, raw d, and e_hm^2."""
    sub = panel_df[panel_df["model"] == model]
    pivot_d_tilde = []
    pivot_d = []
    pivot_ehm2 = []
    common_dates = None

    per_h = {}
    for hz in horizons:
        g = sub[sub["horizon"] == hz].sort_values("forecast_origin")
        dates = pd.DatetimeIndex(g["forecast_origin"])
        common_dates = dates if common_dates is None else common_dates.intersection(dates)
        per_h[hz] = g.set_index("forecast_origin")

    common_dates = common_dates.sort_values()
    for hz in horizons:
        g = per_h[hz].loc[common_dates]
        yt = g["y_true"].to_numpy(dtype=float)
        yp = g["y_pred"].to_numpy(dtype=float)
        yb = g["y_hm"].to_numpy(dtype=float)
        e_hm2 = (yt - yb) ** 2
        d = e_hm2 - (yt - yp) ** 2
        mse_hm = float(np.mean(e_hm2))
        d_tilde = d / mse_hm if mse_hm > 0.0 else np.full_like(d, np.nan)
        pivot_d_tilde.append(d_tilde)
        pivot_d.append(d)
        pivot_ehm2.append(e_hm2)

    X_tilde = np.column_stack(pivot_d_tilde)
    X_d = np.column_stack(pivot_d)
    X_ehm2 = np.column_stack(pivot_ehm2)
    return X_tilde, X_d, X_ehm2, common_dates


def _vectorized_resampled_denom_bootstrap(
    X_d: np.ndarray,
    X_ehm2: np.ndarray,
    R: np.ndarray,
    idx: np.ndarray,
    bandwidth: int,
    batch_size: int = 256,
) -> np.ndarray:
    """Sensitivity bootstrap that re-estimates MSE_HM,h inside each bootstrap replicate."""
    T, K = X_d.shape
    mse_full = X_ehm2.mean(axis=0)
    theta_hat = X_d.mean(axis=0) / mse_full
    grand_mean = float(theta_hat.mean())
    # Null recentering in raw loss space so E_boot[d_tilde_h] == grand_mean
    X_d_centered = X_d - (theta_hat - grand_mean)[None, :] * X_ehm2

    L = min(int(bandwidth), max(0, T - 1))
    n_boot = idx.shape[0]
    out = np.empty(n_boot, dtype=float)
    for s in range(0, n_boot, int(batch_size)):
        e = min(n_boot, s + int(batch_size))
        db = X_d_centered[idx[s:e]]
        eb = X_ehm2[idx[s:e]]
        mse_b = np.maximum(eb.mean(axis=1), 1e-30)  # (B, K)
        xb = db / mse_b[:, None, :]
        means = xb.mean(axis=1)
        u = xb - means[:, None, :]
        u_t = np.swapaxes(u, 1, 2)
        omega = np.matmul(u_t, u) / T
        for lag in range(1, L + 1):
            w = 1.0 - lag / (L + 1.0)
            gamma = np.matmul(u_t[:, :, lag:], u[:, :-lag, :]) / T
            omega += w * (gamma + np.swapaxes(gamma, 1, 2))
        omega = 0.5 * (omega + np.swapaxes(omega, 1, 2))
        cov_means = omega / T
        r_diff = means @ R.T
        v_eff = np.matmul(np.matmul(R[None, :, :], cov_means), R.T[None, :, :])
        try:
            sol = np.linalg.solve(v_eff, r_diff[..., None])[..., 0]
            stats_chunk = np.sum(r_diff * sol, axis=1)
        except np.linalg.LinAlgError:
            stats_chunk = np.empty(e - s, dtype=float)
            for j in range(e - s):
                stats_chunk[j] = float(r_diff[j] @ np.linalg.pinv(v_eff[j]) @ r_diff[j])
        out[s:e] = np.maximum(0.0, stats_chunk)
    return out


def run_h1_suite(
    panel_df: pd.DataFrame,
    models: List[str],
    horizons: List[str],
    bandwidths: List[int],
    baseline_bandwidth: int,
    block_lengths: List[int],
    n_boot: int,
    boot_seed: int,
    pvalue_convention: str = "finite_mc",
    batch_size: int = 256,
    alpha: float = 0.05,
    resample_denominator_sensitivity: bool = False,
    precomputed_indices: Optional[Dict[int, np.ndarray]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, np.ndarray]]:
    """Run H1 asymptotic HAC Wald and synchronized moving-block bootstrap across all models."""
    R = build_contrast_matrix(len(horizons))
    hac_rows: List[Dict[str, Any]] = []
    boot_rows: List[Dict[str, Any]] = []

    # Cache synchronized matrices per model
    model_data = {}
    T_common = None
    for m in models:
        X_tilde, X_d, X_ehm2, dates = build_synchronized_matrix(panel_df, m, horizons)
        model_data[m] = (X_tilde, X_d, X_ehm2, dates)
        if T_common is None:
            T_common = X_tilde.shape[0]

    # 1. Asymptotic HAC Wald across all bandwidths
    for L in bandwidths:
        spec_rows = []
        for m in models:
            X_tilde, _, _, _ = model_data[m]
            T = X_tilde.shape[0]
            theta = X_tilde.mean(axis=0)
            omega = newey_west_covariance(X_tilde, bandwidth=L, demean=True)
            cov_theta = omega / T
            wt = wald_test(theta, cov_theta, R=R)
            spec_rows.append({
                "family": f"H1_HAC_L{L}",
                "model": m,
                "bandwidth": int(L),
                "n_origins": int(T),
                "n_horizons": len(horizons),
                "wald_stat": wt["stat"],
                "df": wt["df"],
                "effective_df": wt["effective_df"],
                "raw_p": wt["pvalue"],
                "status": wt["status"],
                "is_symmetric": wt["is_symmetric"],
                "is_psd": wt["is_psd"],
                "min_eig": wt["min_eig"],
                "condition_number": wt["condition_number"],
                "denominator_assumption": "fixed_full_holdout_mse_hm",
            })
        df_spec = pd.DataFrame(spec_rows)
        adj, rej = holm_bonferroni(df_spec["raw_p"].to_numpy(dtype=float), alpha=alpha)
        df_spec["holm_p"] = adj
        df_spec["holm_reject"] = rej
        hac_rows.extend(df_spec.to_dict(orient="records"))

    # 2. Synchronized moving-block bootstrap (with matched indices per block length)
    indices_cache: Dict[int, np.ndarray] = dict(precomputed_indices or {})
    for b in block_lengths:
        if b not in indices_cache:
            # Deterministic stream per block length
            seed_b = int(boot_seed) if b == block_lengths[0] and boot_seed == 42 else int(boot_seed) + int(b)
            # In legacy reproduction mode (boot_seed == 42), legacy sequence_inference used seed=42 for every b
            if int(boot_seed) == 42 and pvalue_convention == "legacy":
                seed_b = 42
            indices_cache[b] = draw_moving_block_indices(T_common, block_length=b, n_boot=n_boot, seed=seed_b)

        idx = indices_cache[b]
        spec_rows = []
        for m in models:
            X_tilde, X_d, X_ehm2, _ = model_data[m]
            T = X_tilde.shape[0]
            theta = X_tilde.mean(axis=0)
            omega = newey_west_covariance(X_tilde, bandwidth=baseline_bandwidth, demean=True)
            wt = wald_test(theta, omega / T, R=R)
            obs_stat = wt["stat"]

            if not np.isfinite(obs_stat):
                spec_rows.append({
                    "family": f"H1_BOOT_b{b}_L{baseline_bandwidth}",
                    "model": m,
                    "block_length": int(b),
                    "bandwidth": int(baseline_bandwidth),
                    "n_boot": int(n_boot),
                    "boot_seed": int(boot_seed),
                    "wald_stat": obs_stat,
                    "exceedances": 0,
                    "raw_p": float("nan"),
                    "raw_p_finite_mc": float("nan"),
                    "raw_p_legacy": float("nan"),
                    "resampled_denom_p": float("nan"),
                    "status": wt["status"],
                })
                continue

            centered = X_tilde - theta[None, :] + float(theta.mean())
            boot_stats = vectorized_bartlett_hac_wald(
                centered_X=centered,
                R=R,
                idx=idx,
                bandwidth=baseline_bandwidth,
                batch_size=batch_size,
            )
            exc = int(np.sum(boot_stats >= obs_stat))
            p_info = bootstrap_empirical_pvalues(exc, n_boot=n_boot, convention=pvalue_convention)

            resamp_p = float("nan")
            if resample_denominator_sensitivity:
                rd_stats = _vectorized_resampled_denom_bootstrap(
                    X_d=X_d,
                    X_ehm2=X_ehm2,
                    R=R,
                    idx=idx,
                    bandwidth=baseline_bandwidth,
                    batch_size=batch_size,
                )
                rd_exc = int(np.sum(rd_stats >= obs_stat))
                resamp_p = bootstrap_empirical_pvalues(rd_exc, n_boot=n_boot, convention=pvalue_convention)["pvalue"]

            spec_rows.append({
                "family": f"H1_BOOT_b{b}_L{baseline_bandwidth}",
                "model": m,
                "block_length": int(b),
                "bandwidth": int(baseline_bandwidth),
                "n_boot": int(n_boot),
                "boot_seed": int(boot_seed),
                "wald_stat": float(obs_stat),
                "exceedances": p_info["exceedances"],
                "raw_p": p_info["pvalue"],
                "raw_p_finite_mc": p_info["pvalue_finite_mc"],
                "raw_p_legacy": p_info["pvalue_legacy"],
                "resampled_denom_p": resamp_p,
                "status": "ok",
            })

        df_spec = pd.DataFrame(spec_rows)
        adj, rej = holm_bonferroni(df_spec["raw_p"].to_numpy(dtype=float), alpha=alpha)
        df_spec["holm_p"] = adj
        df_spec["holm_reject"] = rej
        # Also compute Holm for legacy p-value for transparent comparison
        adj_leg, rej_leg = holm_bonferroni(df_spec["raw_p_legacy"].to_numpy(dtype=float), alpha=alpha)
        df_spec["holm_p_legacy"] = adj_leg
        df_spec["holm_reject_legacy"] = rej_leg
        boot_rows.extend(df_spec.to_dict(orient="records"))

    return pd.DataFrame(hac_rows), pd.DataFrame(boot_rows), indices_cache

