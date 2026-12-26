"""H2: Conditional Predictive Ability (GW-CPA-type) and Horizon-Regime Interaction.

Implements Manuscript Equations (16)-(21):
1. Adapted GW-CPA test per (model, horizon, regime_def, bandwidth):
   z_t = [1, I(Low_t), I(High_t)], m_t = z_t * d_tilde_t, H0: E[m_t] = 0.
   Note: Explicitly documented as a GW-CPA-type test using an approximate chi2(3)
   reference distribution under fixed-window/expanding-estimation conventions.
   Reports full-holdout mean skill AND regime-specific mean normalized skill AND
   within-regime OOS R2 separately (never conflating joint rejection with uniform
   underperformance).
   Supports both common bandwidths L in [5, 20, 60, 119] and horizon-dependent L = h - 1.
2. Stacked multi-horizon regime interaction test (Eq. 19-21):
   Computes HAC over time-indexed 15-dimensional GMM/OLS moment vectors preserving
   contemporaneous cross-horizon dependence (NEVER naive stacked-row HAC).
   Tests 8 interaction restrictions relative to 1D and Normal reference regime.
   Exports full parameter estimates alongside Wald test results.
"""

from __future__ import annotations

from itertools import product
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ..metrics.accuracy import compute_accuracy_metrics
from .hac_wald import newey_west_covariance, wald_test
from .holm import holm_bonferroni


def _gw_cpa_single(
    d_tilde: np.ndarray,
    regimes: np.ndarray,
    bandwidth: int,
) -> Dict[str, Any]:
    T = len(d_tilde)
    i_low = (regimes == "Low").astype(float)
    i_high = (regimes == "High").astype(float)
    Z = np.column_stack([np.ones(T, dtype=float), i_low, i_high])
    M = Z * d_tilde[:, None]  # (T, 3)
    m_bar = M.mean(axis=0)
    # Match legacy h2_regime_cpa.py: Newey-West on M with demean=True, cov(m_bar) = Omega / T
    omega = newey_west_covariance(M, bandwidth=bandwidth, demean=True)
    wt = wald_test(m_bar, omega / T)
    return {
        "n_origins": int(T),
        "n_low": int(i_low.sum()),
        "n_normal": int(np.sum(regimes == "Normal")),
        "n_high": int(i_high.sum()),
        "p_low": float(i_low.mean()),
        "p_normal": float(np.mean(regimes == "Normal")),
        "p_high": float(i_high.mean()),
        "mean_d_tilde_full": float(np.mean(d_tilde)),
        "mean_d_tilde_low": float(np.mean(d_tilde[i_low == 1])) if i_low.sum() > 0 else float("nan"),
        "mean_d_tilde_normal": float(np.mean(d_tilde[regimes == "Normal"])) if np.sum(regimes == "Normal") > 0 else float("nan"),
        "mean_d_tilde_high": float(np.mean(d_tilde[i_high == 1])) if i_high.sum() > 0 else float("nan"),
        "wald_stat": wt["stat"],
        "df": wt["df"],
        "effective_df": wt["effective_df"],
        "raw_p": wt["pvalue"],
        "status": wt["status"],
        "is_symmetric": wt["is_symmetric"],
        "is_psd": wt["is_psd"],
        "min_eig": wt["min_eig"],
        "condition_number": wt["condition_number"],
    }


def _interaction_single(
    panel_df: pd.DataFrame,
    model: str,
    horizons: List[str],
    regime_col: str,
    bandwidth: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Time-indexed stacked GMM/OLS horizon-regime interaction test (Manuscript Eq. 19-21)."""
    sub = panel_df[panel_df["model"] == model]
    per_h = {}
    common_dates = None
    for hz in horizons:
        g = sub[sub["horizon"] == hz].sort_values("forecast_origin")
        dates = pd.DatetimeIndex(g["forecast_origin"])
        common_dates = dates if common_dates is None else common_dates.intersection(dates)
        per_h[hz] = g.set_index("forecast_origin")

    common_dates = common_dates.sort_values()
    T = len(common_dates)
    K = len(horizons)
    if K < 2 or T < 5:
        return {"status": "insufficient_data", "wald_stat": float("nan"), "df": 2 * max(0, K - 1), "effective_df": 0, "raw_p": float("nan")}, []

    regimes = per_h[horizons[0]].loc[common_dates, regime_col].astype(str).to_numpy()
    i_low = (regimes == "Low").astype(float)
    i_high = (regimes == "High").astype(float)
    Z = np.column_stack([np.ones(T, dtype=float), i_low, i_high])  # (T, 3)

    ZtZ_inv = np.linalg.pinv(Z.T @ Z / T)  # (3, 3) bread per horizon
    theta_list = []
    moment_blocks = []
    coeff_rows: List[Dict[str, Any]] = []

    for h_idx, hz in enumerate(horizons):
        g = per_h[hz].loc[common_dates]
        yt = g["y_true"].to_numpy(dtype=float)
        yp = g["y_pred"].to_numpy(dtype=float)
        yb = g["y_hm"].to_numpy(dtype=float)
        e_hm2 = (yt - yb) ** 2
        mse_hm = float(np.mean(e_hm2))
        d_tilde = (e_hm2 - (yt - yp) ** 2) / mse_hm if mse_hm > 0.0 else np.full(T, np.nan)

        beta_h = ZtZ_inv @ (Z.T @ d_tilde / T)  # [intercept_Normal, diff_Low, diff_High]
        resid_h = d_tilde - Z @ beta_h
        # Moment block for horizon h: (T, 3)
        moment_blocks.append(Z * resid_h[:, None])
        theta_list.append(beta_h)

        for p_idx, pname in enumerate(["alpha_normal", "beta_low_vs_normal", "beta_high_vs_normal"]):
            coeff_rows.append({
                "model": model,
                "regime_col": regime_col,
                "bandwidth": int(bandwidth),
                "horizon": hz,
                "parameter": pname,
                "estimate": float(beta_h[p_idx]),
            })

    # Stacked parameter vector (3K,) and time-indexed joint moment matrix M (T, 3K)
    theta = np.concatenate(theta_list)
    M = np.hstack(moment_blocks)
    S_hat = newey_west_covariance(M, bandwidth=bandwidth, demean=True)

    # Block-diagonal bread B = I_K \otimes (Z'Z/T)^{-1}
    B_inv = np.kron(np.eye(K), ZtZ_inv)
    cov_theta = (B_inv @ S_hat @ B_inv.T) / T

    # Attach SEs to coefficient rows
    se = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))
    for i, row in enumerate(coeff_rows):
        row["se_hac"] = float(se[i])

    # Contrast matrix R: (2*(K-1)) x (3K) testing beta_low,h - beta_low,1D = 0 and beta_high,h - beta_high,1D = 0
    q = 2 * (K - 1)
    R = np.zeros((q, 3 * K), dtype=float)
    row_i = 0
    for h_idx in range(1, K):
        # Low interaction: beta_{h, Low} - beta_{0, Low}
        R[row_i, 1] = -1.0
        R[row_i, 3 * h_idx + 1] = 1.0
        row_i += 1
        # High interaction: beta_{h, High} - beta_{0, High}
        R[row_i, 2] = -1.0
        R[row_i, 3 * h_idx + 2] = 1.0
        row_i += 1

    wt = wald_test(theta, cov_theta, R=R)
    res = {
        "model": model,
        "regime_col": regime_col,
        "bandwidth": int(bandwidth),
        "n_origins": int(T),
        "n_horizons": K,
        "wald_stat": wt["stat"],
        "df": wt["df"],
        "effective_df": wt["effective_df"],
        "raw_p": wt["pvalue"],
        "status": wt["status"],
        "is_symmetric": wt["is_symmetric"],
        "is_psd": wt["is_psd"],
        "min_eig": wt["min_eig"],
        "condition_number": wt["condition_number"],
    }
    return res, coeff_rows


def run_h2_suite(
    panel_df: pd.DataFrame,
    models: List[str],
    horizons: List[str],
    horizon_days: Dict[str, int],
    regime_cols: List[str],
    baseline_regime_col: str,
    bandwidths: List[int],
    baseline_bandwidth: int,
    include_horizon_lag_sensitivity: bool = True,
    alpha: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full H2 suite:
    1. GW-CPA for each regime definition and bandwidth, optionally including L = h-1.
    2. Horizon-regime interaction for each regime definition and fixed bandwidth.
    3. Interaction coefficients and HAC standard errors for each specification.
    4. Regime-specific accuracy table (within-regime OOS R2 vs within-regime mean normalized skill).
    """
    gw_rows: List[Dict[str, Any]] = []
    inter_rows: List[Dict[str, Any]] = []
    coeff_all: List[Dict[str, Any]] = []
    regime_acc_rows: List[Dict[str, Any]] = []

    regimes = list(dict.fromkeys([baseline_regime_col, *regime_cols]))
    fixed_lags = list(dict.fromkeys([*bandwidths, baseline_bandwidth]))
    missing = set(regimes).difference(panel_df.columns)
    if missing:
        raise ValueError(f"Missing H2 regime columns: {sorted(missing)}")

    # Keep the horizon-specific rule distinct even when it equals a fixed lag.
    gw_lags = {f"L{lag}": lag for lag in fixed_lags}
    if include_horizon_lag_sensitivity:
        gw_lags["L_h_minus_1"] = None

    for rc, (bw_label, lag) in product(regimes, gw_lags.items()):
        for hz in horizons:
            L_val = max(0, int(horizon_days[hz]) - 1) if lag is None else lag
            fam = f"H2_GW_{rc}_{bw_label}_{hz}"
            spec_rows = []
            for m in models:
                g = panel_df[(panel_df["model"] == m) & (panel_df["horizon"] == hz)].sort_values("forecast_origin")
                yt = g["y_true"].to_numpy(dtype=float)
                yp = g["y_pred"].to_numpy(dtype=float)
                yb = g["y_hm"].to_numpy(dtype=float)
                e_hm2 = (yt - yb) ** 2
                mse_hm = float(np.mean(e_hm2))
                d_tilde = (e_hm2 - (yt - yp) ** 2) / mse_hm if mse_hm > 0.0 else np.full(len(yt), np.nan)
                regs = g[rc].astype(str).to_numpy()
                res = _gw_cpa_single(d_tilde, regs, bandwidth=L_val)
                res.update({
                    "family": fam,
                    "model": m,
                    "horizon": hz,
                    "regime_col": rc,
                    "bandwidth_spec": bw_label,
                    "bandwidth": L_val,
                    "test_framework": "GW_CPA_type_chi2_approx",
                })
                spec_rows.append(res)

                # Record regime-specific accuracy on baseline bandwidth for every regime definition
                if bw_label == f"L{baseline_bandwidth}":
                    for rname in ["Low", "Normal", "High"]:
                        mask = regs == rname
                        if not np.any(mask):
                            continue
                        loc = compute_accuracy_metrics(yt[mask], yp[mask], yb[mask], full_bench_mse=None)
                        regime_acc_rows.append({
                            "model": m,
                            "horizon": hz,
                            "regime_col": rc,
                            "regime": rname,
                            "n": loc["n"],
                            "within_regime_oos_r2": loc["oos_r2"],
                            "within_regime_mean_norm_skill": float(np.mean(d_tilde[mask])),
                            "full_holdout_oos_r2": float(np.mean(d_tilde)),
                            "rmse": loc["rmse"],
                            "mae": loc["mae"],
                            "da": loc["da"],
                            "excess_da": loc["excess_da"],
                        })

            df_spec = pd.DataFrame(spec_rows)
            adj, rej = holm_bonferroni(df_spec["raw_p"].to_numpy(dtype=float), alpha=alpha)
            df_spec["holm_p"] = adj
            df_spec["holm_reject"] = rej
            gw_rows.extend(df_spec.to_dict(orient="records"))

    # Interaction specs
    for rc, L in product(regimes, fixed_lags):
        fam = f"H2_INTER_{rc}_L{L}"
        spec_rows = []
        for m in models:
            res, coeffs = _interaction_single(panel_df, m, horizons, rc, bandwidth=L)
            res["family"] = fam
            spec_rows.append(res)
            coeff_all.extend(coeffs)
        df_spec = pd.DataFrame(spec_rows)
        adj, rej = holm_bonferroni(df_spec["raw_p"].to_numpy(dtype=float), alpha=alpha)
        df_spec["holm_p"] = adj
        df_spec["holm_reject"] = rej
        inter_rows.extend(df_spec.to_dict(orient="records"))

    return (
        pd.DataFrame(gw_rows),
        pd.DataFrame(inter_rows),
        pd.DataFrame(coeff_all),
        pd.DataFrame(regime_acc_rows),
    )

