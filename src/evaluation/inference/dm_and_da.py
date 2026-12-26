"""Audited Diebold-Mariano (with HLN correction) and Excess Directional Accuracy tests.

Fixes identified bugs from legacy benchmark_robustness.py and sequence_inference.py:
- NEVER silently returns (0.0, 1.0) on non-positive long-run variance in DM test.
- Explicitly flags status: 'ok', 'non_positive_variance', 'zero_variance',
  'identical_forecasts', 'insufficient_n'.
- Provides explicit Bartlett-kernel HAC sensitivity check when rectangular
  autocovariance variance is non-positive (without fabricating primary p-values).
- Explicitly flags identical directional forecasts / zero variance in Excess DA
  and supports extra serial-dependence bandwidth sensitivity (e.g. L=20 at 1D).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .hac_wald import newey_west_covariance
from .holm import holm_bonferroni


def diebold_mariano_hln(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_bench: np.ndarray,
    horizon_days: int,
    bartlett_sensitivity: bool = True,
) -> Dict[str, Any]:
    """One-sided Diebold-Mariano test with Harvey-Leybourne-Newbold (1997) correction.

    Loss differential: d_t = (y_true - y_bench)^2 - (y_true - y_pred)^2.
    H0: E[d_t] <= 0 vs H1: E[d_t] > 0 (candidate beats benchmark).
    Variance estimator: rectangular truncation at lag h - 1 (matching manuscript Eq. 27-28).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yb = np.asarray(y_bench, dtype=float)
    T = int(len(yt))
    h = int(horizon_days)
    lag = max(0, h - 1)

    if T < 3:
        return {
            "n": T,
            "truncation_lag": lag,
            "mean_d": float("nan"),
            "var_d_rect": float("nan"),
            "dm_stat": float("nan"),
            "dm_stat_hln": float("nan"),
            "hln_factor": float("nan"),
            "raw_p": float("nan"),
            "var_d_bartlett": float("nan"),
            "dm_stat_hln_bartlett": float("nan"),
            "raw_p_bartlett": float("nan"),
            "test_status": "insufficient_n",
        }

    d = (yt - yb) ** 2 - (yt - yp) ** 2
    mean_d = float(np.mean(d))
    u = d - mean_d

    if float(np.max(np.abs(d))) <= 1e-15:
        return {
            "n": T,
            "truncation_lag": lag,
            "mean_d": 0.0,
            "var_d_rect": 0.0,
            "dm_stat": float("nan"),
            "dm_stat_hln": float("nan"),
            "hln_factor": float("nan"),
            "raw_p": float("nan"),
            "var_d_bartlett": 0.0,
            "dm_stat_hln_bartlett": float("nan"),
            "raw_p_bartlett": float("nan"),
            "test_status": "identical_forecasts",
        }

    # Rectangular long-run variance: gamma_0 + 2 * sum_{k=1}^{h-1} gamma_k
    gamma0 = float(np.dot(u, u) / T)
    lrv_rect = gamma0
    max_k = min(lag, T - 1)
    for k in range(1, max_k + 1):
        gamma_k = float(np.dot(u[k:], u[:-k]) / T)
        lrv_rect += 2.0 * gamma_k
    var_d_rect = lrv_rect / T

    # HLN finite-sample adjustment factor
    hln_inner = (T + 1.0 - 2.0 * h + (h * (h - 1.0)) / T) / T
    hln_factor = float(np.sqrt(max(hln_inner, 0.0))) if hln_inner > 0.0 else float("nan")

    # Bartlett-kernel sensitivity (guaranteed PSD)
    var_d_bartlett = float("nan")
    dm_hln_bartlett = float("nan")
    raw_p_bartlett = float("nan")
    if bartlett_sensitivity:
        lrv_b = float(newey_west_covariance(d, bandwidth=lag, demean=True)[0, 0])
        var_d_bartlett = lrv_b / T
        if np.isfinite(var_d_bartlett) and var_d_bartlett > 1e-30 and np.isfinite(hln_factor):
            dm_b = mean_d / np.sqrt(var_d_bartlett)
            dm_hln_bartlett = dm_b * hln_factor
            raw_p_bartlett = float(stats.t.sf(dm_hln_bartlett, df=T - 1))

    if not np.isfinite(var_d_rect) or var_d_rect <= 0.0:
        status = "zero_variance" if (np.isfinite(var_d_rect) and abs(var_d_rect) <= 1e-30) else "non_positive_variance"
        return {
            "n": T,
            "truncation_lag": lag,
            "mean_d": mean_d,
            "var_d_rect": var_d_rect,
            "dm_stat": float("nan"),
            "dm_stat_hln": float("nan"),
            "hln_factor": hln_factor,
            "raw_p": float("nan"),
            "var_d_bartlett": var_d_bartlett,
            "dm_stat_hln_bartlett": dm_hln_bartlett,
            "raw_p_bartlett": raw_p_bartlett,
            "test_status": status,
        }

    dm_stat = float(mean_d / np.sqrt(var_d_rect))
    if not np.isfinite(hln_factor) or hln_factor <= 0.0:
        return {
            "n": T,
            "truncation_lag": lag,
            "mean_d": mean_d,
            "var_d_rect": var_d_rect,
            "dm_stat": dm_stat,
            "dm_stat_hln": float("nan"),
            "hln_factor": hln_factor,
            "raw_p": float("nan"),
            "var_d_bartlett": var_d_bartlett,
            "dm_stat_hln_bartlett": dm_hln_bartlett,
            "raw_p_bartlett": raw_p_bartlett,
            "test_status": "invalid_hln_factor",
        }

    dm_hln = float(dm_stat * hln_factor)
    raw_p = float(stats.t.sf(dm_hln, df=T - 1))
    return {
        "n": T,
        "truncation_lag": lag,
        "mean_d": mean_d,
        "var_d_rect": var_d_rect,
        "dm_stat": dm_stat,
        "dm_stat_hln": dm_hln,
        "hln_factor": hln_factor,
        "raw_p": raw_p,
        "var_d_bartlett": var_d_bartlett,
        "dm_stat_hln_bartlett": dm_hln_bartlett,
        "raw_p_bartlett": raw_p_bartlett,
        "test_status": "ok",
    }


def excess_da_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bandwidth: int,
) -> Dict[str, Any]:
    """One-sided Newey-West z-test for Excess Directional Accuracy (Manuscript Eq. 8-11).

    d_t = I(sign(y_true_t) == sign(y_pred_t)) - I(y_true_t > 0).
    H0: E[d_t] <= 0 vs H1: E[d_t] > 0.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    T = int(len(yt))
    if T < 3:
        return {
            "n": T,
            "bandwidth": int(bandwidth),
            "da": float("nan"),
            "naive_positive_da": float("nan"),
            "excess_da": float("nan"),
            "lrv": float("nan"),
            "z_stat": float("nan"),
            "raw_p": float("nan"),
            "test_status": "insufficient_n",
        }

    hit = (np.sign(yt) == np.sign(yp)).astype(float)
    naive_pos = (yt > 0.0).astype(float)
    diff = hit - naive_pos

    da = float(np.mean(hit))
    naive_da = float(np.mean(naive_pos))
    eda = float(np.mean(diff))

    if float(np.max(np.abs(diff))) <= 1e-15:
        return {
            "n": T,
            "bandwidth": int(bandwidth),
            "da": da,
            "naive_positive_da": naive_da,
            "excess_da": 0.0,
            "lrv": 0.0,
            "z_stat": float("nan"),
            "raw_p": float("nan"),
            "test_status": "identical_to_naive_positive",
        }

    lrv = float(newey_west_covariance(diff, bandwidth=int(bandwidth), demean=True)[0, 0])
    var_mean = lrv / T
    if not np.isfinite(var_mean) or var_mean <= 1e-30:
        return {
            "n": T,
            "bandwidth": int(bandwidth),
            "da": da,
            "naive_positive_da": naive_da,
            "excess_da": eda,
            "lrv": lrv,
            "z_stat": float("nan"),
            "raw_p": float("nan"),
            "test_status": "zero_variance",
        }

    z_stat = float(eda / np.sqrt(var_mean))
    raw_p = float(stats.norm.sf(z_stat))
    return {
        "n": T,
        "bandwidth": int(bandwidth),
        "da": da,
        "naive_positive_da": naive_da,
        "excess_da": eda,
        "lrv": lrv,
        "z_stat": z_stat,
        "raw_p": raw_p,
        "test_status": "ok",
    }


def apply_dm_and_eda_holm(
    dm_df: pd.DataFrame,
    eda_df: pd.DataFrame,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply Holm corrections matching manuscript families:
    - DM against HM: within-horizon family of 8 AND joint family of 40.
    - Excess DA: joint family of 40 (and within-horizon family of 8 for completeness).
    """
    dm_out = dm_df.copy()
    if not dm_out.empty:
        dm_out["holm_p_within_horizon"] = np.nan
        dm_out["holm_reject_within_horizon"] = False
        for hz, idx in dm_out.groupby("horizon").groups.items():
            adj, rej = holm_bonferroni(dm_out.loc[idx, "raw_p"].to_numpy(dtype=float), alpha=alpha)
            dm_out.loc[idx, "holm_p_within_horizon"] = adj
            dm_out.loc[idx, "holm_reject_within_horizon"] = rej
        adj_all, rej_all = holm_bonferroni(dm_out["raw_p"].to_numpy(dtype=float), alpha=alpha)
        dm_out["holm_p_joint_40"] = adj_all
        dm_out["holm_reject_joint_40"] = rej_all

    eda_out = eda_df.copy()
    if not eda_out.empty:
        eda_out["holm_p_within_horizon"] = np.nan
        eda_out["holm_reject_within_horizon"] = False
        for hz, idx in eda_out.groupby("horizon").groups.items():
            adj, rej = holm_bonferroni(eda_out.loc[idx, "raw_p"].to_numpy(dtype=float), alpha=alpha)
            eda_out.loc[idx, "holm_p_within_horizon"] = adj
            eda_out.loc[idx, "holm_reject_within_horizon"] = rej
        adj_all, rej_all = holm_bonferroni(eda_out["raw_p"].to_numpy(dtype=float), alpha=alpha)
        eda_out["holm_p_joint_40"] = adj_all
        eda_out["holm_reject_joint_40"] = rej_all

    return dm_out, eda_out

