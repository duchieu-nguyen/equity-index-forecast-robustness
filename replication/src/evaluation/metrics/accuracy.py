"""Audited forecast accuracy metrics (Manuscript Equations 5-12).

Conventions preserved explicitly:
- All inputs are raw decimal log returns (NEVER pre-multiplied by 100).
- OOS R2 = 1 - sum((y_true - y_pred)^2) / sum((y_true - y_bench)^2).
- Loss differential d_t = (y_true - y_bench)^2 - (y_true - y_pred)^2 (positive favors candidate).
- Normalized loss differential d_tilde_t = d_t / MSE_bench_full, where mean(d_tilde_t) == OOS_R2
  when evaluated on the same full holdout sample.
- Directional sign convention (matching legacy manuscript):
  hit_t = (np.sign(y_true) == np.sign(y_pred))
  naive_positive_hit_t = (y_true > 0)
  Note: when y_true == 0 and y_pred == 0, np.sign(0) == np.sign(0) -> hit=1, naive_positive=0.
  When y_true == 0 and y_pred != 0, hit=0, naive_positive=0.
  Excess DA = mean(hit_t) - mean(y_true > 0) = mean(hit_t - (y_true > 0)).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def compute_loss_differentials(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_bench: np.ndarray,
    full_bench_mse: Optional[float] = None,
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yb = np.asarray(y_bench, dtype=float)

    e_model = yt - yp
    e_bench = yt - yb
    d = e_bench ** 2 - e_model ** 2
    mse_model = float(np.mean(e_model ** 2)) if len(yt) > 0 else float("nan")
    mse_bench = float(np.mean(e_bench ** 2)) if len(yt) > 0 else float("nan")
    denom = mse_bench if full_bench_mse is None else float(full_bench_mse)

    if not np.isfinite(denom) or denom <= 0.0:
        d_tilde = np.full_like(d, np.nan, dtype=float)
        status = "zero_benchmark_mse"
    else:
        d_tilde = d / denom
        status = "ok"

    return {
        "d": d,
        "d_tilde": d_tilde,
        "mse_model": mse_model,
        "mse_bench": mse_bench,
        "denominator_mse": denom,
        "status": status,
    }


def compute_accuracy_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_bench: np.ndarray,
    full_bench_mse: Optional[float] = None,
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yb = np.asarray(y_bench, dtype=float)
    n = int(len(yt))
    if n == 0:
        return {
            "n": 0,
            "oos_r2": float("nan"),
            "mean_d_tilde": float("nan"),
            "identity_abs_error": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "da": float("nan"),
            "naive_positive_da": float("nan"),
            "excess_da": float("nan"),
            "mean_forecast_error": float("nan"),
            "forecast_std": float("nan"),
            "target_std": float("nan"),
            "forecast_target_corr": float("nan"),
            "mean_d": float("nan"),
            "mse_model": float("nan"),
            "mse_bench": float("nan"),
            "zero_y_true_count": 0,
            "zero_y_pred_count": 0,
            "status": "empty",
        }

    diff_info = compute_loss_differentials(yt, yp, yb, full_bench_mse=full_bench_mse)
    d = diff_info["d"]
    d_tilde = diff_info["d_tilde"]
    e_model = yt - yp

    sse_model = float(np.sum(e_model ** 2))
    sse_bench = float(np.sum((yt - yb) ** 2))
    if sse_bench <= 0.0 or not np.isfinite(sse_bench):
        oos_r2 = float("nan")
        status = "zero_benchmark_sse"
    else:
        oos_r2 = 1.0 - sse_model / sse_bench
        status = diff_info["status"]

    mean_d_tilde = float(np.mean(d_tilde)) if np.all(np.isfinite(d_tilde)) else float("nan")
    identity_err = (
        abs(mean_d_tilde - oos_r2)
        if (full_bench_mse is None and np.isfinite(mean_d_tilde) and np.isfinite(oos_r2))
        else float("nan")
    )

    hit = (np.sign(yt) == np.sign(yp)).astype(float)
    naive_pos = (yt > 0.0).astype(float)
    da = float(np.mean(hit))
    naive_da = float(np.mean(naive_pos))
    excess_da = float(np.mean(hit - naive_pos))

    f_std = float(np.std(yp, ddof=1)) if n > 1 else 0.0
    t_std = float(np.std(yt, ddof=1)) if n > 1 else 0.0
    if f_std > 0.0 and t_std > 0.0:
        corr = float(np.corrcoef(yp, yt)[0, 1])
    else:
        corr = float("nan")

    return {
        "n": n,
        "oos_r2": float(oos_r2),
        "mean_d_tilde": mean_d_tilde,
        "identity_abs_error": float(identity_err) if np.isfinite(identity_err) else float("nan"),
        "rmse": float(np.sqrt(np.mean(e_model ** 2))),
        "mae": float(np.mean(np.abs(e_model))),
        "da": da,
        "naive_positive_da": naive_da,
        "excess_da": excess_da,
        "mean_forecast_error": float(np.mean(e_model)),
        "forecast_std": f_std,
        "target_std": t_std,
        "forecast_target_corr": corr,
        "mean_d": float(np.mean(d)),
        "mse_model": diff_info["mse_model"],
        "mse_bench": diff_info["mse_bench"],
        "zero_y_true_count": int(np.sum(yt == 0.0)),
        "zero_y_pred_count": int(np.sum(yp == 0.0)),
        "status": status,
    }


def compute_regime_metrics(
    df: pd.DataFrame,
    regime_col: str,
    full_bench_mse: float,
) -> pd.DataFrame:
    """Distinguish explicitly between:
    1. within_regime_oos_r2 (normalized by within-regime HM MSE)
    2. within_regime_mean_norm_skill (normalized by full-holdout HM MSE, matching GW-CPA/H2)
    """
    rows = []
    for reg in ["Low", "Normal", "High"]:
        sub = df[df[regime_col] == reg]
        if sub.empty:
            continue
        yt = sub["y_true"].to_numpy(dtype=float)
        yp = sub["y_pred"].to_numpy(dtype=float)
        yb = sub["y_hm"].to_numpy(dtype=float)
        m_local = compute_accuracy_metrics(yt, yp, yb, full_bench_mse=None)
        m_full = compute_loss_differentials(yt, yp, yb, full_bench_mse=full_bench_mse)
        rows.append({
            "regime_col": regime_col,
            "regime": reg,
            "n": m_local["n"],
            "within_regime_oos_r2": m_local["oos_r2"],
            "within_regime_mean_norm_skill": float(np.mean(m_full["d_tilde"])),
            "within_regime_mean_d": m_local["mean_d"],
            "within_regime_mse_model": m_local["mse_model"],
            "within_regime_mse_hm": m_local["mse_bench"],
            "full_holdout_mse_hm": float(full_bench_mse),
            "rmse": m_local["rmse"],
            "mae": m_local["mae"],
            "da": m_local["da"],
            "excess_da": m_local["excess_da"],
        })
    return pd.DataFrame(rows)

