"""
ARIMA forecasting model (Section 4.1):
- Selects among candidate orders (1,0,0), (0,0,1), (1,0,1) by AIC strictly on eligible purged training data.
- Fixed-parameter state-space Kalman filtering using strictly completed h-day targets
  (target_end_date <= forecast_origin) for exact ARMA(p,0,q) h-step forecasts.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def select_and_fit_arima(
    train_y: np.ndarray,
    candidate_orders: list[list[int]] | list[tuple[int, int, int]],
) -> tuple[tuple[int, int, int], Any, list[dict[str, Any]]]:
    """Select best ARIMA(p,d,q) by AIC on eligible purged training series."""
    best_aic = float("inf")
    best_order: tuple[int, int, int] | None = None
    best_res: Any = None
    candidate_logs: list[dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order_raw in candidate_orders:
            order = tuple(int(x) for x in order_raw)
            try:
                res = ARIMA(train_y, order=order).fit()
                aic = float(res.aic)
                converged = bool(getattr(res, "mle_retvals", {}).get("converged", True))
                candidate_logs.append(
                    {
                        "order": str(order),
                        "aic": aic,
                        "bic": float(res.bic),
                        "converged": converged,
                        "status": "ok",
                    }
                )
                if np.isfinite(aic) and aic < best_aic:
                    best_aic = aic
                    best_order = order
                    best_res = res
            except Exception as exc:
                candidate_logs.append(
                    {
                        "order": str(order),
                        "aic": float("nan"),
                        "bic": float("nan"),
                        "converged": False,
                        "status": f"failed: {exc}",
                    }
                )

    if best_res is None or best_order is None:
        fallback = tuple(int(x) for x in candidate_orders[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            best_res = ARIMA(train_y, order=fallback).fit()
            best_order = fallback

    return best_order, best_res, candidate_logs


def forecast_arima_exact_fixed_params(
    fitted_res: Any,
    full_target_series: np.ndarray,
    eval_indices: np.ndarray,
    horizon_steps: int,
) -> np.ndarray:
    """
    Exact fixed-parameter h-step-ahead ARMA(p,0,q) forecast (p<=1, d=0, q<=1)
    at every origin i in eval_indices using ONLY completed observations up to s = i - h
    (whose target_end_date == forecast_origin i).

    For y_t - mu = phi * (y_{t-1} - mu) + eps_t + theta * eps_{t-1}:
        E[y_{s+h} | F_s] = mu + phi^h * (y_s - mu) + (phi^(h-1)) * theta * eps_hat_s
    where eps_hat_s is the exact Kalman-filtered 1-step innovation from fitted_res.apply(...).
    """
    h = int(horizon_steps)
    last_completed_indices = eval_indices - h
    if (last_completed_indices < 0).any():
        raise ValueError(f"ARIMA exact filter requires eval_indices >= h (h={h}).")

    max_needed_idx = int(last_completed_indices.max())
    completed_history = full_target_series[: max_needed_idx + 1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        applied = fitted_res.apply(completed_history)

    param_names = list(getattr(fitted_res, "param_names", []))
    params_arr = np.asarray(fitted_res.params, dtype=np.float64)
    param_map = dict(zip(param_names, params_arr))

    mu = float(param_map.get("const", np.mean(fitted_res.data.endog)))
    ar_params = getattr(fitted_res, "arparams", np.array([], dtype=np.float64))
    ma_params = getattr(fitted_res, "maparams", np.array([], dtype=np.float64))
    phi = float(ar_params[0]) if len(ar_params) > 0 else 0.0
    theta = float(ma_params[0]) if len(ma_params) > 0 else 0.0

    # Exact Kalman-filtered innovations eps_hat_s = y_s - E[y_s | F_{s-1}]
    innovations = np.asarray(applied.resid, dtype=np.float64)
    y_s = completed_history[last_completed_indices]
    eps_s = innovations[last_completed_indices]

    if h == 1:
        preds = mu + phi * (y_s - mu) + theta * eps_s
    else:
        preds = mu + (phi**h) * (y_s - mu) + (phi ** (h - 1)) * theta * eps_s

    if not np.isfinite(preds).all():
        raise ValueError("ARIMA produced non-finite forecasts.")
    return preds


def run_arima_fit_and_predict(
    full_target_series: np.ndarray,
    train_end_exclusive: int,
    eval_indices: np.ndarray,
    horizon_steps: int,
    candidate_orders: list[list[int]] | list[tuple[int, int, int]],
    fixed_order: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit ARIMA on eligible purged training series and forecast eval_indices."""
    train_y = full_target_series[:train_end_exclusive]
    if fixed_order is not None:
        orders = [tuple(int(x) for x in fixed_order)]
    else:
        orders = [tuple(int(x) for x in o) for o in candidate_orders]

    best_order, fitted_res, candidate_logs = select_and_fit_arima(train_y, orders)
    preds = forecast_arima_exact_fixed_params(
        fitted_res, full_target_series, eval_indices, horizon_steps
    )

    param_names = list(getattr(fitted_res, "param_names", []))
    params_dict = {k: float(v) for k, v in zip(param_names, np.asarray(fitted_res.params, dtype=float))}
    mle_retvals = getattr(fitted_res, "mle_retvals", {}) or {}

    info = {
        "best_params": {"order": list(best_order)},
        "aic": float(fitted_res.aic),
        "bic": float(fitted_res.bic),
        "converged": bool(mle_retvals.get("converged", True)),
        "coefficients": params_dict,
        "candidates": candidate_logs,
        "forecast_method": "exact_fixed_parameter_state_space_filter",
    }
    return preds, info

