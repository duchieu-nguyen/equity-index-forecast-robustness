"""
Primary benchmark (Fixed Purged HM) and all 13 alternative benchmarks from Section 1:
1. Fixed_Purged_HM
2. Zero_Return
3. Expanding_HM
4. Expanding_HM_NonOverlapping
5. Rolling_HM_60
6. Rolling_HM_120
7. Rolling_HM_252
8. Direct_AR1
9. Iterated_Daily_AR1
10. AR2
11. ARp_BIC
12. OLS_Return_lag_1
13. OLS_VIXCLS
14. Regime_Conditional_Mean
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..data.calendar import assert_target_end_boundary, compute_target_end_dates


def _fit_direct_ar(
    target: np.ndarray,
    eligible_idx: np.ndarray,
    horizon_steps: int,
    order: int,
) -> tuple[np.ndarray, float]:
    """Fit direct AR(order) on completed non-overlapping lags k * h."""
    if order == 0:
        design = np.ones((len(eligible_idx), 1), dtype=np.float64)
    else:
        design = np.column_stack(
            [np.ones(len(eligible_idx), dtype=np.float64)]
            + [target[eligible_idx - lag * horizon_steps] for lag in range(1, order + 1)]
        )
    y = target[eligible_idx]
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    resid = y - design @ coef
    n = len(eligible_idx)
    bic = float(n * np.log(max(float(np.mean(resid**2)), np.finfo(float).tiny)) + (order + 1) * np.log(n))
    return coef, bic


def _iterated_daily_ar1_forecasts(
    daily_returns: pd.Series,
    train_end_date: pd.Timestamp,
    eval_dates: pd.DatetimeIndex,
    horizon_steps: int,
) -> np.ndarray:
    """
    Estimate AR(1) with intercept on daily log returns strictly up to train_end_date:
        r_t = c + phi * r_{t-1} + eps_t
    At each eval origin t, forecast sum_{j=1}^h E[r_{t+j} | r_t] analytically.
    """
    train_r = daily_returns.loc[:train_end_date].to_numpy(dtype=np.float64)
    if len(train_r) < 10:
        raise ValueError("Insufficient daily return history for Iterated_Daily_AR1.")
    X = np.column_stack([np.ones(len(train_r) - 1), train_r[:-1]])
    y = train_r[1:]
    c, phi = np.linalg.lstsq(X, y, rcond=None)[0]

    # Exact closed-form h-step iterated sum of AR(1) forecasts:
    # E[r_{t+j} | r_t] = mu + phi^j * (r_t - mu) where mu = c / (1 - phi)
    r_eval = daily_returns.loc[eval_dates].to_numpy(dtype=np.float64)
    h = int(horizon_steps)
    if abs(1.0 - phi) < 1e-10:
        # Degenerate unit-root fallback via direct iteration
        preds = np.zeros(len(r_eval), dtype=np.float64)
        cur = r_eval.copy()
        for _ in range(h):
            cur = c + phi * cur
            preds += cur
        return preds

    mu = c / (1.0 - phi)
    geom_sum = sum(phi**j for j in range(1, h + 1))
    return h * mu + geom_sum * (r_eval - mu)


def compute_all_benchmarks_for_split(
    df: pd.DataFrame,
    daily_returns: pd.Series,
    regime_series: pd.Series,
    eval_indices: np.ndarray,
    horizon_label: str,
    horizon_steps: int,
    trading_days: pd.DatetimeIndex,
    cfg: dict[str, Any],
    fold: int,
    experiment_type: str,
    dataset_hash: str,
) -> pd.DataFrame:
    """
    Compute Fixed Purged HM and all 13 alternative benchmarks on `eval_indices`
    with strict temporal availability checks.
    """
    target_col = f"Target_{horizon_steps}"
    target = df[target_col].to_numpy(dtype=np.float64)
    dates = pd.DatetimeIndex(df["Date"])
    eval_dates = dates[eval_indices]
    first_eval_date = eval_dates[0]
    target_ends = compute_target_end_dates(eval_dates, horizon_steps, trading_days)

    # Eligible pre-evaluation training indices (last completed target before first_eval_date)
    first_eval_pos = int(eval_indices[0])
    last_pre_eval_pos = first_eval_pos - horizon_steps
    if last_pre_eval_pos < 0:
        raise ValueError(f"Insufficient pre-eval history for h={horizon_steps}.")
    train_idx = np.arange(0, last_pre_eval_pos + 1, dtype=int)
    assert_target_end_boundary(
        dates[train_idx], first_eval_date, horizon_steps, trading_days,
        f"benchmark_{experiment_type}_f{fold}_{horizon_label}"
    )

    # For each eval origin i, the latest completed target at close of day i is i - h
    last_completed = eval_indices - horizon_steps
    if (last_completed < 0).any():
        raise ValueError(f"Negative last_completed index for h={horizon_steps}.")

    y_true = target[eval_indices]
    fixed_hm = float(np.mean(target[train_idx]))
    cum_target = np.r_[0.0, np.cumsum(target)]

    preds: dict[str, np.ndarray] = {
        "Fixed_Purged_HM": np.full(len(eval_indices), fixed_hm, dtype=np.float64),
        "Zero_Return": np.zeros(len(eval_indices), dtype=np.float64),
        "Expanding_HM": cum_target[last_completed + 1] / (last_completed + 1),
        "Expanding_HM_NonOverlapping": np.array(
            [float(np.mean(target[i::-horizon_steps])) for i in last_completed],
            dtype=np.float64,
        ),
    }

    # Rolling HM (60, 120, 252)
    for w in cfg["benchmarks"]["rolling_windows"]:
        w_int = int(w)
        start = last_completed + 1 - w_int
        if (start < 0).any():
            # In compact smoke datasets, fall back gracefully only if window > history
            roll_vals = np.array(
                [float(np.mean(target[max(0, i + 1 - w_int): i + 1])) for i in last_completed],
                dtype=np.float64,
            )
        else:
            roll_vals = (cum_target[last_completed + 1] - cum_target[start]) / float(w_int)
        preds[f"Rolling_HM_{w_int}"] = roll_vals

    # Direct AR(1), AR(2), and AR(p) selected by pre-eval BIC
    max_order = int(cfg["benchmarks"]["max_ar_order"])
    effective_max_order = min(max_order, max(1, (len(train_idx) - 5) // max(1, horizon_steps)))
    bic_scores: dict[int, float] = {}
    for order in range(0, effective_max_order + 1):
        elig_ar = train_idx[effective_max_order * horizon_steps:]
        if len(elig_ar) <= order + 2:
            continue
        _, bic = _fit_direct_ar(target, elig_ar, horizon_steps, order)
        bic_scores[order] = bic
    best_p = min(bic_scores, key=bic_scores.get) if bic_scores else 0

    for name, order in [("Direct_AR1", 1), ("AR2", 2), ("ARp_BIC", best_p)]:
        elig_ar = train_idx[order * horizon_steps:]
        if len(elig_ar) <= order + 1:
            preds[name] = np.full(len(eval_indices), fixed_hm, dtype=np.float64)
            continue
        coef, _ = _fit_direct_ar(target, elig_ar, horizon_steps, order)
        p_arr = np.full(len(eval_indices), coef[0], dtype=np.float64)
        for lag in range(1, order + 1):
            p_arr += coef[lag] * target[eval_indices - lag * horizon_steps]
        preds[name] = p_arr

    # Iterated daily AR(1) estimated strictly up to first_eval_date (last close before eval)
    prev_close_date = dates[first_eval_pos - 1]
    preds["Iterated_Daily_AR1"] = _iterated_daily_ar1_forecasts(
        daily_returns, prev_close_date, eval_dates, horizon_steps
    )

    # Single-predictor OLS (Return_lag_1, VIXCLS) fit on purged pre-eval sample
    for feat in cfg["benchmarks"]["ols_features"]:
        x_all = df[feat].to_numpy(dtype=np.float64)
        design = np.column_stack([np.ones(len(x_all), dtype=np.float64), x_all])
        coef = np.linalg.lstsq(design[train_idx], target[train_idx], rcond=None)[0]
        preds[f"OLS_{feat}"] = design[eval_indices] @ coef

    # Regime-conditional Mean fit strictly on purged pre-eval sample
    reg_all = regime_series.to_numpy()
    reg_train = reg_all[train_idx]
    reg_means: dict[str, float] = {}
    for r_lbl in np.unique(reg_train):
        m = reg_train == r_lbl
        if m.any():
            reg_means[str(r_lbl)] = float(np.mean(target[train_idx][m]))
    preds["Regime_Conditional_Mean"] = np.array(
        [reg_means.get(str(r), fixed_hm) for r in reg_all[eval_indices]],
        dtype=np.float64,
    )

    rows = []
    for b_name, y_pred in preds.items():
        if not np.isfinite(y_pred).all():
            raise ValueError(f"Non-finite benchmark predictions for {b_name} at {horizon_label}.")
        rows.append(
            pd.DataFrame(
                {
                    "forecast_origin": eval_dates,
                    "target_end_date": target_ends,
                    "horizon": horizon_label,
                    "benchmark": b_name,
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "fold": int(fold),
                    "experiment_type": experiment_type,
                    "dataset_hash": dataset_hash,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)

