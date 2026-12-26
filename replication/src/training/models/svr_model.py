"""Support Vector Regression (RBF) with purged chronological inner CV and fold-specific scaling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from ..data.calendar import purged_expanding_inner_cv


def tune_and_fit_svr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_dates: pd.DatetimeIndex,
    X_eval: np.ndarray,
    horizon_steps: int,
    trading_days: pd.DatetimeIndex,
    param_grid: dict[str, list[Any]],
    n_inner_splits: int = 3,
    cache_size_mb: int = 320,
    fixed_params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Tune RBF SVR via purged chronological inner CV (with Pipeline StandardScaler
    fit independently in every inner split), then refit on eligible outer training set.
    """
    candidate_records: list[dict[str, Any]] = []

    if fixed_params is not None:
        best_params = {
            "kernel": str(fixed_params.get("kernel", "rbf")),
            "C": float(fixed_params["C"]),
            "gamma": fixed_params["gamma"] if isinstance(fixed_params["gamma"], str) else float(fixed_params["gamma"]),
            "epsilon": float(fixed_params["epsilon"]),
        }
        best_cv_rmse = None
    else:
        splits = purged_expanding_inner_cv(train_dates, horizon_steps, n_inner_splits, trading_days)
        # Precompute strictly isolated per-split scaled arrays (mathematically identical to Pipeline)
        scaled_splits = []
        for tr_idx, va_idx in splits:
            sc = StandardScaler().fit(X_train[tr_idx])
            scaled_splits.append(
                (sc.transform(X_train[tr_idx]), y_train[tr_idx], sc.transform(X_train[va_idx]), y_train[va_idx])
            )

        best_mse = float("inf")
        best_params = {}
        grid_list = list(ParameterGrid(param_grid))
        for cand in grid_list:
            cand_norm = {
                "kernel": str(cand.get("kernel", "rbf")),
                "C": float(cand["C"]),
                "gamma": cand["gamma"] if isinstance(cand["gamma"], str) else float(cand["gamma"]),
                "epsilon": float(cand["epsilon"]),
            }
            fold_mses: list[float] = []
            for X_tr_s, y_tr_s, X_va_s, y_va_s in scaled_splits:
                model = SVR(cache_size=int(cache_size_mb), **cand_norm)
                model.fit(X_tr_s, y_tr_s)
                preds_va = model.predict(X_va_s)
                fold_mses.append(float(np.mean((y_va_s - preds_va) ** 2)))
            mean_mse = float(np.mean(fold_mses))
            rmse = float(np.sqrt(mean_mse))
            candidate_records.append(
                {
                    **cand_norm,
                    "cv_mse": mean_mse,
                    "cv_rmse": rmse,
                    "inner_split_mses": fold_mses,
                }
            )
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_params = cand_norm
        best_cv_rmse = float(np.sqrt(best_mse))

    final_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svr", SVR(cache_size=int(cache_size_mb), **best_params)),
        ]
    )
    final_pipe.fit(X_train, y_train)
    preds = final_pipe.predict(X_eval).astype(np.float64)

    info = {
        "best_params": best_params,
        "best_cv_rmse": best_cv_rmse,
        "candidates": candidate_records,
        "scaler_n_samples": int(final_pipe.named_steps["scaler"].n_samples_seen_),
    }
    return preds, info
