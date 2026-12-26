"""Ridge Regression with purged chronological inner CV and fold-specific Pipeline scaling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..data.calendar import purged_expanding_inner_cv


def tune_and_fit_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_dates: pd.DatetimeIndex,
    X_eval: np.ndarray,
    horizon_steps: int,
    trading_days: pd.DatetimeIndex,
    alphas: list[float],
    n_inner_splits: int = 3,
    random_state: int = 42,
    fixed_params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Tune Ridge alpha via purged chronological inner CV (with Pipeline StandardScaler
    fit independently in every inner split), then refit on eligible outer training set.
    """
    candidate_records: list[dict[str, Any]] = []

    if fixed_params is not None:
        best_alpha = float(fixed_params["alpha"])
        best_cv_rmse = None
    else:
        splits = purged_expanding_inner_cv(train_dates, horizon_steps, n_inner_splits, trading_days)
        best_mse = float("inf")
        best_alpha = float(alphas[0])

        for alpha in alphas:
            a_val = float(alpha)
            fold_mses: list[float] = []
            for tr_idx, va_idx in splits:
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("ridge", Ridge(alpha=a_val, random_state=int(random_state))),
                    ]
                )
                pipe.fit(X_train[tr_idx], y_train[tr_idx])
                preds_va = pipe.predict(X_train[va_idx])
                fold_mses.append(float(np.mean((y_train[va_idx] - preds_va) ** 2)))
            mean_mse = float(np.mean(fold_mses))
            rmse = float(np.sqrt(mean_mse))
            candidate_records.append(
                {
                    "alpha": a_val,
                    "cv_mse": mean_mse,
                    "cv_rmse": rmse,
                    "inner_split_mses": fold_mses,
                }
            )
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_alpha = a_val
        best_cv_rmse = float(np.sqrt(best_mse))

    final_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=best_alpha, random_state=int(random_state))),
        ]
    )
    final_pipe.fit(X_train, y_train)
    preds = final_pipe.predict(X_eval).astype(np.float64)

    info = {
        "best_params": {"alpha": best_alpha},
        "best_cv_rmse": best_cv_rmse,
        "candidates": candidate_records,
        "scaler_n_samples": int(final_pipe.named_steps["scaler"].n_samples_seen_),
    }
    return preds, info
