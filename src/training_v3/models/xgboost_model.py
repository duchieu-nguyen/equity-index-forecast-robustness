"""
XGBoost model with Optuna TPE tuning (Section 4.4) and TC5 tree/constant-prediction diagnostics.
- gamma and reg_alpha explicitly include 0.0 alongside LogUniform positive ranges.
- Constant-prediction models are preserved when they win legitimately on internal validation,
  and fully documented via xgboost_tree_diagnostics.csv.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
import pandas as pd
from xgboost import XGBRegressor

from ..data.calendar import filter_eligible_origins_by_target_end


def compute_xgboost_tree_diagnostics(
    model: XGBRegressor,
    y_train: np.ndarray,
    y_eval: np.ndarray,
    y_pred: np.ndarray,
    val_rmse: float,
    constant_atol: float = 1e-12,
) -> dict[str, Any]:
    """Compute full TC5 tree structure and prediction dispersion diagnostics."""
    booster = model.get_booster()
    trees_df = booster.trees_to_dataframe()
    total_trees = int(trees_df["Tree"].nunique()) if not trees_df.empty else 0
    is_leaf = trees_df["Feature"] == "Leaf"
    total_leaves = int(is_leaf.sum())
    total_splits = int((~is_leaf).sum())
    trees_with_splits = int(trees_df.loc[~is_leaf, "Tree"].nunique()) if total_splits > 0 else 0

    pred_std = float(np.std(y_pred, ddof=1)) if len(y_pred) > 1 else 0.0
    # Count unique predictions up to numerical tolerance
    sorted_p = np.sort(np.asarray(y_pred, dtype=np.float64))
    if len(sorted_p) == 0:
        n_unique = 0
    else:
        n_unique = int(1 + np.sum(np.diff(sorted_p) > float(constant_atol)))

    is_constant = bool(n_unique <= 1 or pred_std <= float(constant_atol))
    train_mean = float(np.mean(y_train))
    pred_mean = float(np.mean(y_pred))

    return {
        "total_trees": total_trees,
        "trees_with_splits": trees_with_splits,
        "total_split_count": total_splits,
        "total_leaves": total_leaves,
        "prediction_std": pred_std,
        "prediction_mean": pred_mean,
        "unique_predictions_tol": n_unique,
        "is_constant_prediction": is_constant,
        "eligible_train_mean": train_mean,
        "abs_diff_pred_mean_vs_train_mean": float(abs(pred_mean - train_mean)),
        "target_train_std": float(np.std(y_train, ddof=1)) if len(y_train) > 1 else 0.0,
        "target_eval_std": float(np.std(y_eval, ddof=1)) if len(y_eval) > 1 else 0.0,
        "internal_val_rmse": float(val_rmse) if (val_rmse is not None and np.isfinite(val_rmse)) else None,
    }


def _suggest_xgb_params(trial: optuna.Trial, space: dict[str, Any]) -> dict[str, Any]:
    """Sample XGBoost hyperparameters with explicit zero support for gamma and reg_alpha."""
    gamma_is_zero = trial.suggest_categorical("gamma_is_zero", [True, False])
    if gamma_is_zero:
        gamma = 0.0
    else:
        gamma = trial.suggest_float(
            "gamma_pos",
            float(space["gamma_pos"]["min"]),
            float(space["gamma_pos"]["max"]),
            log=bool(space["gamma_pos"].get("log", True)),
        )

    alpha_is_zero = trial.suggest_categorical("reg_alpha_is_zero", [True, False])
    if alpha_is_zero:
        reg_alpha = 0.0
    else:
        reg_alpha = trial.suggest_float(
            "reg_alpha_pos",
            float(space["reg_alpha_pos"]["min"]),
            float(space["reg_alpha_pos"]["max"]),
            log=bool(space["reg_alpha_pos"].get("log", True)),
        )

    return {
        "n_estimators": trial.suggest_int(
            "n_estimators",
            int(space["n_estimators"]["min"]),
            int(space["n_estimators"]["max"]),
            step=int(space["n_estimators"]["step"]),
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            float(space["learning_rate"]["min"]),
            float(space["learning_rate"]["max"]),
            log=bool(space["learning_rate"].get("log", True)),
        ),
        "max_depth": trial.suggest_int(
            "max_depth", int(space["max_depth"]["min"]), int(space["max_depth"]["max"])
        ),
        "min_child_weight": trial.suggest_int(
            "min_child_weight",
            int(space["min_child_weight"]["min"]),
            int(space["min_child_weight"]["max"]),
        ),
        "subsample": trial.suggest_float(
            "subsample", float(space["subsample"]["min"]), float(space["subsample"]["max"])
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            float(space["colsample_bytree"]["min"]),
            float(space["colsample_bytree"]["max"]),
        ),
        "gamma": float(gamma),
        "reg_alpha": float(reg_alpha),
        "reg_lambda": trial.suggest_float(
            "reg_lambda",
            float(space["reg_lambda"]["min"]),
            float(space["reg_lambda"]["max"]),
            log=bool(space["reg_lambda"].get("log", True)),
        ),
    }


def tune_and_fit_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_dates: pd.DatetimeIndex,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    horizon_steps: int,
    trading_days: pd.DatetimeIndex,
    xgb_cfg: dict[str, Any],
    internal_val_ratio: float = 0.15,
    sampler_seed: int = 42,
    fixed_params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Tune XGBoost via Optuna TPE on purged internal validation (final 15% of eligible dev),
    refit on full eligible outer training set, and compute TC5 tree diagnostics.
    """
    random_state = int(xgb_cfg.get("random_state", 42))
    tree_method = str(xgb_cfg.get("tree_method", "hist"))
    n_jobs = int(xgb_cfg.get("n_jobs", -1))
    atol = float(xgb_cfg.get("constant_prediction_atol", 1e-12))

    trial_records: list[dict[str, Any]] = []

    if fixed_params is not None:
        best_params = {k: v for k, v in fixed_params.items()}
        best_val_rmse = None
    else:
        n_elig = len(X_train)
        split_idx = int(n_elig * (1.0 - float(internal_val_ratio)))
        val_inner_dates = train_dates[split_idx:]
        pre_df = pd.DataFrame({"Date": train_dates[:split_idx], "idx": np.arange(split_idx)})
        elig_in_df, _, _ = filter_eligible_origins_by_target_end(
            pre_df, val_inner_dates[0], horizon_steps, trading_days, "xgb_internal_val"
        )
        tr_in_idx = elig_in_df["idx"].to_numpy(dtype=int)
        X_tr_in, y_tr_in = X_train[tr_in_idx], y_train[tr_in_idx]
        X_va_in, y_va_in = X_train[split_idx:], y_train[split_idx:]

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        space = xgb_cfg["search_space"]
        n_trials = int(xgb_cfg["n_trials"])

        def objective(trial: optuna.Trial) -> float:
            params = _suggest_xgb_params(trial, space)
            m_in = XGBRegressor(
                **params,
                random_state=random_state,
                tree_method=tree_method,
                n_jobs=n_jobs,
            )
            m_in.fit(X_tr_in, y_tr_in)
            p_in = m_in.predict(X_va_in)
            rmse = float(np.sqrt(np.mean((y_va_in - p_in) ** 2)))
            trial_records.append(
                {
                    "trial_number": int(trial.number),
                    "val_rmse": rmse,
                    **params,
                }
            )
            return rmse

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=int(sampler_seed)),
        )
        study.optimize(objective, n_trials=n_trials)
        best_trial = study.best_trial
        best_val_rmse = float(best_trial.value)
        best_rec = next(r for r in trial_records if r["trial_number"] == best_trial.number)
        best_params = {
            k: best_rec[k]
            for k in [
                "n_estimators",
                "learning_rate",
                "max_depth",
                "min_child_weight",
                "subsample",
                "colsample_bytree",
                "gamma",
                "reg_alpha",
                "reg_lambda",
            ]
        }

    final_model = XGBRegressor(
        **best_params,
        random_state=random_state,
        tree_method=tree_method,
        n_jobs=n_jobs,
    )
    final_model.fit(X_train, y_train)
    preds = final_model.predict(X_eval).astype(np.float64)

    diag = compute_xgboost_tree_diagnostics(
        final_model, y_train, y_eval, preds, best_val_rmse, constant_atol=atol
    )

    info = {
        "best_params": best_params,
        "best_val_rmse": best_val_rmse,
        "trials": trial_records,
        "tree_diagnostics": diag,
    }
    return preds, info
