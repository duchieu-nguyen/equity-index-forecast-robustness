"""Trading-calendar indexing, target_end_date tracking, and purge-boundary assertions."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def load_trading_calendar(raw_sp500_path: str | Path) -> pd.DatetimeIndex:
    """Load the exact S&P 500 trading calendar from raw data."""
    df = pd.read_csv(raw_sp500_path, usecols=["Date"], parse_dates=["Date"])
    idx = pd.DatetimeIndex(df["Date"])
    if not idx.is_unique or not idx.is_monotonic_increasing:
        raise ValueError("Raw S&P 500 trading calendar must be strictly increasing with unique dates.")
    return idx


def compute_target_end_dates(
    origins: pd.DatetimeIndex | pd.Series | Iterable[pd.Timestamp],
    horizon_steps: int,
    trading_days: pd.DatetimeIndex,
) -> pd.DatetimeIndex:
    """Map each forecast origin t to exact trading-day target_end_date t + h."""
    if horizon_steps < 1:
        raise ValueError(f"horizon_steps must be >= 1, got {horizon_steps}")
    origin_idx = pd.DatetimeIndex(origins)
    pos = trading_days.get_indexer(origin_idx)
    if len(pos) == 0:
        return pd.DatetimeIndex([])
    if (pos < 0).any():
        missing = origin_idx[pos < 0][:5].tolist()
        raise ValueError(f"Origins missing from trading calendar: {missing}")
    end_pos = pos + int(horizon_steps)
    if (end_pos >= len(trading_days)).any():
        overflow = origin_idx[end_pos >= len(trading_days)][:5].tolist()
        raise ValueError(
            f"Target end date overflows trading calendar for h={horizon_steps}: {overflow}"
        )
    return trading_days[end_pos]


def assert_target_end_boundary(
    train_origins: pd.DatetimeIndex | pd.Series,
    first_eval_origin: pd.Timestamp | str,
    horizon_steps: int,
    trading_days: pd.DatetimeIndex,
    boundary_name: str,
) -> pd.Timestamp:
    """
    Assert after-close temporal availability:
        max(training_target_end_date) <= first_evaluation_forecast_close
    Returns the maximum training target_end_date.
    """
    first_eval = pd.Timestamp(first_eval_origin)
    if first_eval not in trading_days:
        raise ValueError(f"{boundary_name}: first_eval_origin {first_eval.date()} not in trading calendar.")
    origins = pd.DatetimeIndex(train_origins)
    if len(origins) == 0:
        raise ValueError(f"{boundary_name}: empty training origins.")
    if not origins.is_monotonic_increasing or not origins.is_unique:
        raise ValueError(f"{boundary_name}: training origins must be strictly increasing and unique.")

    target_ends = compute_target_end_dates(origins, horizon_steps, trading_days)
    max_end = target_ends.max()
    if max_end > first_eval:
        raise ValueError(
            f"LEAKAGE DETECTED at {boundary_name} (h={horizon_steps}): "
            f"max(training_target_end_date)={max_end.date()} > "
            f"first_eval_origin={first_eval.date()}."
        )
    return max_end


def filter_eligible_origins_by_target_end(
    df: pd.DataFrame,
    first_eval_origin: pd.Timestamp | str,
    horizon_steps: int,
    trading_days: pd.DatetimeIndex,
    boundary_name: str,
) -> tuple[pd.DataFrame, int, pd.Timestamp]:
    """
    Filter training rows strictly by actual target_end_date <= first_eval_origin.
    Returns (eligible_df, n_purged, max_target_end_date).
    """
    first_eval = pd.Timestamp(first_eval_origin)
    target_ends = compute_target_end_dates(df["Date"], horizon_steps, trading_days)
    mask = target_ends <= first_eval
    n_purged = int((~mask).sum())
    eligible = df.loc[mask].copy()
    if eligible.empty:
        raise ValueError(f"{boundary_name}: no eligible training observations after purging.")
    max_end = assert_target_end_boundary(
        eligible["Date"], first_eval, horizon_steps, trading_days, boundary_name
    )
    return eligible, n_purged, max_end


def purged_expanding_inner_cv(
    train_dates: pd.DatetimeIndex | pd.Series,
    horizon_steps: int,
    n_splits: int,
    trading_days: pd.DatetimeIndex,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Create expanding-window chronological inner CV splits with exact target_end_date purging.
    Every inner split is verified so max(inner_train target_end_date) <= first_inner_val_date.
    """
    dates = pd.DatetimeIndex(train_dates)
    gap = int(horizon_steps) - 1
    tscv = TimeSeriesSplit(n_splits=int(n_splits), gap=gap)
    verified_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for split_idx, (tr_idx, va_idx) in enumerate(tscv.split(dates), start=1):
        tr_dates = dates[tr_idx]
        first_va = dates[va_idx[0]]
        # Double-check via actual target_end_date (not only row-count gap)
        tr_ends = compute_target_end_dates(tr_dates, horizon_steps, trading_days)
        valid_mask = tr_ends <= first_va
        tr_idx_clean = tr_idx[valid_mask]
        if len(tr_idx_clean) == 0:
            raise ValueError(f"Inner CV split {split_idx} (h={horizon_steps}) has 0 eligible training rows.")
        assert_target_end_boundary(
            dates[tr_idx_clean], first_va, horizon_steps, trading_days, f"inner_cv_split_{split_idx}"
        )
        verified_splits.append((tr_idx_clean, va_idx))
    return verified_splits

