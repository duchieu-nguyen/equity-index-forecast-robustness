"""Leakage-controlled split preparation, sequence windowing, and TC6 sample-size tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .calendar import (
    assert_target_end_boundary,
    filter_eligible_origins_by_target_end,
)


@dataclass
class PreparedTabularSplit:
    X_train: np.ndarray
    y_train: np.ndarray
    train_dates: pd.DatetimeIndex
    X_eval: np.ndarray
    y_eval: np.ndarray
    eval_dates: pd.DatetimeIndex
    y_hm: np.ndarray
    scaler: StandardScaler | None
    sample_audit: dict[str, Any]


@dataclass
class PreparedSequenceSplit:
    X_train_inner: np.ndarray
    y_train_inner: np.ndarray
    train_inner_dates: pd.DatetimeIndex
    X_val_inner: np.ndarray
    y_val_inner: np.ndarray
    val_inner_dates: pd.DatetimeIndex
    X_inner_history: np.ndarray
    X_eval: np.ndarray
    y_eval: np.ndarray
    eval_dates: pd.DatetimeIndex
    X_outer_history: np.ndarray
    y_hm: np.ndarray
    scaler: StandardScaler
    sample_audit: dict[str, Any]


def get_outer_splits(
    df: pd.DataFrame,
    folds: list[int] | None = None,
    smoke_dev_only: bool = False,
    smoke_max_train_rows: int = 600,
    smoke_eval_rows: int = 40,
) -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """
    Return chronological outer validation splits (fold, train_df, eval_df).
    In smoke_dev_only mode, slices a compact development-only window without touching holdout.
    """
    target_folds = folds if folds is not None else [1, 2, 3, 4, 5]
    splits: list[tuple[int, pd.DataFrame, pd.DataFrame]] = []
    for fold in target_folds:
        val_df = df[df["Val_Fold"] == fold].copy()
        if val_df.empty:
            raise ValueError(f"No rows for Val_Fold == {fold}")
        val_start_pos = int(val_df.index[0])
        train_df = df.iloc[:val_start_pos].copy()
        if smoke_dev_only:
            train_df = train_df.iloc[-int(smoke_max_train_rows):].copy()
            val_df = val_df.iloc[:int(smoke_eval_rows)].copy()
        splits.append((int(fold), train_df.reset_index(drop=True), val_df.reset_index(drop=True)))
    return splits


def get_holdout_split(
    df: pd.DataFrame,
    smoke_dev_only: bool = False,
    smoke_max_train_rows: int = 600,
    smoke_eval_rows: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (dev_df, holdout_df).
    In smoke_dev_only mode, evaluates on the final smoke_eval_rows of Split 2 (development-only)
    so smoke tests never touch Split 3 holdout.
    """
    if smoke_dev_only:
        dev = df[df["Split"].isin([1, 2])].reset_index(drop=True)
        eval_df = dev.iloc[-int(smoke_eval_rows):].copy().reset_index(drop=True)
        train_df = dev.iloc[-(int(smoke_max_train_rows) + int(smoke_eval_rows)):-int(smoke_eval_rows)].copy().reset_index(drop=True)
        return train_df, eval_df
    train_df = df[df["Split"].isin([1, 2])].copy().reset_index(drop=True)
    test_df = df[df["Split"] == 3].copy().reset_index(drop=True)
    return train_df, test_df


def prepare_tabular_split(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    horizon_label: str,
    horizon_steps: int,
    feature_cols: list[str],
    trading_days: pd.DatetimeIndex,
    scale: bool = False,
    boundary_name: str = "tabular_split",
) -> PreparedTabularSplit:
    """
    Prepare tabular train/eval arrays with exact target_end_date purging and
    strictly isolated StandardScaler fitting.
    """
    target_col = f"Target_{horizon_steps}"
    first_eval_date = pd.Timestamp(eval_df["Date"].iloc[0])

    eligible_train, n_outer_purged, max_train_end = filter_eligible_origins_by_target_end(
        train_df, first_eval_date, horizon_steps, trading_days, boundary_name
    )

    X_train = eligible_train[feature_cols].to_numpy(dtype=np.float64)
    y_train = eligible_train[target_col].to_numpy(dtype=np.float64)
    X_eval = eval_df[feature_cols].to_numpy(dtype=np.float64)
    y_eval = eval_df[target_col].to_numpy(dtype=np.float64)

    scaler: StandardScaler | None = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_eval = scaler.transform(X_eval)

    y_hm = np.full(len(y_eval), float(np.mean(y_train)), dtype=np.float64)

    audit = {
        "boundary": boundary_name,
        "horizon": horizon_label,
        "raw_dev_obs": int(len(train_df)),
        "outer_purged_obs": int(n_outer_purged),
        "eligible_after_outer_purge": int(len(eligible_train)),
        "internal_val_obs": 0,
        "internal_train_obs": int(len(eligible_train)),
        "removed_by_internal_purge": 0,
        "lookback": 1,
        "effective_train_sequences": int(len(eligible_train)),
        "effective_val_sequences": 0,
        "forecast_origins": int(len(eval_df)),
        "train_start_date": str(eligible_train["Date"].iloc[0].date()),
        "train_end_date": str(eligible_train["Date"].iloc[-1].date()),
        "max_train_target_end_date": str(max_train_end.date()),
        "first_val_date": None,
        "max_selection_target_end_date": str(max_train_end.date()),
        "first_eval_date": str(first_eval_date.date()),
    }

    return PreparedTabularSplit(
        X_train=X_train,
        y_train=y_train,
        train_dates=pd.DatetimeIndex(eligible_train["Date"]),
        X_eval=X_eval,
        y_eval=y_eval,
        eval_dates=pd.DatetimeIndex(eval_df["Date"]),
        y_hm=y_hm,
        scaler=scaler,
        sample_audit=audit,
    )


def prepare_sequence_split(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    horizon_label: str,
    horizon_steps: int,
    feature_cols: list[str],
    trading_days: pd.DatetimeIndex,
    internal_val_ratio: float = 0.15,
    boundary_name: str = "sequence_split",
) -> PreparedSequenceSplit:
    """
    Prepare sequence model split with:
    1. Exact outer target_end_date purge (max target_end_date <= first_eval_date).
    2. Chronological internal validation = final `internal_val_ratio` of eligible origins.
    3. Exact internal target_end_date purge before internal validation boundary.
    4. StandardScaler fit STRICTLY on internal training data (before internal purge & val).
    5. Continuous observed feature histories (including purge-gap features, NEVER purge-gap labels)
       so evaluation origins are never dropped due to lookback.
    """
    target_col = f"Target_{horizon_steps}"
    first_eval_date = pd.Timestamp(eval_df["Date"].iloc[0])

    # 1. Outer purge by actual target_end_date
    eligible_dev, n_outer_purged, max_outer_end = filter_eligible_origins_by_target_end(
        train_df, first_eval_date, horizon_steps, trading_days, f"{boundary_name}_outer"
    )

    # 2. Internal chronological validation split (final 15% of eligible dev)
    n_elig = len(eligible_dev)
    split_idx = int(n_elig * (1.0 - float(internal_val_ratio)))
    if not (0 < split_idx < n_elig):
        raise ValueError(f"{boundary_name}: invalid internal split index {split_idx} for n={n_elig}")

    val_inner_df = eligible_dev.iloc[split_idx:].copy()
    pre_inner_df = eligible_dev.iloc[:split_idx].copy()
    first_inner_val_date = pd.Timestamp(val_inner_df["Date"].iloc[0])

    # 3. Internal purge by actual target_end_date
    train_inner_df, n_inner_purged, max_inner_train_end = filter_eligible_origins_by_target_end(
        pre_inner_df, first_inner_val_date, horizon_steps, trading_days, f"{boundary_name}_inner"
    )
    # Selection labels (internal val) must also end <= first_eval_date
    max_selection_end = assert_target_end_boundary(
        val_inner_df["Date"], first_eval_date, horizon_steps, trading_days, f"{boundary_name}_selection"
    )

    # 4. Scaler fit STRICTLY on train_inner_df
    scaler = StandardScaler()
    X_train_inner_raw = train_inner_df[feature_cols].to_numpy(dtype=np.float64)
    scaler.fit(X_train_inner_raw)

    X_train_inner = scaler.transform(X_train_inner_raw)
    y_train_inner = train_inner_df[target_col].to_numpy(dtype=np.float64)

    X_val_inner = scaler.transform(val_inner_df[feature_cols].to_numpy(dtype=np.float64))
    y_val_inner = val_inner_df[target_col].to_numpy(dtype=np.float64)

    # Continuous observed feature histories (includes purge-gap X, never purge-gap y)
    X_inner_history = scaler.transform(pre_inner_df[feature_cols].to_numpy(dtype=np.float64))
    X_outer_history = scaler.transform(train_df[feature_cols].to_numpy(dtype=np.float64))

    X_eval = scaler.transform(eval_df[feature_cols].to_numpy(dtype=np.float64))
    y_eval = eval_df[target_col].to_numpy(dtype=np.float64)

    # Historical Mean benchmark from eligible outer dev (same as tabular HM)
    y_hm = np.full(len(y_eval), float(np.mean(eligible_dev[target_col].to_numpy(dtype=np.float64))), dtype=np.float64)

    audit = {
        "boundary": boundary_name,
        "horizon": horizon_label,
        "raw_dev_obs": int(len(train_df)),
        "outer_purged_obs": int(n_outer_purged),
        "eligible_after_outer_purge": int(n_elig),
        "internal_val_obs": int(len(val_inner_df)),
        "internal_train_obs": int(len(train_inner_df)),
        "removed_by_internal_purge": int(n_inner_purged),
        "forecast_origins": int(len(eval_df)),
        "train_start_date": str(train_inner_df["Date"].iloc[0].date()),
        "train_end_date": str(train_inner_df["Date"].iloc[-1].date()),
        "max_train_target_end_date": str(max_inner_train_end.date()),
        "first_val_date": str(first_inner_val_date.date()),
        "max_selection_target_end_date": str(max_selection_end.date()),
        "first_eval_date": str(first_eval_date.date()),
        "scaler_n_samples_seen": int(scaler.n_samples_seen_),
    }

    return PreparedSequenceSplit(
        X_train_inner=X_train_inner,
        y_train_inner=y_train_inner,
        train_inner_dates=pd.DatetimeIndex(train_inner_df["Date"]),
        X_val_inner=X_val_inner,
        y_val_inner=y_val_inner,
        val_inner_dates=pd.DatetimeIndex(val_inner_df["Date"]),
        X_inner_history=X_inner_history,
        X_eval=X_eval,
        y_eval=y_eval,
        eval_dates=pd.DatetimeIndex(eval_df["Date"]),
        X_outer_history=X_outer_history,
        y_hm=y_hm,
        scaler=scaler,
        sample_audit=audit,
    )


def build_training_sequences(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create strictly trailing training windows [t-L+1 .. t] aligned to y_train[t]."""
    if lookback < 1 or len(X_train) < lookback or len(X_train) != len(y_train):
        raise ValueError(f"Invalid training sequence shape: n={len(X_train)}, lookback={lookback}")
    win = np.lib.stride_tricks.sliding_window_view(X_train, int(lookback), axis=0)
    X_seq = win.swapaxes(1, 2).astype(np.float32, order="C", copy=True)
    y_seq = np.asarray(y_train[int(lookback) - 1:], dtype=np.float32)
    return X_seq, y_seq


def build_evaluation_sequences(
    X_history: np.ndarray,
    X_eval: np.ndarray,
    lookback: int,
) -> np.ndarray:
    """
    Create strictly trailing evaluation windows [t-L+1 .. t] for every origin in X_eval,
    drawing prior feature context from X_history (never using future features or purge labels).
    """
    L = int(lookback)
    if L < 1 or len(X_history) < L - 1 or len(X_eval) == 0:
        raise ValueError(
            f"Invalid evaluation window request: history={len(X_history)}, eval={len(X_eval)}, L={L}"
        )
    if L == 1:
        return X_eval[:, None, :].astype(np.float32, order="C", copy=True)
    tail = X_history[len(X_history) - (L - 1):]
    combined = np.concatenate([tail, X_eval], axis=0)
    win = np.lib.stride_tricks.sliding_window_view(combined, L, axis=0)
    return win.swapaxes(1, 2).astype(np.float32, order="C", copy=True)

