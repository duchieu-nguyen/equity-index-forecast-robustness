"""Dataset loading, raw-to-processed verification, and feature/target construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils.config_loader import resolve_path
from ..utils.io_atomic import sha256_file
from .calendar import compute_target_end_dates, load_trading_calendar


def build_features_and_targets_from_raw(
    raw_sp500_df: pd.DataFrame,
    raw_vix_df: pd.DataFrame,
    common_start: str = "1990-01-02",
    common_end: str = "2026-09-28",
    horizon_steps: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Reconstruct the aligned feature/target dataframe purely from raw S&P 500 & VIX files.
    Used both for independent integrity verification and future-perturbation leakage tests.
    """
    if horizon_steps is None:
        horizon_steps = {"1D": 1, "5D": 5, "20D": 20, "60D": 60, "120D": 120}

    sp = raw_sp500_df.copy()
    sp["Date"] = pd.to_datetime(sp["Date"])
    sp = sp.sort_values("Date").reset_index(drop=True)
    sp = sp[(sp["Date"] >= pd.Timestamp(common_start)) & (sp["Date"] <= pd.Timestamp(common_end))].copy()
    sp = sp.reset_index(drop=True)

    vix = raw_vix_df.copy()
    vix_date_col = "observation_date" if "observation_date" in vix.columns else "Date"
    vix["Date"] = pd.to_datetime(vix[vix_date_col])
    vix = vix[["Date", "VIXCLS"]].sort_values("Date").reset_index(drop=True)
    vix["VIXCLS"] = pd.to_numeric(vix["VIXCLS"], errors="coerce")

    merged = pd.merge(sp, vix, on="Date", how="left")
    vix_missing_before_ffill = int(merged["VIXCLS"].isna().sum())
    merged["VIXCLS"] = merged["VIXCLS"].ffill()

    # Daily log return; preserve t=0 via ln(Close_0 / Open_0)
    close = merged["Close"].astype(float)
    open_p = merged["Open"].astype(float)
    ret_1d = np.log(close / close.shift(1))
    ret_1d.iloc[0] = np.log(close.iloc[0] / open_p.iloc[0])
    merged["Return_1D"] = ret_1d

    # Multi-horizon targets: Y(t, h) = ln(Close_{t+h} / Close_t)
    for h_label, h in horizon_steps.items():
        merged[f"Target_{h}"] = np.log(close.shift(-h) / close)

    # Zero-volume anomaly handling (e.g. 2023-05-24)
    zero_vol_dates = merged.loc[merged["Volume"] == 0, "Date"].dt.strftime("%Y-%m-%d").tolist()
    vol_clean = merged["Volume"].astype(float).replace(0.0, np.nan).ffill()

    # 16 strictly trailing/at-close predictors across 6 groups
    merged["Return_lag_1"] = ret_1d.shift(1)
    merged["Return_lag_5"] = ret_1d.shift(5)
    merged["Return_lag_20"] = ret_1d.shift(20)

    merged["Momentum_5D"] = ret_1d.rolling(5).sum()
    merged["Momentum_20D"] = ret_1d.rolling(20).sum()
    merged["Momentum_60D"] = ret_1d.rolling(60).sum()

    merged["Volatility_5D"] = ret_1d.rolling(5).std(ddof=1)
    merged["Volatility_20D"] = ret_1d.rolling(20).std(ddof=1)
    merged["Volatility_60D"] = ret_1d.rolling(60).std(ddof=1)

    merged["VIX_lag_1"] = merged["VIXCLS"].shift(1)
    merged["VIX_change_1D"] = merged["VIXCLS"].diff(1)
    merged["VIX_pct_change_1D"] = merged["VIXCLS"].pct_change(1)

    merged["HL_range"] = (merged["High"].astype(float) - merged["Low"].astype(float)) / close
    merged["OC_return"] = (close - open_p) / open_p
    merged["Volume_change"] = vol_clean.pct_change(1)

    meta = {
        "aligned_rows": int(len(merged)),
        "vix_missing_on_aligned_dates_ffilled": vix_missing_before_ffill,
        "zero_volume_dates_ffilled": zero_vol_dates,
    }
    return merged, meta


def load_verified_dataset(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DatetimeIndex, dict[str, Any]]:
    """
    Load the locked processed dataset (3.0.3_val_folds.csv), attach exact target_end_date
    columns from the raw S&P 500 trading calendar, and verify integrity & checksums.
    """
    root = Path(cfg["_meta"]["repo_root"])
    raw_sp_path = resolve_path(cfg["paths"]["raw_sp500"], root)
    raw_vix_path = resolve_path(cfg["paths"]["raw_vix"], root)
    proc_path = resolve_path(cfg["paths"]["processed_dataset"], root)

    trading_days = load_trading_calendar(raw_sp_path)
    df = pd.read_csv(proc_path, parse_dates=["Date"], float_precision="round_trip")
    df = df.sort_values("Date").reset_index(drop=True)

    # Structural integrity checks
    if not df["Date"].is_unique or not df["Date"].is_monotonic_increasing:
        raise ValueError("Processed dataset dates must be unique and strictly chronological.")
    num_cols = df.select_dtypes(include=[np.number]).columns
    if df[num_cols].isna().any().any():
        raise ValueError("Processed dataset contains NaN values.")
    if np.isinf(df[num_cols]).any().any():
        raise ValueError("Processed dataset contains Inf/-Inf values.")

    # Attach exact target_end_date columns for all horizons using trading calendar
    for h_label, h_step in cfg["data"]["horizon_steps"].items():
        df[f"Target_End_{h_step}"] = compute_target_end_dates(df["Date"], h_step, trading_days)

    checksums = {
        "raw_sp500_sha256": sha256_file(raw_sp_path),
        "raw_vix_sha256": sha256_file(raw_vix_path),
        "processed_dataset_sha256": sha256_file(proc_path),
    }

    return df, trading_days, checksums


def get_feature_subsets(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Return full feature set + 6 single-group and 2 joint-group ablation subsets."""
    all_features = list(cfg["data"]["features"])
    groups = cfg["data"]["feature_groups"]
    subsets: dict[str, list[str]] = {"Full_Model": all_features}

    for g_name, cols in groups.items():
        subsets[f"wo_{g_name}"] = [c for c in all_features if c not in cols]

    if cfg.get("ablation", {}).get("include_joint_groups", True):
        for j_name, g_list in cfg["data"]["joint_ablation_groups"].items():
            dropped = {c for g in g_list for c in groups[g]}
            subsets[f"wo_{j_name}"] = [c for c in all_features if c not in dropped]

    return subsets

