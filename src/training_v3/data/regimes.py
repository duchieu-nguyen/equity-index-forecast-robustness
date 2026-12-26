"""Expanding-quantile volatility regimes (5 specifications) and calendar block metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils.config_loader import resolve_path


def compute_expanding_regime_series(
    daily_returns: pd.Series,
    window: int,
    lower_pct: int,
    upper_pct: int,
    min_history: int = 252,
) -> pd.DataFrame:
    """
    Classify daily volatility regimes strictly using expanding historical quantiles
    available at each close t (no retrospective backfill for real-time labels).
    Warm-up dates before min_history valid rolling volatility observations receive 'Warmup_Unlabeled'.
    """
    vol = daily_returns.rolling(int(window)).std(ddof=1)
    hist = vol.expanding(min_periods=int(min_history))
    q_low = hist.quantile(lower_pct / 100.0)
    q_high = hist.quantile(upper_pct / 100.0)

    valid = vol.notna() & q_low.notna() & q_high.notna()
    labels = np.where(
        ~valid,
        "Warmup_Unlabeled",
        np.where(vol <= q_low, "Low", np.where(vol <= q_high, "Normal", "High")),
    )
    return pd.DataFrame(
        {
            "volatility": vol,
            "q_low": q_low,
            "q_high": q_high,
            "regime": labels,
        },
        index=daily_returns.index,
    )


def assign_calendar_block(
    dates: pd.Series | pd.DatetimeIndex,
    split_values: pd.Series | np.ndarray,
    cfg: dict[str, Any],
) -> tuple[pd.Series, pd.Series]:
    """
    Assign calendar_block and h3_block_eligible metadata without deleting any dates.
    """
    dts = pd.DatetimeIndex(dates)
    splits = np.asarray(split_values)
    blocks = np.full(len(dts), "Train_PreVal", dtype=object)
    eligible = np.zeros(len(dts), dtype=bool)

    val_blocks = cfg["calendar_blocks"]["validation"]
    hold_blocks = cfg["calendar_blocks"]["holdout"]
    excluded_hold = set(cfg["calendar_blocks"].get("holdout_h3_excluded_blocks", []))

    for name, (start_s, end_s) in val_blocks.items():
        mask = (splits == 2) & (dts >= pd.Timestamp(start_s)) & (dts <= pd.Timestamp(end_s))
        blocks[mask] = name
        eligible[mask] = True

    for name, (start_s, end_s) in hold_blocks.items():
        mask = (splits == 3) & (dts >= pd.Timestamp(start_s)) & (dts <= pd.Timestamp(end_s))
        blocks[mask] = name
        eligible[mask] = name not in excluded_hold

    return pd.Series(blocks, index=range(len(dts))), pd.Series(eligible, index=range(len(dts)))


def build_forecast_calendar_metadata(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """
    Build common forecast calendar table with all 5 expanding-quantile regime columns,
    calendar_block, h3_block_eligible, Split, and Val_Fold.
    """
    root = Path(cfg["_meta"]["repo_root"])
    daily_path = resolve_path(cfg["paths"]["daily_returns"], root)
    daily_df = pd.read_csv(daily_path, parse_dates=["Date"], float_precision="round_trip")
    daily_df = daily_df.sort_values("Date").set_index("Date")
    ret_series = daily_df["Return_1D"]

    min_hist = int(cfg["regimes"]["min_history"])
    cal = pd.DataFrame(
        {
            "forecast_origin": df["Date"].values,
            "split": df["Split"].astype(int).values,
            "val_fold": df["Val_Fold"].astype(int).values,
        }
    )

    for h_step in cfg["data"]["horizon_steps"].values():
        cal[f"target_end_date_{h_step}D"] = df[f"Target_End_{h_step}"].values

    for reg_col, r_cfg in cfg["regimes"]["configurations"].items():
        res = compute_expanding_regime_series(
            ret_series,
            window=r_cfg["window"],
            lower_pct=r_cfg["lower_pct"],
            upper_pct=r_cfg["upper_pct"],
            min_history=min_hist,
        )
        cal[reg_col] = pd.DatetimeIndex(df["Date"]).map(res["regime"]).values
        if reg_col == "regime_20_33_67":
            cal["volatility_20d"] = pd.DatetimeIndex(df["Date"]).map(res["volatility"]).values
            cal["q_low_20_33_67"] = pd.DatetimeIndex(df["Date"]).map(res["q_low"]).values
            cal["q_high_20_33_67"] = pd.DatetimeIndex(df["Date"]).map(res["q_high"]).values

    blocks, eligible = assign_calendar_block(df["Date"], df["Split"].values, cfg)
    cal["calendar_block"] = blocks.values
    cal["h3_block_eligible"] = eligible.values

    # Verify baseline holdout counts match manuscript expectations when running full dataset
    hold_mask = cal["split"] == 3
    if int(hold_mask.sum()) == int(cfg["data"]["expected_holdout_rows"]):
        counts = cal.loc[hold_mask, "regime_20_33_67"].value_counts().to_dict()
        expected = cfg["regimes"]["expected_baseline_holdout_counts"]
        for k, v in expected.items():
            if int(counts.get(k, 0)) != int(v):
                raise ValueError(
                    f"Holdout baseline regime count mismatch for {k}: got {counts.get(k, 0)}, expected {v}."
                )
        # Ensure no Warmup_Unlabeled exists in validation or holdout
        for reg_col in cfg["regimes"]["configurations"]:
            eval_labels = cal.loc[cal["split"].isin([2, 3]), reg_col]
            if (eval_labels == "Warmup_Unlabeled").any():
                raise ValueError(f"Unexpected Warmup_Unlabeled in evaluation split for {reg_col}.")

    return cal

