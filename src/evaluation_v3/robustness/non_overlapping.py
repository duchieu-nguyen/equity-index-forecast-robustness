"""Non-Overlapping Forecast Origin Robustness Analysis (Section 14).

For each horizon h:
- Constructs chronological subsamples spaced h trading sessions apart across ALL
  admissible starting offsets 0 .. h-1.
- Never selects the best offset; reports full offset-level metrics and dispersion
  across offsets.
- Explicitly flags limited independent information when sample size < threshold
  (especially at 120D where 1,362 / 120 ~= 11-12 non-overlapping observations).
- Supplementary only; does NOT replace the common-origin primary evaluation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ..metrics.accuracy import compute_accuracy_metrics


def evaluate_non_overlapping(
    holdout_ref_df: pd.DataFrame,
    models: List[str],
    horizons: List[str],
    horizon_days: Dict[str, int],
    small_sample_threshold: int = 25,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    offset_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for hz in horizons:
        h = int(horizon_days[hz])
        for m in models:
            g = holdout_ref_df[(holdout_ref_df["model"] == m) & (holdout_ref_df["horizon"] == hz)].sort_values("forecast_origin")
            if g.empty:
                continue
            yt = g["y_true"].to_numpy(dtype=float)
            yp = g["y_pred"].to_numpy(dtype=float)
            yb = g["y_hm"].to_numpy(dtype=float)
            T = len(yt)

            r2_list = []
            d_list = []
            n_list = []
            for offset in range(h):
                idx = np.arange(offset, T, h)
                if len(idx) == 0:
                    continue
                met = compute_accuracy_metrics(yt[idx], yp[idx], yb[idx])
                n_obs = met["n"]
                n_list.append(n_obs)
                r2_list.append(met["oos_r2"])
                d_list.append(met["mean_d"])
                offset_rows.append({
                    "model": m,
                    "horizon": hz,
                    "horizon_days": h,
                    "offset": int(offset),
                    "n_non_overlapping": int(n_obs),
                    "small_sample_flag": bool(n_obs < int(small_sample_threshold)),
                    "oos_r2": met["oos_r2"],
                    "mean_d": met["mean_d"],
                    "rmse": met["rmse"],
                    "mae": met["mae"],
                    "da": met["da"],
                })

            valid_r2 = np.array([v for v in r2_list if np.isfinite(v)], dtype=float)
            min_n = int(min(n_list)) if n_list else 0
            max_n = int(max(n_list)) if n_list else 0
            summary_rows.append({
                "model": m,
                "horizon": hz,
                "horizon_days": h,
                "n_offsets": int(len(n_list)),
                "min_n_per_offset": min_n,
                "max_n_per_offset": max_n,
                "limited_independent_info_flag": bool(min_n < int(small_sample_threshold)),
                "oos_r2_mean_across_offsets": float(np.mean(valid_r2)) if len(valid_r2) else float("nan"),
                "oos_r2_sd_across_offsets": float(np.std(valid_r2, ddof=1)) if len(valid_r2) > 1 else 0.0,
                "oos_r2_median_across_offsets": float(np.median(valid_r2)) if len(valid_r2) else float("nan"),
                "oos_r2_min_across_offsets": float(np.min(valid_r2)) if len(valid_r2) else float("nan"),
                "oos_r2_max_across_offsets": float(np.max(valid_r2)) if len(valid_r2) else float("nan"),
                "positive_offset_frac": float(np.mean(valid_r2 > 0.0)) if len(valid_r2) else float("nan"),
                "interpretation_note": (
                    "offsets_are_overlapping_and_NOT_independent_samples; 120D_has_very_limited_independent_periods"
                    if h >= 60 else "offsets_are_overlapping_and_NOT_independent_samples"
                ),
            })

    return pd.DataFrame(offset_rows), pd.DataFrame(summary_rows)

