"""H3: Temporal stability tests (Manuscript Equations 22-26).

1. Calendar-block Wald test (Eq. 25-26):
   - Validation blocks: 2015-2016, 2017-2018, 2019-2020.
   - Holdout blocks: 2021-2022, 2023-2024, 2025-2026 (excludes 2020-11-12 ONLY here).
   - Normalizes by full-sample HM MSE (validation or holdout respectively).
   - Computes Newey-West HAC over chronological concatenated block rows so cross-block
     dependence from overlapping multi-day targets is preserved (NOT treated as independent).
2. Giacomini-Rossi-type rolling fluctuation test (Eq. 22-24):
   - Trailing 252-session windows (1,111 windows on 1,362 holdout origins).
   - Full-holdout HAC scale; supremum of |rolling_stat|; centered moving-block bootstrap.
   - Explicitly flags whether rejection is driven by persistent one-sided underperformance
     vs genuine sign-switching / local instability (never auto-conflating the two).
   - Notes mathematically that when the same fixed positive HAC scale multiplies both
     observed and bootstrap statistics, bootstrap p-values are invariant to HAC bandwidth L.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..bootstrap.mbb import bootstrap_empirical_pvalues, draw_moving_block_indices
from .hac_wald import newey_west_covariance, wald_test
from .holm import holm_bonferroni


def _calendar_block_wald_single(
    d_tilde: np.ndarray,
    blocks: np.ndarray,
    target_blocks: List[str],
    bandwidth: int,
) -> Dict[str, Any]:
    mask = np.isin(blocks, target_blocks)
    y = d_tilde[mask]
    b_sub = blocks[mask]
    T = len(y)
    present_blocks = [bk for bk in target_blocks if np.any(b_sub == bk)]
    if len(present_blocks) < 2 or T < 5:
        return {
            "n_origins": int(T),
            "n_blocks": len(present_blocks),
            "wald_stat": float("nan"),
            "df": max(0, len(present_blocks) - 1),
            "effective_df": 0,
            "raw_p": float("nan"),
            "status": "insufficient_blocks",
            "block_means": {},
            "block_counts": {},
        }

    # Regress d_tilde on block indicator dummies without intercept (chronological order preserved)
    D = np.column_stack([(b_sub == bk).astype(float) for bk in present_blocks])  # (T, B)
    counts = D.sum(axis=0)
    theta = (D.T @ y) / counts
    resid = y - D @ theta

    # Moment matrix preserves chronological cross-block boundary overlap
    M = D * resid[:, None]
    S_hat = newey_west_covariance(M, bandwidth=bandwidth, demean=True)
    # Bread: (D'D / T)^{-1} = diag(T / counts)
    bread = np.diag(T / counts)
    cov_theta = (bread @ S_hat @ bread.T) / T

    # Equality contrast across blocks
    n_b = len(present_blocks)
    R = np.zeros((n_b - 1, n_b), dtype=float)
    for i in range(n_b - 1):
        R[i, i] = 1.0
        R[i, i + 1] = -1.0

    wt = wald_test(theta, cov_theta, R=R)
    return {
        "n_origins": int(T),
        "n_blocks": n_b,
        "wald_stat": wt["stat"],
        "df": wt["df"],
        "effective_df": wt["effective_df"],
        "raw_p": wt["pvalue"],
        "status": wt["status"],
        "is_symmetric": wt["is_symmetric"],
        "is_psd": wt["is_psd"],
        "min_eig": wt["min_eig"],
        "condition_number": wt["condition_number"],
        "block_means": {bk: float(theta[i]) for i, bk in enumerate(present_blocks)},
        "block_counts": {bk: int(counts[i]) for i, bk in enumerate(present_blocks)},
    }


def run_h3_calendar_blocks(
    panel_df: pd.DataFrame,
    sample_label: str,
    target_blocks: List[str],
    models: List[str],
    horizons: List[str],
    bandwidths: List[int],
    alpha: float = 0.05,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if panel_df is None or panel_df.empty:
        return pd.DataFrame(rows)

    for L in bandwidths:
        for hz in horizons:
            fam = f"H3_BLOCK_{sample_label}_{hz}_L{L}"
            spec_rows = []
            for m in models:
                g = panel_df[(panel_df["model"] == m) & (panel_df["horizon"] == hz)].sort_values("forecast_origin")
                if g.empty:
                    continue
                yt = g["y_true"].to_numpy(dtype=float)
                yp = g["y_pred"].to_numpy(dtype=float)
                yb = g["y_hm"].to_numpy(dtype=float)
                e_hm2 = (yt - yb) ** 2
                mse_hm = float(np.mean(e_hm2))
                d_tilde = (e_hm2 - (yt - yp) ** 2) / mse_hm if mse_hm > 0.0 else np.full(len(yt), np.nan)
                blocks = g["calendar_block"].astype(str).to_numpy()
                # Explicit Section 4.1 safeguard on full holdout (1,362 origins -> 1,320 H3 block origins)
                if sample_label == "holdout" and len(g) == 1362:
                    h3_sub = g[g["calendar_block"].astype(str).isin(target_blocks)]
                    assert len(g) == 1362, f"Expected 1,362 holdout origins, got {len(g)}"
                    assert len(h3_sub) == 1320, (
                        f"Expected 1,320 H3 calendar-block origins (excluding 42 Nov-Dec 2020), got {len(h3_sub)}"
                    )
                    assert pd.Timestamp(h3_sub["forecast_origin"].min()) >= pd.Timestamp("2021-01-01"), (
                        f"H3 holdout block includes pre-2021 date: {h3_sub['forecast_origin'].min()}"
                    )
                res = _calendar_block_wald_single(d_tilde, blocks, target_blocks=target_blocks, bandwidth=L)
                row = {
                    "family": fam,
                    "sample": sample_label,
                    "model": m,
                    "horizon": hz,
                    "bandwidth": int(L),
                    "n_origins_total": int(len(g)),
                    "n_origins_tested": res["n_origins"],
                    "n_excluded_origins": int(len(g) - res["n_origins"]),
                    "n_blocks": res["n_blocks"],
                    "wald_stat": res["wald_stat"],
                    "df": res["df"],
                    "effective_df": res["effective_df"],
                    "raw_p": res["raw_p"],
                    "status": res["status"],
                    "condition_number": res.get("condition_number", float("nan")),
                }
                for bk in target_blocks:
                    row[f"mean_{bk}"] = res["block_means"].get(bk, float("nan"))
                    row[f"n_{bk}"] = res["block_counts"].get(bk, 0)
                spec_rows.append(row)

            if not spec_rows:
                continue
            df_spec = pd.DataFrame(spec_rows)
            adj, rej = holm_bonferroni(df_spec["raw_p"].to_numpy(dtype=float), alpha=alpha)
            df_spec["holm_p"] = adj
            df_spec["holm_reject"] = rej
            rows.extend(df_spec.to_dict(orient="records"))

    return pd.DataFrame(rows)


def run_h3_fluctuation_suite(
    panel_df: pd.DataFrame,
    models: List[str],
    horizons: List[str],
    window_size: int,
    bandwidth: int,
    block_lengths: List[int],
    n_boot_list: List[int],
    boot_seed: int,
    pvalue_convention: str = "finite_mc",
    batch_size: int = 256,
    alpha: float = 0.05,
    precomputed_indices: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[Tuple[int, int], np.ndarray]]:
    """Run Giacomini-Rossi-type rolling fluctuation test (Manuscript Eq. 22-24).

    Returns:
      - fluct_df: summary statistics, supremum, signed max/min, persistent-underperformance flag, p-values.
      - rolling_df: full signed rolling fluctuation series per (model, horizon, window_end_date).
      - indices_cache: cached (n_boot, block_length) -> index matrix for matched seed panels.
    """
    fluct_rows: List[Dict[str, Any]] = []
    rolling_rows: List[Dict[str, Any]] = []
    indices_cache: Dict[Tuple[int, int], np.ndarray] = dict(precomputed_indices or {})

    # Pre-extract d_tilde per (model, horizon)
    series_map: Dict[Tuple[str, str], Tuple[np.ndarray, pd.DatetimeIndex]] = {}
    T_common = None
    for hz in horizons:
        for m in models:
            g = panel_df[(panel_df["model"] == m) & (panel_df["horizon"] == hz)].sort_values("forecast_origin")
            if g.empty:
                continue
            yt = g["y_true"].to_numpy(dtype=float)
            yp = g["y_pred"].to_numpy(dtype=float)
            yb = g["y_hm"].to_numpy(dtype=float)
            e_hm2 = (yt - yb) ** 2
            mse_hm = float(np.mean(e_hm2))
            d_tilde = (e_hm2 - (yt - yp) ** 2) / mse_hm if mse_hm > 0.0 else np.full(len(yt), np.nan)
            dates = pd.DatetimeIndex(g["forecast_origin"])
            series_map[(m, hz)] = (d_tilde, dates)
            if T_common is None:
                T_common = len(d_tilde)

    if T_common is None or T_common < window_size:
        return pd.DataFrame(fluct_rows), pd.DataFrame(rolling_rows), indices_cache

    W = int(window_size)
    n_windows = T_common - W + 1

    # Export signed rolling series once (independent of B and block_length)
    rolling_stats_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for hz in horizons:
        for m in models:
            if (m, hz) not in series_map:
                continue
            d_tilde, dates = series_map[(m, hz)]
            lrv = float(newey_west_covariance(d_tilde, bandwidth=bandwidth, demean=True)[0, 0])
            if not np.isfinite(lrv) or lrv <= 1e-30:
                rolling_stats_cache[(m, hz)] = {"valid": False, "lrv": lrv}
                continue
            scale = np.sqrt(lrv / W)
            cs = np.concatenate([[0.0], np.cumsum(d_tilde)])
            roll_means = (cs[W:] - cs[:-W]) / W
            roll_stats = roll_means / scale

            max_pos = float(np.max(roll_stats))
            min_neg = float(np.min(roll_stats))
            sup_abs = float(np.max(np.abs(roll_stats)))
            frac_neg = float(np.mean(roll_stats < 0.0))
            frac_pos = float(np.mean(roll_stats > 0.0))
            all_negative = bool(max_pos <= 0.0)
            all_positive = bool(min_neg >= 0.0)
            # Interpretive guard: distinguish persistent one-sided departure from sign-switching instability
            if all_negative:
                departure_pattern = "persistent_underperformance_all_windows_negative"
            elif all_positive:
                departure_pattern = "persistent_outperformance_all_windows_positive"
            elif frac_neg >= 0.90:
                departure_pattern = "predominantly_underperformance"
            else:
                departure_pattern = "mixed_sign_fluctuation"

            rolling_stats_cache[(m, hz)] = {
                "valid": True,
                "lrv": lrv,
                "scale": scale,
                "sup_abs": sup_abs,
                "max_pos": max_pos,
                "min_neg": min_neg,
                "frac_neg": frac_neg,
                "frac_pos": frac_pos,
                "departure_pattern": departure_pattern,
            }

            end_dates = dates[W - 1:]
            for dt, rm, rs in zip(end_dates, roll_means, roll_stats):
                rolling_rows.append({
                    "model": m,
                    "horizon": hz,
                    "window_end_date": dt,
                    "window_size": W,
                    "rolling_mean_d_tilde": float(rm),
                    "rolling_fluctuation_stat": float(rs),
                })

    # Bootstrap specifications
    for n_boot in n_boot_list:
        for b in block_lengths:
            key = (int(n_boot), int(b))
            if key not in indices_cache:
                seed_eff = 42 if (int(boot_seed) == 42 and pvalue_convention == "legacy") else int(boot_seed) + int(b) + int(n_boot)
                indices_cache[key] = draw_moving_block_indices(T_common, block_length=b, n_boot=n_boot, seed=seed_eff)
            idx = indices_cache[key]

            for hz in horizons:
                fam = f"H3_FLUCT_{hz}_B{n_boot}_b{b}"
                spec_rows = []
                for m in models:
                    info = rolling_stats_cache.get((m, hz))
                    if info is None or not info["valid"]:
                        spec_rows.append({
                            "family": fam,
                            "model": m,
                            "horizon": hz,
                            "window_size": W,
                            "n_windows": n_windows,
                            "bandwidth": int(bandwidth),
                            "n_boot": int(n_boot),
                            "block_length": int(b),
                            "sup_abs_stat": float("nan"),
                            "max_signed_stat": float("nan"),
                            "min_signed_stat": float("nan"),
                            "frac_negative_windows": float("nan"),
                            "departure_pattern": "zero_variance",
                            "exceedances": 0,
                            "raw_p": float("nan"),
                            "raw_p_finite_mc": float("nan"),
                            "raw_p_legacy": float("nan"),
                            "scale_invariance_note": "fixed_full_holdout_hac_scale_invariant_to_L",
                            "status": "zero_variance",
                        })
                        continue

                    d_tilde, _ = series_map[(m, hz)]
                    centered = d_tilde - float(np.mean(d_tilde))
                    scale = info["scale"]
                    obs_sup = info["sup_abs"]

                    exc = 0
                    for s in range(0, int(n_boot), int(batch_size)):
                        e = min(int(n_boot), s + int(batch_size))
                        xb = centered[idx[s:e]]  # (B_chunk, T)
                        cs = np.concatenate([np.zeros((e - s, 1)), np.cumsum(xb, axis=1)], axis=1)
                        rm = (cs[:, W:] - cs[:, :-W]) / W
                        sup_b = np.max(np.abs(rm / scale), axis=1)
                        exc += int(np.sum(sup_b >= obs_sup))

                    p_info = bootstrap_empirical_pvalues(exc, n_boot=int(n_boot), convention=pvalue_convention)
                    spec_rows.append({
                        "family": fam,
                        "model": m,
                        "horizon": hz,
                        "window_size": W,
                        "n_windows": n_windows,
                        "bandwidth": int(bandwidth),
                        "n_boot": int(n_boot),
                        "block_length": int(b),
                        "sup_abs_stat": float(obs_sup),
                        "max_signed_stat": float(info["max_pos"]),
                        "min_signed_stat": float(info["min_neg"]),
                        "frac_negative_windows": float(info["frac_neg"]),
                        "departure_pattern": info["departure_pattern"],
                        "exceedances": p_info["exceedances"],
                        "raw_p": p_info["pvalue"],
                        "raw_p_finite_mc": p_info["pvalue_finite_mc"],
                        "raw_p_legacy": p_info["pvalue_legacy"],
                        "scale_invariance_note": "fixed_full_holdout_hac_scale_invariant_to_L",
                        "status": "ok",
                    })

                df_spec = pd.DataFrame(spec_rows)
                adj, rej = holm_bonferroni(df_spec["raw_p"].to_numpy(dtype=float), alpha=alpha)
                df_spec["holm_p"] = adj
                df_spec["holm_reject"] = rej
                adj_leg, rej_leg = holm_bonferroni(df_spec["raw_p_legacy"].to_numpy(dtype=float), alpha=alpha)
                df_spec["holm_p_legacy"] = adj_leg
                df_spec["holm_reject_legacy"] = rej_leg
                fluct_rows.extend(df_spec.to_dict(orient="records"))

    return pd.DataFrame(fluct_rows), pd.DataFrame(rolling_rows), indices_cache

