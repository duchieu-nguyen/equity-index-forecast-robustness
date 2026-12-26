"""Alternative Benchmark Comparison Engine (Section 13).

Evaluates all candidate models (reference fits) against all 14 supplied benchmarks
without any model retraining:
- Benchmark-specific OOS R2 and MSE denominator diagnostics.
- Percentage-point change relative to Fixed Purged HM.
- Sign reversals relative to Fixed Purged HM.
- Regime-specific benchmark sensitivity.
- Benchmark-specific DM + HLN tests (with Holm adjustment; Zero-Return preserves
  nominal p-values as legacy/exploratory alongside Holm-adjusted robustness p-values).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..inference.dm_and_da import diebold_mariano_hln
from ..inference.holm import holm_bonferroni
from ..metrics.accuracy import compute_accuracy_metrics


def evaluate_alternative_benchmarks(
    holdout_ref_df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame],
    models: List[str],
    horizons: List[str],
    horizon_days: Dict[str, int],
    regime_col: str = "regime_20_33_67",
    alpha: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare all candidate models against every supplied benchmark (plus Zero_Return)."""
    # Build unified benchmark lookup: (benchmark, horizon) -> DataFrame[forecast_origin, y_bench]
    bm_map: Dict[Tuple[str, str], pd.DataFrame] = {}

    # Always include Fixed_Purged_HM and Zero_Return directly from holdout_ref_df
    for hz in horizons:
        g_hz = holdout_ref_df[holdout_ref_df["horizon"] == hz].drop_duplicates("forecast_origin").sort_values("forecast_origin")
        if g_hz.empty:
            continue
        bm_map[("Fixed_Purged_HM", hz)] = g_hz[["forecast_origin", "y_true", "y_hm"]].rename(columns={"y_hm": "y_bench"})
        bm_map[("Zero_Return", hz)] = g_hz[["forecast_origin", "y_true", "y_zero"]].rename(columns={"y_zero": "y_bench"})

    if benchmark_df is not None and not benchmark_df.empty:
        bm_h = benchmark_df[benchmark_df["experiment_type"] == "holdout"]
        for (bname, hz), grp in bm_h.groupby(["benchmark", "horizon"]):
            if hz not in horizons:
                continue
            bm_map[(str(bname), str(hz))] = grp[["forecast_origin", "y_true", "y_pred"]].rename(
                columns={"y_pred": "y_bench"}
            ).sort_values("forecast_origin")

    # Compute baseline Fixed_Purged_HM OOS R2 per (model, horizon) for delta & sign-reversal tracking
    hm_baseline_r2: Dict[Tuple[str, str], float] = {}
    for m in models:
        for hz in horizons:
            g = holdout_ref_df[(holdout_ref_df["model"] == m) & (holdout_ref_df["horizon"] == hz)].sort_values("forecast_origin")
            if g.empty:
                continue
            met = compute_accuracy_metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy(), g["y_hm"].to_numpy())
            hm_baseline_r2[(m, hz)] = met["oos_r2"]

    main_rows: List[Dict[str, Any]] = []
    regime_rows: List[Dict[str, Any]] = []

    benchmarks_present = sorted({b for (b, _) in bm_map.keys()})
    for bname in benchmarks_present:
        for hz in horizons:
            if (bname, hz) not in bm_map:
                continue
            bdf = bm_map[(bname, hz)]
            hd = int(horizon_days[hz])
            spec_rows = []
            for m in models:
                g = holdout_ref_df[(holdout_ref_df["model"] == m) & (holdout_ref_df["horizon"] == hz)].sort_values("forecast_origin")
                if g.empty:
                    continue
                merged = g[["forecast_origin", "y_true", "y_pred", regime_col]].merge(
                    bdf[["forecast_origin", "y_true", "y_bench"]],
                    on="forecast_origin",
                    suffixes=("_cand", "_bm"),
                    how="inner",
                )
                if merged.empty:
                    continue
                yt = merged["y_true_cand"].to_numpy(dtype=float)
                yp = merged["y_pred"].to_numpy(dtype=float)
                yb = merged["y_bench"].to_numpy(dtype=float)
                ytrue_diff = float(np.max(np.abs(yt - merged["y_true_bm"].to_numpy(dtype=float))))

                met = compute_accuracy_metrics(yt, yp, yb)
                dm = diebold_mariano_hln(yt, yp, yb, horizon_days=hd, bartlett_sensitivity=True)
                hm_r2 = hm_baseline_r2.get((m, hz), float("nan"))
                delta_pp = (met["oos_r2"] - hm_r2) * 100.0 if (np.isfinite(met["oos_r2"]) and np.isfinite(hm_r2)) else float("nan")
                sign_rev = bool(
                    np.isfinite(met["oos_r2"]) and np.isfinite(hm_r2)
                    and ((met["oos_r2"] > 0.0) != (hm_r2 > 0.0))
                )

                spec_rows.append({
                    "benchmark": bname,
                    "model": m,
                    "horizon": hz,
                    "n_origins": int(len(merged)),
                    "y_true_max_diff": ytrue_diff,
                    "oos_r2_vs_benchmark": met["oos_r2"],
                    "oos_r2_vs_hm": hm_r2,
                    "delta_r2_vs_hm_pp": delta_pp,
                    "sign_reversal_vs_hm": sign_rev,
                    "mse_model": met["mse_model"],
                    "mse_benchmark": met["mse_bench"],
                    "dm_stat": dm["dm_stat"],
                    "dm_stat_hln": dm["dm_stat_hln"],
                    "raw_p": dm["raw_p"],
                    "raw_p_bartlett": dm["raw_p_bartlett"],
                    "dm_status": dm["test_status"],
                })

                # Regime-specific benchmark sensitivity
                if regime_col in merged.columns:
                    for reg in ["Low", "Normal", "High"]:
                        sub_r = merged[merged[regime_col] == reg]
                        if sub_r.empty:
                            continue
                        mr = compute_accuracy_metrics(
                            sub_r["y_true_cand"].to_numpy(dtype=float),
                            sub_r["y_pred"].to_numpy(dtype=float),
                            sub_r["y_bench"].to_numpy(dtype=float),
                        )
                        regime_rows.append({
                            "benchmark": bname,
                            "model": m,
                            "horizon": hz,
                            "regime": reg,
                            "n": mr["n"],
                            "within_regime_oos_r2": mr["oos_r2"],
                            "mse_benchmark": mr["mse_bench"],
                        })

            if not spec_rows:
                continue
            df_s = pd.DataFrame(spec_rows)
            adj, rej = holm_bonferroni(df_s["raw_p"].to_numpy(dtype=float), alpha=alpha)
            df_s["holm_p_within_horizon"] = adj
            df_s["holm_reject_within_horizon"] = rej
            main_rows.extend(df_s.to_dict(orient="records"))

    main_df = pd.DataFrame(main_rows)
    if not main_df.empty:
        # Also add joint-40 Holm per benchmark
        main_df["holm_p_joint_40"] = np.nan
        main_df["holm_reject_joint_40"] = False
        for bname, idx in main_df.groupby("benchmark").groups.items():
            adj, rej = holm_bonferroni(main_df.loc[idx, "raw_p"].to_numpy(dtype=float), alpha=alpha)
            main_df.loc[idx, "holm_p_joint_40"] = adj
            main_df.loc[idx, "holm_reject_joint_40"] = rej

    return main_df, pd.DataFrame(regime_rows)

