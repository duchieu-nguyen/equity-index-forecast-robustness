"""Multi-seed Sensitivity Analysis (Option B - Section 11).

Strict methodological rules enforced:
- Does NOT add a new RQ4 or H4; remains a conditional robustness assessment.
- Reference analysis uses seed 42 for neural models + fixed conventional models.
- Never counts repeated conventional forecasts as independent replications.
- Never double-counts reference seed 42.
- Mean of seed-specific OOS R2 is explicitly distinguished from OOS R2 of averaged
  predictions (optional seed-ensemble strategy is computed and labeled separately).
- Recomputes Holm adjustments within each seed panel (NEVER reuses seed 42 Holm p-values).
- Uses matched bootstrap draws across comparable seed panels to reduce Monte Carlo noise.
- NEVER averages p-values across seeds; reports rejection frequency, sign consistency,
  and descriptive median adjusted p-value ONLY as conditional diagnostics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..inference.dm_and_da import apply_dm_and_eda_holm, diebold_mariano_hln, excess_da_test
from ..inference.h1_horizon import run_h1_suite
from ..inference.h2_regimes import run_h2_suite
from ..inference.h3_stability import run_h3_calendar_blocks, run_h3_fluctuation_suite
from ..metrics.accuracy import compute_accuracy_metrics


def build_seed_panel(
    holdout_df: pd.DataFrame,
    seed: int,
    conventional_models: List[str],
    neural_models: List[str],
) -> pd.DataFrame:
    """Construct one evaluation panel: fixed conventional models + neural models at `seed`."""
    conv_sub = holdout_df[holdout_df["model"].isin(conventional_models) & holdout_df["is_reference"]]
    neur_sub = holdout_df[holdout_df["model"].isin(neural_models) & (holdout_df["seed"] == int(seed))]
    return pd.concat([conv_sub, neur_sub], ignore_index=True)


def compute_multiseed_performance(
    holdout_df: pd.DataFrame,
    models: List[str],
    conventional_models: List[str],
    neural_models: List[str],
    horizons: List[str],
    seeds: List[int],
    reference_seed: int = 42,
    include_ensemble_strategy: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Compute per-seed performance, neural multi-seed summaries, ranking sensitivity,
    and optional clearly separated seed-ensemble strategy."""
    run_rows: List[Dict[str, Any]] = []
    # Conventional models (evaluated once as fixed comparators)
    for m in conventional_models:
        if m not in models:
            continue
        for hz in horizons:
            g = holdout_df[(holdout_df["model"] == m) & (holdout_df["horizon"] == hz) & holdout_df["is_reference"]].sort_values("forecast_origin")
            if g.empty:
                continue
            met = compute_accuracy_metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy(), g["y_hm"].to_numpy())
            run_rows.append({
                "model": m,
                "model_family": "conventional",
                "horizon": hz,
                "seed": None,
                "is_reference": True,
                **met,
            })

    # Neural models across all seeds
    for m in neural_models:
        if m not in models:
            continue
        for hz in horizons:
            for sd in seeds:
                g = holdout_df[(holdout_df["model"] == m) & (holdout_df["horizon"] == hz) & (holdout_df["seed"] == int(sd))].sort_values("forecast_origin")
                if g.empty:
                    continue
                met = compute_accuracy_metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy(), g["y_hm"].to_numpy())
                run_rows.append({
                    "model": m,
                    "model_family": "neural",
                    "horizon": hz,
                    "seed": int(sd),
                    "is_reference": bool(int(sd) == int(reference_seed)),
                    **met,
                })

    runs_df = pd.DataFrame(run_rows)

    # Neural multi-seed distribution summary (Section 11.2)
    summary_rows: List[Dict[str, Any]] = []
    neur_runs = runs_df[runs_df["model_family"] == "neural"]
    for m in neural_models:
        for hz in horizons:
            sub = neur_runs[(neur_runs["model"] == m) & (neur_runs["horizon"] == hz)]
            if sub.empty:
                continue
            r2 = sub["oos_r2"].to_numpy(dtype=float)
            valid = r2[np.isfinite(r2)]
            ref_sub = sub[sub["seed"] == int(reference_seed)]
            ref_r2 = float(ref_sub["oos_r2"].iloc[0]) if not ref_sub.empty else float("nan")
            # Rank of reference seed among the valid runs (1 = highest OOS R2)
            if np.isfinite(ref_r2) and len(valid) > 0:
                ref_rank = int(np.sum(valid > ref_r2) + 1)
            else:
                ref_rank = None
            q25, q75 = (float(np.percentile(valid, 25)), float(np.percentile(valid, 75))) if len(valid) > 0 else (float("nan"), float("nan"))
            summary_rows.append({
                "model": m,
                "horizon": hz,
                "n_valid_runs": int(len(valid)),
                "mean_oos_r2": float(np.mean(valid)) if len(valid) else float("nan"),
                "sd_oos_r2": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
                "median_oos_r2": float(np.median(valid)) if len(valid) else float("nan"),
                "min_oos_r2": float(np.min(valid)) if len(valid) else float("nan"),
                "max_oos_r2": float(np.max(valid)) if len(valid) else float("nan"),
                "iqr_oos_r2": float(q75 - q25) if len(valid) else float("nan"),
                "positive_run_count": int(np.sum(valid > 0.0)),
                "positive_run_proportion": float(np.mean(valid > 0.0)) if len(valid) else float("nan"),
                "mean_rmse": float(sub["rmse"].mean()),
                "mean_mae": float(sub["mae"].mean()),
                "mean_da": float(sub["da"].mean()),
                "reference_oos_r2": ref_r2,
                "ref_minus_mean_oos_r2": float(ref_r2 - np.mean(valid)) if (np.isfinite(ref_r2) and len(valid)) else float("nan"),
                "reference_rank_among_seeds": ref_rank,
                "note": "mean_of_seed_specific_oos_r2_NOT_ensemble_r2",
            })
    summary_df = pd.DataFrame(summary_rows)

    # Ranking sensitivity (Section 11.3)
    ranking_rows: List[Dict[str, Any]] = []
    seed_rank_rows: List[Dict[str, Any]] = []
    for hz in horizons:
        # Reference ranking
        ref_scores = {}
        mean_scores = {}
        med_scores = {}
        for m in models:
            if m in conventional_models:
                s = runs_df[(runs_df["model"] == m) & (runs_df["horizon"] == hz)]["oos_r2"]
                val = float(s.iloc[0]) if not s.empty else float("nan")
                ref_scores[m] = val
                mean_scores[m] = val
                med_scores[m] = val
            else:
                s_ref = runs_df[(runs_df["model"] == m) & (runs_df["horizon"] == hz) & (runs_df["seed"] == int(reference_seed))]["oos_r2"]
                s_all = runs_df[(runs_df["model"] == m) & (runs_df["horizon"] == hz)]["oos_r2"]
                ref_scores[m] = float(s_ref.iloc[0]) if not s_ref.empty else float("nan")
                mean_scores[m] = float(s_all.mean()) if not s_all.empty else float("nan")
                med_scores[m] = float(s_all.median()) if not s_all.empty else float("nan")

        def _ranks(d: Dict[str, float]) -> Dict[str, int]:
            ordered = sorted(d.items(), key=lambda kv: (-kv[1] if np.isfinite(kv[1]) else float("inf"), kv[0]))
            return {k: idx + 1 for idx, (k, _) in enumerate(ordered)}

        r_ref = _ranks(ref_scores)
        r_mean = _ranks(mean_scores)
        r_med = _ranks(med_scores)

        # Seed-specific rankings
        rank1_counts = {m: 0 for m in models}
        seed_ranks_per_model: Dict[str, List[int]] = {m: [] for m in models}
        for sd in seeds:
            panel_scores = {}
            for m in models:
                if m in conventional_models:
                    panel_scores[m] = ref_scores[m]
                else:
                    s_sd = runs_df[(runs_df["model"] == m) & (runs_df["horizon"] == hz) & (runs_df["seed"] == int(sd))]["oos_r2"]
                    panel_scores[m] = float(s_sd.iloc[0]) if not s_sd.empty else float("nan")
            r_sd = _ranks(panel_scores)
            for m, rk in r_sd.items():
                seed_ranks_per_model[m].append(rk)
                if rk == 1:
                    rank1_counts[m] += 1
                seed_rank_rows.append({
                    "horizon": hz,
                    "seed": int(sd),
                    "model": m,
                    "oos_r2": panel_scores[m],
                    "rank": rk,
                })

        for m in models:
            rks = seed_ranks_per_model[m]
            ranking_rows.append({
                "horizon": hz,
                "model": m,
                "reference_oos_r2": ref_scores[m],
                "mean_oos_r2": mean_scores[m],
                "median_oos_r2": med_scores[m],
                "rank_reference": r_ref[m],
                "rank_mean": r_mean[m],
                "rank_median": r_med[m],
                "rank_shift_mean_vs_ref": int(r_mean[m] - r_ref[m]),
                "rank_1_count": int(rank1_counts[m]),
                "rank_1_freq": float(rank1_counts[m] / len(seeds)) if seeds else float("nan"),
                "min_seed_rank": int(min(rks)) if rks else None,
                "max_seed_rank": int(max(rks)) if rks else None,
                "status": "descriptive_only",
            })

    ranking_df = pd.DataFrame(ranking_rows)
    seed_ranks_df = pd.DataFrame(seed_rank_rows)

    # Optional clearly separated seed-ensemble strategy (R2 of arithmetic-mean forecast)
    ens_rows: List[Dict[str, Any]] = []
    if include_ensemble_strategy:
        for m in neural_models:
            if m not in models:
                continue
            for hz in horizons:
                sub = holdout_df[(holdout_df["model"] == m) & (holdout_df["horizon"] == hz) & holdout_df["seed"].isin(seeds)]
                if sub.empty:
                    continue
                agg = sub.groupby("forecast_origin", as_index=False).agg(
                    y_true=("y_true", "first"),
                    y_hm=("y_hm", "first"),
                    y_pred=("y_pred", "mean"),
                    n_seeds=("seed", "nunique"),
                ).sort_values("forecast_origin")
                met = compute_accuracy_metrics(agg["y_true"].to_numpy(), agg["y_pred"].to_numpy(), agg["y_hm"].to_numpy())
                ens_rows.append({
                    "model": m,
                    "horizon": hz,
                    "n_seeds_averaged": int(agg["n_seeds"].min()),
                    "strategy": "seed_arithmetic_mean_ensemble_supplementary",
                    **met,
                })
    ensemble_df = pd.DataFrame(ens_rows)

    return {
        "seed_runs": runs_df,
        "seed_summary": summary_df,
        "ranking_sensitivity": ranking_df,
        "seed_rankings": seed_ranks_df,
        "seed_ensemble_strategy": ensemble_df,
    }


def run_multiseed_statistical_tests(
    holdout_df: pd.DataFrame,
    cfg: Dict[str, Any],
    h1_indices_cache: Optional[Dict[int, np.ndarray]] = None,
    fluct_indices_cache: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
) -> Dict[str, pd.DataFrame]:
    """Run baseline H1, H2, H3, DM, and Excess DA across all 10 seed panels (Section 11.4-11.5).

    Recomputes Holm corrections within each seed panel using matched bootstrap draws.
    """
    rd = cfg["research_design"]
    inf = cfg["inference"]
    models = rd["models"]
    conv_models = rd["conventional_models"]
    neur_models = rd["neural_models"]
    horizons = rd["horizons"]
    h_days = rd["horizon_days"]
    seeds = rd["neural_seeds"]
    ref_seed = int(rd["reference_seed"])
    alpha = float(rd["alpha"])

    L_base = int(inf["hac_bandwidth_baseline"])
    b_h1 = int(inf["h1_bootstrap"]["baseline_block_length"])
    B_h1 = int(inf["h1_bootstrap"]["n_boot"])
    seed_h1 = int(inf["h1_bootstrap"]["seed"])
    batch_h1 = int(inf["h1_bootstrap"]["batch_size"])

    reg_base = inf["h2_regimes"]["baseline_col"]
    h3_blocks = inf["h3_blocks"]["holdout_blocks"]
    W_fluct = int(inf["h3_fluctuation"]["window_size"])
    B_fluct = int(inf["h3_fluctuation"]["baseline_n_boot"])
    b_fluct = int(inf["h3_fluctuation"]["baseline_block_length"])
    seed_fluct = int(inf["h3_fluctuation"]["seed"])
    batch_fluct = int(inf["h3_fluctuation"]["batch_size"])
    p_conv = inf.get("pvalue_convention", "finite_mc")

    all_dm, all_eda, all_h1_hac, all_h1_boot = [], [], [], []
    all_h2_gw, all_h2_inter, all_h3_blk, all_h3_fluct = [], [], [], []

    # Cache raw conventional DM/EDA stats so we don't recompute them 10x,
    # while STILL recomputing Holm p-values inside every seed panel!
    conv_dm_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    conv_eda_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    h1_idx = dict(h1_indices_cache or {})
    fluct_idx = dict(fluct_indices_cache or {})

    for sd in seeds:
        panel = build_seed_panel(holdout_df, sd, conv_models, neur_models)
        if panel.empty:
            continue

        # 1. DM & Excess DA
        dm_rows, eda_rows = [], []
        for hz in horizons:
            hd = int(h_days[hz])
            for m in models:
                if m in conv_models and (m, hz) in conv_dm_cache:
                    dm_r = dict(conv_dm_cache[(m, hz)])
                    eda_r = dict(conv_eda_cache[(m, hz)])
                else:
                    g = panel[(panel["model"] == m) & (panel["horizon"] == hz)].sort_values("forecast_origin")
                    yt = g["y_true"].to_numpy(dtype=float)
                    yp = g["y_pred"].to_numpy(dtype=float)
                    yb = g["y_hm"].to_numpy(dtype=float)
                    dm_r = diebold_mariano_hln(yt, yp, yb, horizon_days=hd, bartlett_sensitivity=True)
                    eda_r = excess_da_test(yt, yp, bandwidth=max(0, hd - 1))
                    if m in conv_models:
                        conv_dm_cache[(m, hz)] = dict(dm_r)
                        conv_eda_cache[(m, hz)] = dict(eda_r)
                dm_rows.append({"seed_panel": int(sd), "model": m, "horizon": hz, **dm_r})
                eda_rows.append({"seed_panel": int(sd), "model": m, "horizon": hz, **eda_r})

        dm_df, eda_df = apply_dm_and_eda_holm(pd.DataFrame(dm_rows), pd.DataFrame(eda_rows), alpha=alpha)
        all_dm.append(dm_df)
        all_eda.append(eda_df)

        # 2. H1 (baseline L & b, matched bootstrap indices across all 10 seeds)
        h1_hac, h1_boot, h1_idx = run_h1_suite(
            panel_df=panel,
            models=models,
            horizons=horizons,
            bandwidths=[L_base],
            baseline_bandwidth=L_base,
            block_lengths=[b_h1],
            n_boot=B_h1,
            boot_seed=seed_h1,
            pvalue_convention=p_conv,
            batch_size=batch_h1,
            alpha=alpha,
            resample_denominator_sensitivity=False,
            precomputed_indices=h1_idx,
        )
        h1_hac["seed_panel"] = int(sd)
        h1_boot["seed_panel"] = int(sd)
        all_h1_hac.append(h1_hac)
        all_h1_boot.append(h1_boot)

        # 3. H2 baseline (20D 33/67, L_base)
        h2_gw, h2_inter, _, _ = run_h2_suite(
            panel_df=panel,
            models=models,
            horizons=horizons,
            horizon_days=h_days,
            regime_cols=[reg_base],
            baseline_regime_col=reg_base,
            bandwidths=[L_base],
            baseline_bandwidth=L_base,
            include_horizon_lag_sensitivity=False,
            alpha=alpha,
        )
        h2_gw["seed_panel"] = int(sd)
        h2_inter["seed_panel"] = int(sd)
        all_h2_gw.append(h2_gw)
        all_h2_inter.append(h2_inter)

        # 4. H3 baseline (calendar blocks + rolling fluctuation, matched indices)
        h3_blk = run_h3_calendar_blocks(
            panel_df=panel,
            sample_label="holdout",
            target_blocks=h3_blocks,
            models=models,
            horizons=horizons,
            bandwidths=[L_base],
            alpha=alpha,
        )
        h3_blk["seed_panel"] = int(sd)
        all_h3_blk.append(h3_blk)

        h3_fl, _, fluct_idx = run_h3_fluctuation_suite(
            panel_df=panel,
            models=models,
            horizons=horizons,
            window_size=W_fluct,
            bandwidth=L_base,
            block_lengths=[b_fluct],
            n_boot_list=[B_fluct],
            boot_seed=seed_fluct,
            pvalue_convention=p_conv,
            batch_size=batch_fluct,
            alpha=alpha,
            precomputed_indices=fluct_idx,
        )
        h3_fl["seed_panel"] = int(sd)
        all_h3_fluct.append(h3_fl)

    def _concat(lst: List[pd.DataFrame]) -> pd.DataFrame:
        return pd.concat(lst, ignore_index=True) if lst else pd.DataFrame()

    dm_all = _concat(all_dm)
    eda_all = _concat(all_eda)
    h1_hac_all = _concat(all_h1_hac)
    h1_boot_all = _concat(all_h1_boot)
    h2_gw_all = _concat(all_h2_gw)
    h2_inter_all = _concat(all_h2_inter)
    h3_blk_all = _concat(all_h3_blk)
    h3_fluct_all = _concat(all_h3_fluct)

    # Summarize seed sensitivity (Section 11.5 - descriptive only, NO p-value averaging!)
    def _summarize(df: pd.DataFrame, group_cols: List[str], stat_col: str, holm_col: str, rej_col: str, effect_col: Optional[str] = None) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        out_rows = []
        for keys, grp in df.groupby(group_cols, sort=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            key_dict = dict(zip(group_cols, keys))
            ref = grp[grp["seed_panel"] == ref_seed]
            valid_p = grp[holm_col].dropna().to_numpy(dtype=float)
            stats_v = grp[stat_col].dropna().to_numpy(dtype=float)
            n_valid = int(len(valid_p))
            n_rej = int(grp[rej_col].sum())
            row = {
                **key_dict,
                "reference_stat": float(ref[stat_col].iloc[0]) if not ref.empty else float("nan"),
                "reference_raw_p": float(ref["raw_p"].iloc[0]) if not ref.empty else float("nan"),
                "reference_holm_p": float(ref[holm_col].iloc[0]) if not ref.empty else float("nan"),
                "reference_holm_reject": bool(ref[rej_col].iloc[0]) if not ref.empty else False,
                "n_valid_seed_tests": n_valid,
                "n_holm_rejections": n_rej,
                "rejection_frequency": float(n_rej / n_valid) if n_valid > 0 else float("nan"),
                "median_holm_p_descriptive_only": float(np.median(valid_p)) if n_valid > 0 else float("nan"),
                "stat_min": float(np.min(stats_v)) if len(stats_v) else float("nan"),
                "stat_median": float(np.median(stats_v)) if len(stats_v) else float("nan"),
                "stat_max": float(np.max(stats_v)) if len(stats_v) else float("nan"),
            }
            if effect_col and effect_col in grp.columns:
                eff = grp[effect_col].dropna().to_numpy(dtype=float)
                row["effect_mean"] = float(np.mean(eff)) if len(eff) else float("nan")
                row["effect_sd"] = float(np.std(eff, ddof=1)) if len(eff) > 1 else 0.0
                row["effect_positive_frac"] = float(np.mean(eff > 0.0)) if len(eff) else float("nan")
                row["sign_consistent"] = bool(len(eff) > 0 and (np.all(eff > 0.0) or np.all(eff < 0.0)))
            row["diagnostic_note"] = "conditional_robustness_diagnostic_NOT_independent_datasets"
            out_rows.append(row)
        return pd.DataFrame(out_rows)

    return {
        "dm_by_seed": dm_all,
        "eda_by_seed": eda_all,
        "h1_hac_by_seed": h1_hac_all,
        "h1_boot_by_seed": h1_boot_all,
        "h2_gw_by_seed": h2_gw_all,
        "h2_inter_by_seed": h2_inter_all,
        "h3_block_by_seed": h3_blk_all,
        "h3_fluct_by_seed": h3_fluct_all,
        "summary_h1_boot": _summarize(h1_boot_all, ["model"], "wald_stat", "holm_p", "holm_reject"),
        "summary_h1_hac": _summarize(h1_hac_all, ["model"], "wald_stat", "holm_p", "holm_reject"),
        "summary_h2_gw": _summarize(h2_gw_all, ["model", "horizon"], "wald_stat", "holm_p", "holm_reject", "mean_d_tilde_full"),
        "summary_h2_inter": _summarize(h2_inter_all, ["model"], "wald_stat", "holm_p", "holm_reject"),
        "summary_h3_block": _summarize(h3_blk_all, ["model", "horizon"], "wald_stat", "holm_p", "holm_reject"),
        "summary_h3_fluct": _summarize(h3_fluct_all, ["model", "horizon"], "sup_abs_stat", "holm_p", "holm_reject"),
        "summary_dm": _summarize(dm_all, ["model", "horizon"], "dm_stat_hln", "holm_p_joint_40", "holm_reject_joint_40", "mean_d"),
    }

