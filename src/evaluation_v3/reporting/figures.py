"""Publication-quality colorblind-accessible figures (Section 15).

Outputs vector PDF, >=300 DPI PNG, and SVG (configurable).
Zero hardcoded numbers — every plot is drawn dynamically from evaluation results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito colorblind-safe palette
OKABE_ITO = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#000000", "#F0E442",
]
REGIME_COLORS = {"Low": "#009E73", "Normal": "#56B4E9", "High": "#D55E00"}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, formats: List[str], dpi: int) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


def generate_all_figures(
    results: Dict[str, Any],
    holdout_ref_df: pd.DataFrame,
    cfg: Dict[str, Any],
    figures_dir: Path,
) -> Dict[str, List[str]]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    rep = cfg.get("reporting", {})
    formats = list(rep.get("figure_formats", ["pdf", "png"]))
    dpi = int(rep.get("figure_dpi", 300))
    exported: Dict[str, List[str]] = {}

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Figure 1: Evaluation calendar and baseline volatility regimes
    base_reg = cfg["inference"]["h2_regimes"]["baseline_col"]
    if not holdout_ref_df.empty and base_reg in holdout_ref_df.columns:
        cal = holdout_ref_df.drop_duplicates("forecast_origin").sort_values("forecast_origin")
        fig, ax = plt.subplots(figsize=(8.5, 3.2))
        reg_num = cal[base_reg].map({"Low": 0, "Normal": 1, "High": 2})
        for rname, rval in [("Low", 0), ("Normal", 1), ("High", 2)]:
            m = reg_num == rval
            ax.scatter(cal.loc[m, "forecast_origin"], reg_num[m], s=8, color=REGIME_COLORS[rname], label=f"{rname} (n={int(m.sum())})")
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["Low", "Normal", "High"])
        ax.set_title("Figure 1: Holdout Forecast Calendar and Baseline Expanding Volatility Regimes (20D 33/67)")
        ax.set_xlabel("Forecast Origin Date")
        ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
        exported["figure_1"] = _save_fig(fig, figures_dir, "figure_1_evaluation_calendar_regimes", formats, dpi)

    # Figure 2: Regime-specific OOS R2
    reg_acc = results.get("regime_accuracy")
    if isinstance(reg_acc, pd.DataFrame) and not reg_acc.empty:
        sub = reg_acc[reg_acc["regime_col"] == base_reg]
        horizons = list(sub["horizon"].unique())
        if horizons:
            fig, axes = plt.subplots(1, len(horizons), figsize=(3.2 * len(horizons), 3.6), sharey=True)
            if len(horizons) == 1:
                axes = [axes]
            for ax, hz in zip(axes, horizons):
                g = sub[sub["horizon"] == hz]
                models = list(g["model"].unique())
                x = np.arange(len(models))
                w = 0.25
                for i, rname in enumerate(["Low", "Normal", "High"]):
                    vals = [
                        float(g[(g["model"] == m) & (g["regime"] == rname)]["within_regime_oos_r2"].iloc[0] * 100.0)
                        if not g[(g["model"] == m) & (g["regime"] == rname)].empty else np.nan
                        for m in models
                    ]
                    ax.bar(x + (i - 1) * w, vals, width=w, color=REGIME_COLORS[rname], label=rname)
                ax.axhline(0.0, color="#333333", linewidth=0.8, linestyle="--")
                ax.set_xticks(x)
                ax.set_xticklabels(models, rotation=45, ha="right")
                ax.set_title(f"{hz}")
            axes[0].set_ylabel("Within-Regime OOS $R^2$ (%)")
            axes[0].legend(frameon=False, ncol=3, loc="upper left")
            fig.suptitle("Figure 2: Regime-Specific Out-of-Sample $R^2$ Across Forecast Horizons", y=1.02)
            exported["figure_2"] = _save_fig(fig, figures_dir, "figure_2_regime_oos_r2", formats, dpi)

    # Figure 3: Rolling forecast performance (signed fluctuation stats)
    rolling = results.get("h3_rolling")
    if isinstance(rolling, pd.DataFrame) and not rolling.empty:
        horizons = list(rolling["horizon"].unique())
        fig, axes = plt.subplots(len(horizons), 1, figsize=(8.5, 2.4 * len(horizons)), sharex=True)
        if len(horizons) == 1:
            axes = [axes]
        models = list(rolling["model"].unique())
        for ax, hz in zip(axes, horizons):
            g = rolling[rolling["horizon"] == hz]
            for idx, m in enumerate(models):
                gm = g[g["model"] == m].sort_values("window_end_date")
                if not gm.empty:
                    ax.plot(gm["window_end_date"], gm["rolling_fluctuation_stat"], label=m, color=OKABE_ITO[idx % len(OKABE_ITO)], linewidth=1.0)
            ax.axhline(0.0, color="#333333", linewidth=0.7, linestyle="--")
            ax.set_ylabel(f"{hz}\nFluct. Stat")
        axes[0].set_title("Figure 3: Rolling Fluctuation Test Statistics (Signed Local Performance Relative to HM)")
        axes[-1].set_xlabel("Window End Date")
        axes[0].legend(frameon=False, ncol=4, loc="upper right")
        exported["figure_3"] = _save_fig(fig, figures_dir, "figure_3_rolling_fluctuation", formats, dpi)

    # Figure 4: Multi-seed performance distribution
    seed_runs = results.get("multiseed_runs")
    if isinstance(seed_runs, pd.DataFrame) and not seed_runs.empty:
        neur = seed_runs[seed_runs["model_family"] == "neural"]
        if not neur.empty:
            horizons = list(neur["horizon"].unique())
            n_models = list(neur["model"].unique())
            fig, axes = plt.subplots(1, len(horizons), figsize=(3.2 * len(horizons), 3.6), sharey=True)
            if len(horizons) == 1:
                axes = [axes]
            for ax, hz in zip(axes, horizons):
                g = neur[neur["horizon"] == hz]
                data = [g[g["model"] == m]["oos_r2"].dropna().to_numpy() * 100.0 for m in n_models]
                ax.boxplot(data, tick_labels=n_models, showmeans=True)
                ax.axhline(0.0, color="#333333", linewidth=0.8, linestyle="--")
                ax.set_title(f"{hz}")
                ax.tick_params(axis="x", rotation=35)
            axes[0].set_ylabel("OOS $R^2$ (%) Across Seeds")
            fig.suptitle("Figure 4: Multi-Seed Out-of-Sample $R^2$ Distribution Across Neural Architectures", y=1.02)
            exported["figure_4"] = _save_fig(fig, figures_dir, "figure_4_multiseed_distribution", formats, dpi)

    # Figure 5: Feature ablation
    abl = results.get("ablation")
    if isinstance(abl, pd.DataFrame) and not abl.empty and "delta_oos_r2_pp" in abl.columns:
        models_a = list(abl["model"].unique())
        fig, axes = plt.subplots(1, len(models_a), figsize=(4.0 * len(models_a), 3.8), sharey=True)
        if len(models_a) == 1:
            axes = [axes]
        for ax, m in zip(axes, models_a):
            g = abl[abl["model"] == m].pivot(index="feature_set", columns="horizon", values="delta_oos_r2_pp")
            im = ax.imshow(g.to_numpy(dtype=float), cmap="RdBu_r", aspect="auto")
            ax.set_xticks(np.arange(len(g.columns)))
            ax.set_xticklabels(g.columns)
            ax.set_yticks(np.arange(len(g.index)))
            ax.set_yticklabels(g.index)
            ax.set_title(m)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Delta OOS R2 (pp)")
        fig.suptitle("Figure 5: Feature-Group Ablation Impact ($\\Delta$ OOS $R^2$, percentage points)", y=1.02)
        exported["figure_5"] = _save_fig(fig, figures_dir, "figure_5_feature_ablation", formats, dpi)

    # Figure 6: Benchmark sensitivity
    bm = results.get("benchmarks_main")
    if isinstance(bm, pd.DataFrame) and not bm.empty:
        piv = bm.pivot_table(index="benchmark", columns="horizon", values="delta_r2_vs_hm_pp", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(7.5, max(3.5, 0.35 * len(piv))))
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="RdBu_r", aspect="auto")
        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels(piv.index)
        ax.set_title("Figure 6: Mean $\\Delta$ OOS $R^2$ (pp) Relative to Fixed Purged HM Across Benchmarks")
        fig.colorbar(im, ax=ax, label="Mean Delta OOS R2 (pp)")
        exported["figure_6"] = _save_fig(fig, figures_dir, "figure_6_benchmark_sensitivity", formats, dpi)

    # Figure B1: TSMixer seed x horizon distribution (supplementary)
    if isinstance(seed_runs, pd.DataFrame) and not seed_runs.empty:
        tsm = seed_runs[seed_runs["model"] == "TSMixer"]
        if not tsm.empty:
            fig, ax = plt.subplots(figsize=(7.2, 3.6))
            for idx, hz in enumerate(tsm["horizon"].unique()):
                g = tsm[tsm["horizon"] == hz].sort_values("seed")
                ax.plot(g["seed"].astype(str), g["oos_r2"] * 100.0, marker="o", label=hz, color=OKABE_ITO[idx % len(OKABE_ITO)])
            ax.axhline(0.0, color="#333333", linewidth=0.8, linestyle="--")
            ax.set_xlabel("Training Seed")
            ax.set_ylabel("TSMixer OOS $R^2$ (%)")
            ax.set_title("Figure B1: TSMixer Seed-by-Seed Out-of-Sample $R^2$ Across Horizons")
            ax.legend(frameon=False, ncol=5)
            exported["figure_b1"] = _save_fig(fig, figures_dir, "figure_b1_tsmixer_seeds", formats, dpi)

    return exported

