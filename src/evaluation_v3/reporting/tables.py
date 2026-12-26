"""Publication-ready CSV and LaTeX table generator (Section 15).

Generates Main Tables (4-13), Appendix Tables (A4, A5, B1-B3), and Supplementary
Tables directly from computed evaluation outputs — ZERO hardcoded numbers, ZERO
fixed row filtering by prior significance, traceable to source checksums & config hash.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ..config import atomic_write_csv, atomic_write_text


def _fmt_p(val: float) -> str:
    if pd.isna(val) or not np.isfinite(val):
        return "--"
    if val < 0.0001:
        return "<0.0001"
    return f"{val:.4f}"


def _df_to_latex_booktabs(df: pd.DataFrame, caption: str, label: str, note: str = "") -> str:
    cols = list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\small",
        f"\\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(str(c).replace("_", r"\_") for c in cols) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                cells.append("--")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:.4f}" if abs(v) < 1000 else f"{v:,.2f}")
            else:
                cells.append(str(v).replace("_", r"\_").replace("%", r"\%"))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
    ])
    if note:
        lines.append(f"\\par\\smallskip\\footnotesize\\textit{{Note:}} {note}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def _save_table(df: pd.DataFrame, tables_dir: Path, stem: str, caption: str, label: str, note: str = "") -> None:
    if df is None or df.empty:
        return
    atomic_write_csv(df, tables_dir / f"{stem}.csv")
    tex = _df_to_latex_booktabs(df, caption=caption, label=label, note=note)
    atomic_write_text(tables_dir / f"{stem}.tex", tex)


def generate_all_tables(
    results: Dict[str, Any],
    cfg: Dict[str, Any],
    tables_dir: Path,
    appendix_dir: Path,
    training_audit_dir: Optional[Path] = None,
    training_config_dir: Optional[Path] = None,
) -> Dict[str, str]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    appendix_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, str] = {}
    config_hash = cfg.get("_config_hash", "")[:12]
    trace_note = f"Generated dynamically by Evaluation Pipeline V3 (config hash {config_hash})."

    # Table 4: Panel A (Reference OOS R2 %) & Panel B (Neural multi-seed Mean +/- SD %)
    ref_acc = results.get("reference_accuracy")
    if isinstance(ref_acc, pd.DataFrame) and not ref_acc.empty:
        t4a = ref_acc.pivot(index="model", columns="horizon", values="oos_r2") * 100.0
        t4a = t4a.reset_index()
        _save_table(
            t4a,
            tables_dir,
            "table_4_panel_a_reference_oos_r2",
            "Table 4 (Panel A): Reference-Fit Out-of-Sample $R^2$ (\\%) Relative to Fixed Purged Historical Mean",
            "tab:t4_panel_a",
            note=f"Values in percent (\\%). Reference seed 42 for neural models. {trace_note}",
        )
        exported["table_4_panel_a"] = str(tables_dir / "table_4_panel_a_reference_oos_r2.csv")

        # Table A4: RMSE and MAE
        a4 = ref_acc[["model", "horizon", "rmse", "mae", "mean_forecast_error", "forecast_std", "forecast_target_corr"]].copy()
        _save_table(
            a4,
            appendix_dir,
            "table_a4_rmse_mae",
            "Table A4: Out-of-Sample RMSE, MAE, and Forecast Dispersion (Raw Decimal Log Returns)",
            "tab:a4_rmse_mae",
            note=trace_note,
        )
        exported["table_a4"] = str(appendix_dir / "table_a4_rmse_mae.csv")

    ms_sum = results.get("multiseed_summary")
    if isinstance(ms_sum, pd.DataFrame) and not ms_sum.empty:
        t4b = ms_sum.copy()
        t4b["mean_sd_pct"] = t4b.apply(lambda r: f"{r['mean_oos_r2']*100:.2f} +/- {r['sd_oos_r2']*100:.2f}", axis=1)
        t4b_piv = t4b.pivot(index="model", columns="horizon", values="mean_sd_pct").reset_index()
        _save_table(
            t4b_piv,
            tables_dir,
            "table_4_panel_b_multiseed_oos_r2",
            "Table 4 (Panel B): Neural Multi-Seed Out-of-Sample $R^2$ (Mean $\\pm$ SD, \\%)",
            "tab:t4_panel_b",
            note=f"Mean of seed-specific OOS $R^2$ (not ensemble $R^2$) across predetermined seeds. {trace_note}",
        )
        exported["table_4_panel_b"] = str(tables_dir / "table_4_panel_b_multiseed_oos_r2.csv")

        # Table B3: Full multi-seed summary
        _save_table(
            ms_sum,
            appendix_dir,
            "table_b3_full_multiseed",
            "Table B3: Full Multi-Seed Performance Distribution Across Neural Architectures",
            "tab:b3_multiseed",
            note=trace_note,
        )
        exported["table_b3"] = str(appendix_dir / "table_b3_full_multiseed.csv")

    # Table 5: Directional Accuracy & Excess DA
    eda = results.get("reference_eda")
    if isinstance(eda, pd.DataFrame) and not eda.empty:
        t5 = eda[[
            "model", "horizon", "da", "naive_positive_da", "excess_da",
            "z_stat", "raw_p", "holm_p_joint_40", "holm_reject_joint_40", "test_status"
        ]].copy()
        t5["da_pct"] = t5["da"] * 100.0
        t5["excess_da_pp"] = t5["excess_da"] * 100.0
        _save_table(
            t5,
            tables_dir,
            "table_5_directional_accuracy",
            "Table 5: Directional Accuracy (\\%) and Excess Directional Accuracy (pp) with Newey-West Inference",
            "tab:t5_da",
            note=f"Holm adjustment across joint family of 40 model-horizon pairs. {trace_note}",
        )
        exported["table_5"] = str(tables_dir / "table_5_directional_accuracy.csv")

    # Table 6: H1 HAC and Synchronized Bootstrap
    h1_hac = results.get("h1_hac")
    h1_boot = results.get("h1_boot")
    if isinstance(h1_hac, pd.DataFrame) and not h1_hac.empty:
        _save_table(
            h1_hac,
            tables_dir,
            "table_6a_h1_hac",
            "Table 6A: H1 Multi-Horizon Joint HAC Wald Tests Across Bandwidths",
            "tab:t6a_h1_hac",
            note=trace_note,
        )
        exported["table_6a"] = str(tables_dir / "table_6a_h1_hac.csv")
    if isinstance(h1_boot, pd.DataFrame) and not h1_boot.empty:
        _save_table(
            h1_boot,
            tables_dir,
            "table_6b_h1_bootstrap",
            "Table 6B: H1 Synchronized Moving-Block Bootstrap Results",
            "tab:t6b_h1_boot",
            note=trace_note,
        )
        exported["table_6b"] = str(tables_dir / "table_6b_h1_bootstrap.csv")

    # Table 7 & 9: GW-CPA (Baseline & Alternative Volatility Definitions)
    h2_gw = results.get("h2_gw")
    base_reg = cfg["inference"]["h2_regimes"]["baseline_col"]
    L_base = cfg["inference"]["hac_bandwidth_baseline"]
    if isinstance(h2_gw, pd.DataFrame) and not h2_gw.empty:
        t7 = h2_gw[(h2_gw["regime_col"] == base_reg) & (h2_gw["bandwidth_spec"] == f"L{L_base}")].copy()
        _save_table(
            t7,
            tables_dir,
            "table_7_gw_cpa_baseline",
            "Table 7: GW-CPA-Type Conditional Benchmark Parity Tests (Baseline 20D 33/67)",
            "tab:t7_gw_cpa",
            note=f"All model-horizon pairs reported without pre-filtering. {trace_note}",
        )
        exported["table_7"] = str(tables_dir / "table_7_gw_cpa_baseline.csv")

        t9 = h2_gw[h2_gw["bandwidth_spec"] == f"L{L_base}"].groupby(["regime_col", "horizon"], as_index=False).agg(
            n_models=("model", "nunique"),
            n_holm_reject=("holm_reject", "sum"),
        )
        _save_table(
            t9,
            tables_dir,
            "table_9_alternative_volatility_defs",
            "Table 9: GW-CPA Holm Rejection Counts Across Alternative Volatility Regime Definitions",
            "tab:t9_alt_vol",
            note=trace_note,
        )
        exported["table_9"] = str(tables_dir / "table_9_alternative_volatility_defs.csv")

    # Table 8: Horizon-Regime Interaction
    h2_inter = results.get("h2_inter")
    if isinstance(h2_inter, pd.DataFrame) and not h2_inter.empty:
        _save_table(
            h2_inter,
            tables_dir,
            "table_8_horizon_regime_interaction",
            "Table 8: Horizon-Regime Interaction Wald Tests and Bandwidth/Regime Sensitivity",
            "tab:t8_interaction",
            note=trace_note,
        )
        exported["table_8"] = str(tables_dir / "table_8_horizon_regime_interaction.csv")

    # Table 10: Calendar-Block Stability
    h3_blk = results.get("h3_blocks_holdout")
    if isinstance(h3_blk, pd.DataFrame) and not h3_blk.empty:
        _save_table(
            h3_blk,
            tables_dir,
            "table_10_calendar_block_stability",
            "Table 10: Holdout Calendar-Block Stability Wald Tests",
            "tab:t10_blocks",
            note=f"Excludes Nov-Dec 2020 only in block equality test. {trace_note}",
        )
        exported["table_10"] = str(tables_dir / "table_10_calendar_block_stability.csv")

    # Table 11: Rolling Fluctuation
    h3_fl = results.get("h3_fluct")
    if isinstance(h3_fl, pd.DataFrame) and not h3_fl.empty:
        _save_table(
            h3_fl,
            tables_dir,
            "table_11_rolling_fluctuation",
            "Table 11: Giacomini-Rossi-Type Rolling Fluctuation Tests",
            "tab:t11_fluct",
            note=f"Departure pattern distinguishes persistent underperformance from mixed-sign fluctuation. {trace_note}",
        )
        exported["table_11"] = str(tables_dir / "table_11_rolling_fluctuation.csv")

    # Table 12: Holm Rejection Counts Across Sensitivity Specifications
    rej_rows = []
    for name, df_key, spec_cols in [
        ("H1_HAC", "h1_hac", ["bandwidth"]),
        ("H1_BOOT", "h1_boot", ["block_length", "bandwidth"]),
        ("H2_GW", "h2_gw", ["regime_col", "bandwidth_spec"]),
        ("H2_INTER", "h2_inter", ["regime_col", "bandwidth"]),
        ("H3_BLOCK_HOLDOUT", "h3_blocks_holdout", ["bandwidth"]),
        ("H3_FLUCT", "h3_fluct", ["n_boot", "block_length"]),
    ]:
        df_r = results.get(df_key)
        if isinstance(df_r, pd.DataFrame) and not df_r.empty and "holm_reject" in df_r.columns:
            grp = df_r.groupby(spec_cols, as_index=False).agg(
                n_tests=("holm_reject", "count"),
                n_holm_reject=("holm_reject", "sum"),
            )
            for _, row in grp.iterrows():
                spec_str = ", ".join(f"{c}={row[c]}" for c in spec_cols)
                rej_rows.append({
                    "test_family": name,
                    "specification": spec_str,
                    "n_tests": int(row["n_tests"]),
                    "n_holm_reject": int(row["n_holm_reject"]),
                })
    if rej_rows:
        t12 = pd.DataFrame(rej_rows)
        _save_table(
            t12,
            tables_dir,
            "table_12_holm_rejection_counts",
            "Table 12: Holm-Adjusted Rejection Counts Across Sensitivity Specifications",
            "tab:t12_rejections",
            note=trace_note,
        )
        exported["table_12"] = str(tables_dir / "table_12_holm_rejection_counts.csv")

    # Table 13 & Table B2: Alternative Benchmark DM Comparisons
    bm_df = results.get("benchmarks_main")
    if isinstance(bm_df, pd.DataFrame) and not bm_df.empty:
        _save_table(
            bm_df,
            tables_dir,
            "table_13_alternative_benchmarks_dm",
            "Table 13: Alternative Benchmark OOS $R^2$ and Diebold-Mariano Comparisons",
            "tab:t13_benchmarks",
            note=trace_note,
        )
        exported["table_13"] = str(tables_dir / "table_13_alternative_benchmarks_dm.csv")

        b2 = bm_df.groupby(["benchmark", "horizon"], as_index=False).agg(
            mean_oos_r2_pct=("oos_r2_vs_benchmark", lambda s: float(s.mean() * 100.0)),
            mean_delta_vs_hm_pp=("delta_r2_vs_hm_pp", "mean"),
            n_sign_reversals=("sign_reversal_vs_hm", "sum"),
            n_dm_holm_reject=("holm_reject_within_horizon", "sum"),
        )
        _save_table(
            b2,
            appendix_dir,
            "table_b2_benchmark_summary",
            "Table B2: Summary of Alternative Benchmark Sensitivity Across Horizons",
            "tab:b2_benchmarks",
            note=trace_note,
        )
        exported["table_b2"] = str(appendix_dir / "table_b2_benchmark_summary.csv")

    # Table B1: Walk-Forward Validation Performance
    val_acc = results.get("validation_accuracy")
    if isinstance(val_acc, pd.DataFrame) and not val_acc.empty:
        _save_table(
            val_acc,
            appendix_dir,
            "table_b1_validation_performance",
            "Table B1: Walk-Forward Validation Out-of-Sample Performance",
            "tab:b1_validation",
            note=trace_note,
        )
        exported["table_b1"] = str(appendix_dir / "table_b1_validation_performance.csv")

    # Table A1-A3: Selected Hyperparameters (read from pure JSON, zero checkpoints)
    if training_config_dir is not None and training_config_dir.exists():
        sel_path = training_config_dir / "selected_hyperparameters.json"
        if sel_path.exists():
            import json
            sel_map = json.loads(sel_path.read_text(encoding="utf-8"))
            hp_rows = []
            for key_str, params in sorted(sel_map.items()):
                parts = key_str.split("__", 1)
                m_name = parts[0] if len(parts) == 2 else key_str
                hz_name = parts[1] if len(parts) == 2 else ""
                hp_rows.append({"model": m_name, "horizon": hz_name, "selected_hyperparameters": json.dumps(params, sort_keys=True)})
            if hp_rows:
                hp_df = pd.DataFrame(hp_rows)
                _save_table(
                    hp_df,
                    appendix_dir,
                    "table_a1_a3_selected_hyperparameters",
                    "Tables A1--A3: Fold-5 Selected Hyperparameters Across All Models and Horizons",
                    "tab:a1_a3_hyperparams",
                    note=f"Read directly from Training V3 JSON artifact without loading checkpoints. {trace_note}",
                )
                exported["table_a1_a3"] = str(appendix_dir / "table_a1_a3_selected_hyperparameters.csv")

    # Table A5, TC5 (XGBoost), TC6 (Effective Sample Sizes) from Training V3 Audit CSVs
    if training_audit_dir is not None and training_audit_dir.exists():
        for csv_name, stem, cap, lbl, key in [
            ("training_convergence.csv", "table_a5_training_convergence", "Table A5: Neural Training Duration and Convergence Diagnostics (TC7)", "tab:a5_convergence", "table_a5"),
            ("effective_sample_sizes.csv", "supp_table_tc6_effective_sample_sizes", "Supplementary Table TC6: Effective Training and Validation Sample Sizes", "tab:tc6_samples", "table_tc6"),
            ("xgboost_tree_diagnostics.csv", "supp_table_tc5_xgboost_diagnostics", "Supplementary Table TC5: XGBoost Tree Split and Constant-Prediction Diagnostics", "tab:tc5_xgb", "table_tc5"),
        ]:
            p_csv = training_audit_dir / csv_name
            if p_csv.exists():
                df_a = pd.read_csv(p_csv)
                if not df_a.empty:
                    _save_table(
                        df_a,
                        appendix_dir,
                        stem,
                        cap,
                        lbl,
                        note=f"Read directly from Training V3 audit CSV without loading checkpoints. {trace_note}",
                    )
                    exported[key] = str(appendix_dir / f"{stem}.csv")

    # Supplementary tables (ranking sensitivity, H1/H2/H3 seed-specific sensitivity, non-overlapping)
    for key, fname, cap, lbl in [
        ("ranking_sensitivity", "supp_table_ranking_sensitivity", "Supplementary Table S1: Model Ranking Sensitivity (Reference vs Multi-Seed Mean/Median)", "tab:s1_ranking"),
        ("ms_summary_h1_boot", "supp_table_h1_seed_sensitivity", "Supplementary Table S2: H1 Synchronized Bootstrap Seed-Specific Sensitivity", "tab:s2_h1_seed"),
        ("ms_summary_h2_gw", "supp_table_h2_gw_seed_sensitivity", "Supplementary Table S3: H2 GW-CPA Seed-Specific Sensitivity", "tab:s3_h2_gw_seed"),
        ("ms_summary_h2_inter", "supp_table_h2_inter_seed_sensitivity", "Supplementary Table S4: H2 Horizon-Regime Interaction Seed-Specific Sensitivity", "tab:s4_h2_inter_seed"),
        ("ms_summary_h3_block", "supp_table_h3_block_seed_sensitivity", "Supplementary Table S5: H3 Calendar-Block Seed-Specific Sensitivity", "tab:s5_h3_block_seed"),
        ("ms_summary_h3_fluct", "supp_table_h3_fluct_seed_sensitivity", "Supplementary Table S6: H3 Rolling Fluctuation Seed-Specific Sensitivity", "tab:s6_h3_fluct_seed"),
        ("non_overlapping_summary", "supp_table_non_overlapping", "Supplementary Table S7: Non-Overlapping Origin Robustness Across All Offsets", "tab:s7_non_overlap"),
    ]:
        df_s = results.get(key)
        if isinstance(df_s, pd.DataFrame) and not df_s.empty:
            _save_table(df_s, appendix_dir, fname, cap, lbl, note=trace_note)
            exported[key] = str(appendix_dir / f"{fname}.csv")

    return exported

