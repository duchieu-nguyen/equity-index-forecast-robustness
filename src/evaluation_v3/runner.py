"""Main orchestrator for Statistical Evaluation Pipeline V3.

Supports:
- Config-driven full or partial component execution.
- Filtering by models, horizons, and seeds.
- Legacy V2 reproduction + quantitative diff against V2 reference tables.
- Execution manifest with prediction checksums, software versions, seeds, and timing.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import scipy
import statsmodels

from .config import atomic_write_csv, atomic_write_json, compute_dict_hash, resolve_path
from .inference.dm_and_da import apply_dm_and_eda_holm, diebold_mariano_hln, excess_da_test
from .inference.h1_horizon import run_h1_suite
from .inference.h2_regimes import run_h2_suite
from .inference.h3_stability import run_h3_calendar_blocks, run_h3_fluctuation_suite
from .io.loader import EvaluationDataset, load_dataset
from .metrics.accuracy import compute_accuracy_metrics
from .reporting.audit_inventory import export_method_inventory
from .reporting.figures import generate_all_figures
from .reporting.summary_report import write_results_summary
from .reporting.tables import generate_all_tables
from .robustness.ablation import evaluate_ablation
from .robustness.benchmarks import evaluate_alternative_benchmarks
from .robustness.multiseed import compute_multiseed_performance, run_multiseed_statistical_tests
from .robustness.non_overlapping import evaluate_non_overlapping
from .validation.input_validator import validate_evaluation_inputs

ALL_COMPONENTS = [
    "validate",
    "reference",
    "h1",
    "h2",
    "h3",
    "multiseed",
    "ablation",
    "benchmarks",
    "non_overlapping",
    "tables",
    "figures",
]


def _filter_df(
    df: Optional[pd.DataFrame],
    models: Optional[List[str]],
    horizons: Optional[List[str]],
    seeds: Optional[List[int]] = None,
) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return df
    out = df
    if models and "model" in out.columns:
        out = out[out["model"].isin(models)]
    if horizons and "horizon" in out.columns:
        out = out[out["horizon"].isin(horizons)]
    if seeds and "seed" in out.columns:
        # Keep deterministic conventional models (seed NA or is_reference) + requested neural seeds
        out = out[out["seed"].isna() | out["seed"].isin(seeds)]
    return out.copy()


def _compute_validation_accuracy(
    val_df: Optional[pd.DataFrame],
    models: List[str],
    horizons: List[str],
) -> pd.DataFrame:
    if val_df is None or val_df.empty:
        return pd.DataFrame()
    rows = []
    for m in models:
        for hz in horizons:
            g = val_df[(val_df["model"] == m) & (val_df["horizon"] == hz)].sort_values("forecast_origin")
            if g.empty:
                continue
            met = compute_accuracy_metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy(), g["y_hm"].to_numpy())
            rows.append({"model": m, "horizon": hz, "n_folds": int(g["fold"].nunique()), **met})
    return pd.DataFrame(rows)


def _ckpt_is_valid(
    ckpt_path: Path,
    run_sig: str,
) -> Optional[Dict[str, Any]]:
    if not ckpt_path.is_file():
        return None
    try:
        meta = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if meta.get("status") != "completed" or meta.get("run_signature") != run_sig:
        return None
    for fpath in meta.get("outputs", {}).values():
        if not Path(fpath).is_file():
            return None
    return meta


def _write_ckpt(ckpt_path: Path, component: str, run_sig: str, outputs: Dict[str, Path]) -> None:
    atomic_write_json(
        ckpt_path,
        {
            "component": component,
            "status": "completed",
            "run_signature": run_sig,
            "outputs": {k: str(v) for k, v in outputs.items() if v.is_file()},
        },
    )


def run_evaluation_pipeline(
    cfg: Dict[str, Any],
    components: Optional[List[str]] = None,
    models_filter: Optional[List[str]] = None,
    horizons_filter: Optional[List[str]] = None,
    seeds_filter: Optional[List[int]] = None,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    active = set(components) if components else set(ALL_COMPONENTS)

    out_root = resolve_path(cfg["paths"]["output_dir"])
    dirs = {
        "audit": out_root / "audit",
        "reference": out_root / "reference",
        "multiseed": out_root / "multiseed",
        "robustness": out_root / "robustness",
        "ablation": out_root / "ablation",
        "benchmarks": out_root / "benchmarks",
        "tables": out_root / "tables",
        "figures": out_root / "figures",
        "appendix": out_root / "appendix",
        "logs": out_root / "logs",
        "manifests": out_root / "manifests",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # Always export method inventory under audit/
    export_method_inventory(dirs["audit"])

    ds: EvaluationDataset = load_dataset(cfg)
    rd = cfg["research_design"]
    inf = cfg["inference"]

    models = models_filter or list(rd["models"])
    horizons = horizons_filter or list(rd["horizons"])
    seeds = seeds_filter or list(rd["neural_seeds"])
    conv_models = [m for m in rd["conventional_models"] if m in models]
    neur_models = [m for m in rd["neural_models"] if m in models]
    h_days = rd["horizon_days"]
    alpha = float(rd["alpha"])
    ref_seed = int(rd["reference_seed"])

    ckpt_dir = dirs["manifests"] / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_sig = compute_dict_hash({
        "config_hash": cfg.get("_config_hash"),
        "source_checksums": ds.source_checksums,
        "models": models,
        "horizons": horizons,
        "seeds": seeds,
    })

    results: Dict[str, Any] = {}
    completed_tasks: List[str] = []
    skipped_tasks: List[str] = []

    # 1. Input Validation
    if "validate" in active:
        strict = bool(cfg.get("reporting", {}).get("strict_validation", True)) and not (
            models_filter or horizons_filter or seeds_filter
        )
        val_summary = validate_evaluation_inputs(ds, cfg, dirs["audit"], strict=strict)
        results["validation_summary"] = val_summary
        completed_tasks.append("validate")

    holdout_df = _filter_df(ds.holdout, models, horizons, seeds)
    val_df = _filter_df(ds.validation, models, horizons, None)
    abl_df = _filter_df(ds.ablation, models, horizons, None)
    bm_df = _filter_df(ds.benchmarks, None, horizons, None)

    holdout_ref = holdout_df[holdout_df["is_reference"]].copy()

    # 2. Reference Accuracy, DM, Excess DA, Validation Accuracy
    if "reference" in active:
        ref_ckpt = ckpt_dir / "reference.done.json"
        meta_ref = None if force_rerun else _ckpt_is_valid(ref_ckpt, run_sig)
        if meta_ref is not None:
            outs = meta_ref["outputs"]
            results["reference_accuracy"] = pd.read_csv(outs["reference_accuracy"])
            results["reference_dm"] = pd.read_csv(outs["reference_dm"])
            results["reference_eda"] = pd.read_csv(outs["reference_eda"])
            results["validation_accuracy"] = pd.read_csv(outs["validation_accuracy"]) if "validation_accuracy" in outs else pd.DataFrame()
            completed_tasks.append("reference")
            skipped_tasks.append("reference")
        else:
            acc_rows, dm_rows, eda_rows = [], [], []
            extra_eda_rows = []
            extra_bws = inf.get("excess_da", {}).get("extra_bandwidth_sensitivity", [])
            for hz in horizons:
                hd = int(h_days[hz])
                for m in models:
                    g = holdout_ref[(holdout_ref["model"] == m) & (holdout_ref["horizon"] == hz)].sort_values("forecast_origin")
                    if g.empty:
                        continue
                    yt = g["y_true"].to_numpy(dtype=float)
                    yp = g["y_pred"].to_numpy(dtype=float)
                    yb = g["y_hm"].to_numpy(dtype=float)
                    acc_rows.append({"model": m, "horizon": hz, **compute_accuracy_metrics(yt, yp, yb)})
                    dm_rows.append({
                        "model": m,
                        "horizon": hz,
                        **diebold_mariano_hln(yt, yp, yb, horizon_days=hd, bartlett_sensitivity=bool(inf["dm_test"]["bartlett_fallback_sensitivity"])),
                    })
                    eda_rows.append({
                        "model": m,
                        "horizon": hz,
                        **excess_da_test(yt, yp, bandwidth=max(0, hd - 1)),
                    })
                    for L_ex in extra_bws:
                        extra_eda_rows.append({
                            "model": m,
                            "horizon": hz,
                            **excess_da_test(yt, yp, bandwidth=int(L_ex)),
                        })

            ref_acc = pd.DataFrame(acc_rows)
            ref_dm, ref_eda = apply_dm_and_eda_holm(pd.DataFrame(dm_rows), pd.DataFrame(eda_rows), alpha=alpha)
            val_acc = _compute_validation_accuracy(val_df, models, horizons)

            atomic_write_csv(ref_acc, dirs["reference"] / "reference_accuracy.csv")
            atomic_write_csv(ref_dm, dirs["reference"] / "reference_dm_hm.csv")
            atomic_write_csv(ref_eda, dirs["reference"] / "reference_excess_da.csv")
            if extra_eda_rows:
                atomic_write_csv(pd.DataFrame(extra_eda_rows), dirs["reference"] / "reference_excess_da_extra_lag.csv")
            if not val_acc.empty:
                atomic_write_csv(val_acc, dirs["reference"] / "validation_accuracy.csv")

            results["reference_accuracy"] = ref_acc
            results["reference_dm"] = ref_dm
            results["reference_eda"] = ref_eda
            results["validation_accuracy"] = val_acc
            _write_ckpt(ref_ckpt, "reference", run_sig, {
                "reference_accuracy": dirs["reference"] / "reference_accuracy.csv",
                "reference_dm": dirs["reference"] / "reference_dm_hm.csv",
                "reference_eda": dirs["reference"] / "reference_excess_da.csv",
                "validation_accuracy": dirs["reference"] / "validation_accuracy.csv",
            })
            completed_tasks.append("reference")

    # 3. H1 Multi-Horizon
    h1_idx_cache = None
    if "h1" in active and len(horizons) >= 2:
        h1_ckpt = ckpt_dir / "h1.done.json"
        meta_h1 = None if force_rerun else _ckpt_is_valid(h1_ckpt, run_sig)
        if meta_h1 is not None:
            outs = meta_h1["outputs"]
            results["h1_hac"] = pd.read_csv(outs["h1_hac"])
            results["h1_boot"] = pd.read_csv(outs["h1_boot"])
            completed_tasks.append("h1")
            skipped_tasks.append("h1")
        else:
            h1_cfg = inf["h1_bootstrap"]
            h1_hac, h1_boot, h1_idx_cache = run_h1_suite(
                panel_df=holdout_ref,
                models=models,
                horizons=horizons,
                bandwidths=inf["hac_bandwidths_sensitivity"],
                baseline_bandwidth=int(inf["hac_bandwidth_baseline"]),
                block_lengths=h1_cfg["block_lengths"],
                n_boot=int(h1_cfg["n_boot"]),
                boot_seed=int(h1_cfg["seed"]),
                pvalue_convention=inf.get("pvalue_convention", "finite_mc"),
                batch_size=int(h1_cfg["batch_size"]),
                alpha=alpha,
                resample_denominator_sensitivity=bool(h1_cfg.get("resample_denominator_sensitivity", False)),
            )
            atomic_write_csv(h1_hac, dirs["reference"] / "h1_hac_wald.csv")
            atomic_write_csv(h1_boot, dirs["reference"] / "h1_sync_bootstrap.csv")
            results["h1_hac"] = h1_hac
            results["h1_boot"] = h1_boot
            _write_ckpt(h1_ckpt, "h1", run_sig, {
                "h1_hac": dirs["reference"] / "h1_hac_wald.csv",
                "h1_boot": dirs["reference"] / "h1_sync_bootstrap.csv",
            })
            completed_tasks.append("h1")

    # 4. H2 Regimes (GW-CPA + Horizon-Regime Interaction)
    if "h2" in active:
        h2_ckpt = ckpt_dir / "h2.done.json"
        # Earlier H2 checkpoints only varied one dimension at a time.
        h2_sig = compute_dict_hash({"run": run_sig, "h2_grid": "full_v1"})
        meta_h2 = None if force_rerun else _ckpt_is_valid(h2_ckpt, h2_sig)
        if meta_h2 is not None:
            outs = meta_h2["outputs"]
            results["h2_gw"] = pd.read_csv(outs["h2_gw"])
            results["h2_inter"] = pd.read_csv(outs["h2_inter"])
            results["h2_coeffs"] = pd.read_csv(outs["h2_coeffs"])
            results["regime_accuracy"] = pd.read_csv(outs["regime_accuracy"])
            completed_tasks.append("h2")
            skipped_tasks.append("h2")
        else:
            h2_cfg = inf["h2_regimes"]
            h2_gw, h2_inter, h2_coeffs, reg_acc = run_h2_suite(
                panel_df=holdout_ref,
                models=models,
                horizons=horizons,
                horizon_days=h_days,
                regime_cols=h2_cfg["all_regime_cols"],
                baseline_regime_col=h2_cfg["baseline_col"],
                bandwidths=inf["hac_bandwidths_sensitivity"],
                baseline_bandwidth=int(inf["hac_bandwidth_baseline"]),
                include_horizon_lag_sensitivity=bool(h2_cfg.get("include_horizon_lag_sensitivity", True)),
                alpha=alpha,
            )
            atomic_write_csv(h2_gw, dirs["reference"] / "h2_gw_cpa.csv")
            atomic_write_csv(h2_inter, dirs["reference"] / "h2_horizon_regime_interaction.csv")
            atomic_write_csv(h2_coeffs, dirs["reference"] / "h2_interaction_coefficients.csv")
            atomic_write_csv(reg_acc, dirs["reference"] / "h2_regime_accuracy.csv")
            results["h2_gw"] = h2_gw
            results["h2_inter"] = h2_inter
            results["h2_coeffs"] = h2_coeffs
            results["regime_accuracy"] = reg_acc
            _write_ckpt(h2_ckpt, "h2", h2_sig, {
                "h2_gw": dirs["reference"] / "h2_gw_cpa.csv",
                "h2_inter": dirs["reference"] / "h2_horizon_regime_interaction.csv",
                "h2_coeffs": dirs["reference"] / "h2_interaction_coefficients.csv",
                "regime_accuracy": dirs["reference"] / "h2_regime_accuracy.csv",
            })
            completed_tasks.append("h2")

    # 5. H3 Temporal Stability (Calendar Blocks + Rolling Fluctuation)
    fluct_idx_cache = None
    if "h3" in active:
        h3_ckpt = ckpt_dir / "h3.done.json"
        meta_h3 = None if force_rerun else _ckpt_is_valid(h3_ckpt, run_sig)
        if meta_h3 is not None:
            outs = meta_h3["outputs"]
            results["h3_blocks_holdout"] = pd.read_csv(outs["h3_blocks_holdout"])
            results["h3_blocks_validation"] = pd.read_csv(outs["h3_blocks_validation"]) if "h3_blocks_validation" in outs else pd.DataFrame()
            results["h3_fluct"] = pd.read_csv(outs["h3_fluct"])
            results["h3_rolling"] = pd.read_csv(outs["h3_rolling"], parse_dates=["window_end_date"]) if "h3_rolling" in outs else pd.DataFrame()
            completed_tasks.append("h3")
            skipped_tasks.append("h3")
        else:
            blk_cfg = inf["h3_blocks"]
            h3_blk_h = run_h3_calendar_blocks(
                panel_df=holdout_ref,
                sample_label="holdout",
                target_blocks=blk_cfg["holdout_blocks"],
                models=models,
                horizons=horizons,
                bandwidths=inf["hac_bandwidths_sensitivity"],
                alpha=alpha,
            )
            h3_blk_v = run_h3_calendar_blocks(
                panel_df=val_df,
                sample_label="validation",
                target_blocks=blk_cfg["validation_blocks"],
                models=models,
                horizons=horizons,
                bandwidths=inf["hac_bandwidths_sensitivity"],
                alpha=alpha,
            )
            fl_cfg = inf["h3_fluctuation"]
            h3_fl, h3_roll, fluct_idx_cache = run_h3_fluctuation_suite(
                panel_df=holdout_ref,
                models=models,
                horizons=horizons,
                window_size=int(fl_cfg["window_size"]),
                bandwidth=int(inf["hac_bandwidth_baseline"]),
                block_lengths=fl_cfg["block_lengths"],
                n_boot_list=fl_cfg["n_boot_sensitivity"],
                boot_seed=int(fl_cfg["seed"]),
                pvalue_convention=inf.get("pvalue_convention", "finite_mc"),
                batch_size=int(fl_cfg["batch_size"]),
                alpha=alpha,
            )
            atomic_write_csv(h3_blk_h, dirs["reference"] / "h3_calendar_blocks_holdout.csv")
            if not h3_blk_v.empty:
                atomic_write_csv(h3_blk_v, dirs["reference"] / "h3_calendar_blocks_validation.csv")
            atomic_write_csv(h3_fl, dirs["reference"] / "h3_fluctuation.csv")
            if not h3_roll.empty:
                atomic_write_csv(h3_roll, dirs["reference"] / "h3_rolling_series.csv")
            results["h3_blocks_holdout"] = h3_blk_h
            results["h3_blocks_validation"] = h3_blk_v
            results["h3_fluct"] = h3_fl
            results["h3_rolling"] = h3_roll
            _write_ckpt(h3_ckpt, "h3", run_sig, {
                "h3_blocks_holdout": dirs["reference"] / "h3_calendar_blocks_holdout.csv",
                "h3_blocks_validation": dirs["reference"] / "h3_calendar_blocks_validation.csv",
                "h3_fluct": dirs["reference"] / "h3_fluctuation.csv",
                "h3_rolling": dirs["reference"] / "h3_rolling_series.csv",
            })
            completed_tasks.append("h3")

    # 6. Multi-Seed Option B
    if "multiseed" in active and cfg.get("multiseed", {}).get("enabled", True):
        ms_ckpt = ckpt_dir / "multiseed.done.json"
        meta_ms = None if force_rerun else _ckpt_is_valid(ms_ckpt, run_sig)
        if meta_ms is not None:
            outs = meta_ms["outputs"]
            results["multiseed_runs"] = pd.read_csv(outs["seed_runs"])
            results["multiseed_summary"] = pd.read_csv(outs["seed_summary"])
            results["ranking_sensitivity"] = pd.read_csv(outs["ranking_sensitivity"])
            results["seed_ensemble_strategy"] = pd.read_csv(outs["seed_ensemble_strategy"]) if "seed_ensemble_strategy" in outs else pd.DataFrame()
            for k in ("summary_h1_boot", "summary_h2_gw", "summary_h2_inter", "summary_h3_block", "summary_h3_fluct", "summary_dm"):
                if k in outs:
                    results[f"ms_{k}"] = pd.read_csv(outs[k])
            completed_tasks.append("multiseed")
            skipped_tasks.append("multiseed")
        else:
            ms_perf = compute_multiseed_performance(
                holdout_df=holdout_df,
                models=models,
                conventional_models=conv_models,
                neural_models=neur_models,
                horizons=horizons,
                seeds=seeds,
                reference_seed=ref_seed,
                include_ensemble_strategy=bool(cfg["multiseed"].get("include_seed_ensemble_strategy", True)),
            )
            ms_outs: Dict[str, Path] = {}
            for k, df_v in ms_perf.items():
                if not df_v.empty:
                    p_out = dirs["multiseed"] / f"{k}.csv"
                    atomic_write_csv(df_v, p_out)
                    ms_outs[k] = p_out
            results["multiseed_runs"] = ms_perf["seed_runs"]
            results["multiseed_summary"] = ms_perf["seed_summary"]
            results["ranking_sensitivity"] = ms_perf["ranking_sensitivity"]
            results["seed_ensemble_strategy"] = ms_perf["seed_ensemble_strategy"]

            # Seed-specific statistical tests across all seeds (skip if only 1 seed present in legacy partial test)
            if len(seeds) >= 2 and len(horizons) >= 2:
                ms_tests = run_multiseed_statistical_tests(
                    holdout_df=holdout_df,
                    cfg=cfg,
                    h1_indices_cache=h1_idx_cache,
                    fluct_indices_cache=fluct_idx_cache,
                )
                for k, df_v in ms_tests.items():
                    if not df_v.empty:
                        p_out = dirs["multiseed"] / f"{k}.csv"
                        atomic_write_csv(df_v, p_out)
                        ms_outs[k] = p_out
                for k in ("summary_h1_boot", "summary_h2_gw", "summary_h2_inter", "summary_h3_block", "summary_h3_fluct", "summary_dm"):
                    results[f"ms_{k}"] = ms_tests[k]
            _write_ckpt(ms_ckpt, "multiseed", run_sig, ms_outs)
            completed_tasks.append("multiseed")

    # 7. Feature-Group Ablation
    if "ablation" in active and abl_df is not None and not abl_df.empty:
        abl_ckpt = ckpt_dir / "ablation.done.json"
        meta_abl = None if force_rerun else _ckpt_is_valid(abl_ckpt, run_sig)
        if meta_abl is not None:
            results["ablation"] = pd.read_csv(meta_abl["outputs"]["ablation_results"])
            completed_tasks.append("ablation")
            skipped_tasks.append("ablation")
        else:
            exp_reg = ds.manifests.get("experiment_registry.csv")
            abl_res = evaluate_ablation(
                holdout_df=holdout_df,
                ablation_df=abl_df,
                models=cfg["ablation"]["models"],
                horizons=horizons,
                reference_seed=int(cfg["ablation"]["reference_seed"]),
                full_feature_set=cfg["ablation"]["full_feature_set"],
                experiment_registry=exp_reg if isinstance(exp_reg, pd.DataFrame) else None,
            )
            if not abl_res.empty:
                atomic_write_csv(abl_res, dirs["ablation"] / "ablation_results.csv")
            results["ablation"] = abl_res
            _write_ckpt(abl_ckpt, "ablation", run_sig, {"ablation_results": dirs["ablation"] / "ablation_results.csv"})
            completed_tasks.append("ablation")

    # 8. Alternative Benchmarks
    if "benchmarks" in active:
        bm_ckpt = ckpt_dir / "benchmarks.done.json"
        meta_bm = None if force_rerun else _ckpt_is_valid(bm_ckpt, run_sig)
        if meta_bm is not None:
            outs = meta_bm["outputs"]
            results["benchmarks_main"] = pd.read_csv(outs["benchmarks_main"])
            results["benchmarks_regimes"] = pd.read_csv(outs["benchmarks_regimes"]) if "benchmarks_regimes" in outs else pd.DataFrame()
            completed_tasks.append("benchmarks")
            skipped_tasks.append("benchmarks")
        else:
            bm_main, bm_reg = evaluate_alternative_benchmarks(
                holdout_ref_df=holdout_ref,
                benchmark_df=bm_df,
                models=models,
                horizons=horizons,
                horizon_days=h_days,
                regime_col=inf["h2_regimes"]["baseline_col"],
                alpha=alpha,
            )
            if not bm_main.empty:
                atomic_write_csv(bm_main, dirs["benchmarks"] / "alternative_benchmarks_dm.csv")
            if not bm_reg.empty:
                atomic_write_csv(bm_reg, dirs["benchmarks"] / "alternative_benchmarks_regimes.csv")
            results["benchmarks_main"] = bm_main
            results["benchmarks_regimes"] = bm_reg
            _write_ckpt(bm_ckpt, "benchmarks", run_sig, {
                "benchmarks_main": dirs["benchmarks"] / "alternative_benchmarks_dm.csv",
                "benchmarks_regimes": dirs["benchmarks"] / "alternative_benchmarks_regimes.csv",
            })
            completed_tasks.append("benchmarks")

    # 9. Non-Overlapping Origin Robustness
    if "non_overlapping" in active and cfg.get("non_overlapping", {}).get("enabled", True):
        no_ckpt = ckpt_dir / "non_overlapping.done.json"
        meta_no = None if force_rerun else _ckpt_is_valid(no_ckpt, run_sig)
        if meta_no is not None:
            outs = meta_no["outputs"]
            results["non_overlapping_offsets"] = pd.read_csv(outs["non_overlapping_offsets"])
            results["non_overlapping_summary"] = pd.read_csv(outs["non_overlapping_summary"])
            completed_tasks.append("non_overlapping")
            skipped_tasks.append("non_overlapping")
        else:
            no_off, no_sum = evaluate_non_overlapping(
                holdout_ref_df=holdout_ref,
                models=models,
                horizons=horizons,
                horizon_days=h_days,
                small_sample_threshold=int(cfg["non_overlapping"].get("small_sample_threshold", 25)),
            )
            if not no_off.empty:
                atomic_write_csv(no_off, dirs["robustness"] / "non_overlapping_offsets.csv")
            if not no_sum.empty:
                atomic_write_csv(no_sum, dirs["robustness"] / "non_overlapping_summary.csv")
            results["non_overlapping_offsets"] = no_off
            results["non_overlapping_summary"] = no_sum
            _write_ckpt(no_ckpt, "non_overlapping", run_sig, {
                "non_overlapping_offsets": dirs["robustness"] / "non_overlapping_offsets.csv",
                "non_overlapping_summary": dirs["robustness"] / "non_overlapping_summary.csv",
            })
            completed_tasks.append("non_overlapping")

    # 10. Publication Tables
    if "tables" in active and cfg.get("reporting", {}).get("generate_tables", True):
        train_audit = resolve_path(cfg["paths"]["training_audit_dir"]) if "training_audit_dir" in cfg["paths"] else None
        train_cfg_dir = resolve_path(cfg["paths"]["training_config_dir"]) if "training_config_dir" in cfg["paths"] else (
            resolve_path(cfg["paths"]["input_dir"]) / "configurations" if "input_dir" in cfg["paths"] else None
        )
        exported_tables = generate_all_tables(
            results, cfg, dirs["tables"], dirs["appendix"],
            training_audit_dir=train_audit, training_config_dir=train_cfg_dir,
        )
        results["exported_tables"] = exported_tables
        completed_tasks.append("tables")

    # 11. Publication Figures
    if "figures" in active and cfg.get("reporting", {}).get("generate_figures", True):
        exported_figs = generate_all_figures(results, holdout_ref, cfg, dirs["figures"])
        results["exported_figures"] = exported_figs
        completed_tasks.append("figures")

    # Dynamic Results Summary Markdown
    write_results_summary(results, cfg, dirs["manifests"] / "results_summary.md")

    elapsed = time.perf_counter() - t0
    git_commit = None
    try:
        import subprocess
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_commit = None

    manifest = {
        "pipeline_version": "evaluation_v3_3.0.0",
        "mode": cfg.get("mode"),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 3),
        "git_commit": git_commit,
        "config_path": cfg.get("_config_path"),
        "config_hash": cfg.get("_config_hash"),
        "input_format": ds.input_format,
        "schema_version": ds.schema_version,
        "source_files": ds.source_files,
        "source_checksums": ds.source_checksums,
        "completed_tasks": completed_tasks,
        "skipped_resumed_tasks": skipped_tasks,
        "models_evaluated": models,
        "horizons_evaluated": horizons,
        "seeds_evaluated": seeds,
        "n_holdout_rows": int(len(holdout_df)),
        "pvalue_convention": inf.get("pvalue_convention"),
        "bootstrap_seeds": {
            "h1_bootstrap_seed": inf["h1_bootstrap"]["seed"],
            "h3_fluctuation_seed": inf["h3_fluctuation"]["seed"],
        },
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "os": platform.platform(),
        },
    }
    atomic_write_json(dirs["manifests"] / "evaluation_manifest.json", manifest)
    results["manifest"] = manifest
    return results


def compare_with_legacy_v2(
    results: Dict[str, Any],
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Quantitatively compare legacy reproduction outputs against reference V2 manuscript tables."""
    ref_dir = resolve_path(cfg["paths"]["legacy_reference_tables_dir"])
    out_dir = resolve_path(cfg["paths"]["output_dir"]) / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    checks: List[Dict[str, Any]] = []

    def _rec(name: str, expected: float, observed: float, note: str) -> None:
        abs_diff = abs(observed - expected) if (np.isfinite(observed) and np.isfinite(expected)) else float("nan")
        rel_diff = abs_diff / abs(expected) if (np.isfinite(abs_diff) and abs(expected) > 1e-12) else float("nan")
        checks.append({
            "check": name,
            "legacy_expected": expected,
            "v3_reproduced": observed,
            "abs_diff": abs_diff,
            "rel_diff": rel_diff,
            "note": note,
        })

    # 1. TSMixer 120D reference OOS R2 (%)
    ref_acc = results.get("reference_accuracy")
    if isinstance(ref_acc, pd.DataFrame) and not ref_acc.empty:
        sub = ref_acc[(ref_acc["model"] == "TSMixer") & (ref_acc["horizon"] == "120D")]
        if not sub.empty:
            _rec("TSMixer_120D_ref_OOS_R2_pct", 14.13, float(sub["oos_r2"].iloc[0] * 100.0), "Manuscript Table 4 Panel A (~+14.13%)")

    # 2. TSMixer 120D multi-seed mean (%) & positive count
    ms_sum = results.get("multiseed_summary")
    if isinstance(ms_sum, pd.DataFrame) and not ms_sum.empty:
        sub = ms_sum[(ms_sum["model"] == "TSMixer") & (ms_sum["horizon"] == "120D")]
        if not sub.empty:
            _rec("TSMixer_120D_multiseed_mean_OOS_R2_pct", -20.84, float(sub["mean_oos_r2"].iloc[0] * 100.0), "Manuscript Table 4 Panel B (~-20.84%)")
            _rec("TSMixer_120D_multiseed_positive_count", 1.0, float(sub["positive_run_count"].iloc[0]), "Manuscript 1/10 positive runs")

    # 3. Reference LSTM H1 bootstrap adjusted p-value at b=60
    h1_boot = results.get("h1_boot")
    if isinstance(h1_boot, pd.DataFrame) and not h1_boot.empty:
        sub = h1_boot[(h1_boot["model"] == "LSTM") & (h1_boot["block_length"] == 60)]
        if not sub.empty:
            _rec("LSTM_H1_boot_b60_holm_p", 0.0320, float(sub["holm_p"].iloc[0]), "Manuscript Table 6 (~0.0320 at b=60)")

    # 4. Reference baseline GW-CPA Holm rejections
    h2_gw = results.get("h2_gw")
    if isinstance(h2_gw, pd.DataFrame) and not h2_gw.empty:
        sub = h2_gw[(h2_gw["regime_col"] == "regime_20_33_67") & (h2_gw["bandwidth_spec"] == "L20")]
        _rec("GW_CPA_baseline_holm_rejections", 11.0, float(sub["holm_reject"].sum()), "Manuscript Table 7 baseline (11 rejections)")

    # 5. Reference baseline interaction rejection (TCN)
    h2_inter = results.get("h2_inter")
    if isinstance(h2_inter, pd.DataFrame) and not h2_inter.empty:
        sub = h2_inter[(h2_inter["regime_col"] == "regime_20_33_67") & (h2_inter["bandwidth"] == 20)]
        tcn_rej = float(sub[sub["model"] == "TCN"]["holm_reject"].sum())
        tot_rej = float(sub["holm_reject"].sum())
        _rec("H2_interaction_baseline_TCN_reject", 1.0, tcn_rej, "Manuscript Table 8 baseline (TCN rejects)")
        _rec("H2_interaction_baseline_total_rejections", 1.0, tot_rej, "Manuscript Table 8 baseline total")

    # 6. Reference holdout calendar-block rejections at L=20
    h3_blk = results.get("h3_blocks_holdout")
    if isinstance(h3_blk, pd.DataFrame) and not h3_blk.empty:
        sub = h3_blk[h3_blk["bandwidth"] == 20]
        _rec("H3_calendar_block_holdout_L20_rejections", 5.0, float(sub["holm_reject"].sum()), "Manuscript Table 10 holdout L=20 (5 rejections)")

    # 7. Reference rolling fluctuation rejections at baseline (B=500, b=60)
    h3_fl = results.get("h3_fluct")
    if isinstance(h3_fl, pd.DataFrame) and not h3_fl.empty:
        sub = h3_fl[(h3_fl["n_boot"] == 500) & (h3_fl["block_length"] == 60)]
        _rec("H3_fluctuation_baseline_B500_b60_rejections", 3.0, float(sub["holm_reject"].sum()), "Manuscript Table 11 baseline (3 rejections)")

    # Also compare directly against V2 reference holdout.csv max OOS R2 diff across all 40 pairs
    ref_holdout_csv = ref_dir / "holdout.csv"
    if ref_holdout_csv.exists() and isinstance(ref_acc, pd.DataFrame) and not ref_acc.empty:
        v2_h = pd.read_csv(ref_holdout_csv)
        if {"Model", "Horizon", "OOS_R2"}.issubset(v2_h.columns):
            m_cmp = ref_acc.merge(v2_h[["Model", "Horizon", "OOS_R2"]], left_on=["model", "horizon"], right_on=["Model", "Horizon"], how="inner")
            max_diff = float(np.max(np.abs(m_cmp["oos_r2"] - m_cmp["OOS_R2"])))
            _rec("All_40_pairs_max_abs_OOS_R2_diff_vs_V2_holdout_csv", 0.0, max_diff, f"Exact float comparison across {len(m_cmp)} model-horizon pairs")

    df_cmp = pd.DataFrame(checks)
    atomic_write_csv(df_cmp, out_dir / "legacy_v2_regression_comparison.csv")
    return df_cmp

