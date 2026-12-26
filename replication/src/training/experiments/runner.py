"""
Main Experiment Orchestrator for Training Pipeline V3.
Supports:
- audit
- dry-run
- run (full or filtered by --stage, --models, --horizons, --seeds, --rerun-failed)
- export
- validate-artifacts
Strictly independent of Statistical Evaluation Pipeline.
"""

from __future__ import annotations

import datetime
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..benchmarks.baselines import compute_all_benchmarks_for_split
from ..data.calendar import compute_target_end_dates
from ..data.dataset import get_feature_subsets, load_verified_dataset
from ..data.regimes import build_forecast_calendar_metadata
from ..data.splits import (
    get_holdout_split,
    get_outer_splits,
    prepare_sequence_split,
    prepare_tabular_split,
)
from ..models.arima_model import run_arima_fit_and_predict
from ..models.ridge_model import tune_and_fit_ridge
from ..models.svr_model import tune_and_fit_svr
from ..models.xgboost_model import tune_and_fit_xgboost
from ..training.neural_trainer import train_and_predict_neural
from ..tuning.optuna_tuner import tune_neural_model
from ..utils.config_loader import ensure_output_dirs, resolve_path
from ..utils.io_atomic import (
    read_json,
    save_torch_atomic,
    sha256_file,
    write_csv_atomic,
    write_json_atomic,
    write_parquet_atomic,
    write_yaml_atomic,
)
from ..utils.logging_utils import ProgressTracker, setup_logger
from ..utils.reproducibility import capture_environment_metadata, resolve_device
from ..validation.artifact_validator import validate_exported_artifacts
from ..validation.leakage_audit import run_full_data_and_leakage_audit
from .job_manager import compute_dry_run_plan, is_job_valid_complete, record_job_failure
from .prediction_store import (
    export_prediction_table,
    export_schema_and_registries,
    format_prediction_frame,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _model_seed_for_store(model: str, cfg: dict[str, Any], seed: int | None) -> int | None:
    if model in ("ARIMA", "SVR"):
        return None
    if model == "Ridge":
        return int(cfg["models"]["Ridge"].get("random_state", 42))
    if model == "XGBoost":
        return int(cfg["models"]["XGBoost"].get("random_state", 42))
    return int(seed) if seed is not None else int(cfg["protocol"]["reference_seed"])


def _run_or_load_job(
    *,
    job_id: str,
    job_dir: Path,
    cfg: dict[str, Any],
    dataset_hash: str,
    rerun_failed: bool,
    force_rerun: bool,
    fn,
    logger,
    compatible_resume_hash: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, bool]:
    """Execute job from scratch unless a verified, hash-matching completed artifact exists."""
    config_hash = cfg["_meta"]["config_hash"]
    job_dir.mkdir(parents=True, exist_ok=True)

    if not force_rerun and cfg.get("allow_resume_completed_jobs", True):
        existing = is_job_valid_complete(job_dir, config_hash, dataset_hash, require_predictions=True)
        if existing is not None:
            preds_df = pd.read_parquet(job_dir / "predictions.parquet")
            logger.info("SKIP (verified complete): %s", job_id)
            return existing, preds_df, True
        if compatible_resume_hash and not (job_dir / "failed.json").exists():
            existing = is_job_valid_complete(job_dir, compatible_resume_hash, dataset_hash)
            if existing is not None:
                preds_df = pd.read_parquet(job_dir / "predictions.parquet")
                logger.info("SKIP (verified transferred fit): %s", job_id)
                return existing, preds_df, True

    if rerun_failed and not (job_dir / "failed.json").is_file() and (job_dir / "done.json").is_file():
        existing = is_job_valid_complete(job_dir, config_hash, dataset_hash, require_predictions=True)
        if existing is not None:
            preds_df = pd.read_parquet(job_dir / "predictions.parquet")
            return existing, preds_df, True

    t0 = time.monotonic()
    try:
        meta, preds_df = fn()
        pred_path = job_dir / "predictions.parquet"
        write_parquet_atomic(pred_path, preds_df)
        elapsed = float(time.monotonic() - t0)
        done_meta = {
            **meta,
            "job_id": job_id,
            "status": "completed",
            "config_hash": config_hash,
            "dataset_hash": dataset_hash,
            "elapsed_sec": elapsed,
            "completed_at_utc": _utc_now(),
            "n_predictions": int(len(preds_df)),
            "prediction_sha256": sha256_file(pred_path),
        }
        write_json_atomic(job_dir / "done.json", done_meta)
        failed_marker = job_dir / "failed.json"
        if failed_marker.exists():
            failed_marker.unlink()
        logger.info("DONE %s in %.2fs (n=%d)", job_id, elapsed, len(preds_df))
        return done_meta, preds_df, False
    except Exception as exc:
        tb_text = traceback.format_exc()
        logger.error("FAILED %s: %s", job_id, exc)
        record_job_failure(job_dir, job_id, config_hash, dataset_hash, exc, tb_text)
        raise


def execute_pipeline(
    cfg: dict[str, Any],
    *,
    stages: list[str] | None = None,
    models_filter: list[str] | None = None,
    horizons_filter: list[str] | None = None,
    seeds_filter: list[int] | None = None,
    rerun_failed: bool = False,
    force_rerun: bool = False,
    continue_on_error: bool = False,
    compatible_resume_hash: str | None = None,
) -> dict[str, Any]:
    """Run selected stages of Training Pipeline V3."""
    root = Path(cfg["_meta"]["repo_root"])
    dirs = ensure_output_dirs(cfg, root)
    logger = setup_logger("training_v3", dirs["logs"] / f"{cfg['run_id']}.log")
    started_at = _utc_now()

    # Freeze exact production/smoke config snapshot
    frozen_cfg = {k: v for k, v in cfg.items() if k != "_meta"}
    write_yaml_atomic(dirs["configurations"] / "frozen_config.yaml", frozen_cfg)

    active_stages = stages or ["audit", "validation", "holdout", "ablation", "benchmarks", "export", "validate"]
    logger.info("Starting Training Pipeline V3 | run_id=%s mode=%s stages=%s", cfg["run_id"], cfg["mode"], active_stages)

    # Load dataset, trading calendar, and regimes
    df, trading_days, checksums = load_verified_dataset(cfg)
    dataset_hash = checksums["processed_dataset_sha256"]
    cal_df = build_forecast_calendar_metadata(df, cfg)
    env_meta = capture_environment_metadata(root)
    device = resolve_device(cfg["protocol"].get("device", "auto"))

    daily_path = resolve_path(cfg["paths"]["daily_returns"], root)
    daily_df = pd.read_csv(daily_path, parse_dates=["Date"], float_precision="round_trip")
    daily_returns = daily_df.sort_values("Date").set_index("Date")["Return_1D"]

    # Stage 1: Audit
    if "audit" in active_stages:
        logger.info("=== Stage: Data Integrity & Leakage Audit ===")
        run_full_data_and_leakage_audit(cfg)

    all_models = list(cfg["models"]["conventional"]) + list(cfg["models"]["neural"])
    selected_models = [m for m in all_models if (models_filter is None or m in models_filter)]
    selected_horizons = [h for h in cfg["data"]["horizons"] if (horizons_filter is None or h in horizons_filter)]
    selected_seeds = [int(s) for s in cfg["protocol"]["multiseed_seeds"] if (seeds_filter is None or int(s) in seeds_filter)]

    smoke_dev_only = bool(cfg["data"].get("smoke_dev_only", False))
    smoke_max_train = int(cfg["data"].get("smoke_max_train_rows", 600))
    smoke_eval_rows = int(cfg["data"].get("smoke_eval_rows", 40))
    folds = list(cfg["protocol"].get("smoke_folds", [1, 2, 3, 4, 5]))
    feature_cols = list(cfg["data"]["features"])
    ref_seed = int(cfg["protocol"]["reference_seed"])

    outer_splits = get_outer_splits(
        df, folds=folds, smoke_dev_only=smoke_dev_only,
        smoke_max_train_rows=smoke_max_train, smoke_eval_rows=smoke_eval_rows,
    )
    hold_train_df, hold_eval_df = get_holdout_split(
        df, smoke_dev_only=smoke_dev_only,
        smoke_max_train_rows=smoke_max_train, smoke_eval_rows=smoke_eval_rows,
    )

    # Collectors for audit CSVs and manifests
    selected_params_store: dict[tuple[str, str], dict[str, Any]] = {}
    selected_params_file = dirs["configurations"] / "selected_hyperparameters.json"
    if selected_params_file.is_file():
        saved_sel = read_json(selected_params_file)
        for k_str, v in saved_sel.items():
            m_k, h_k = k_str.split("__", 1)
            selected_params_store[(m_k, h_k)] = v

    xgb_diag_rows: list[dict[str, Any]] = []
    sample_size_rows: list[dict[str, Any]] = []
    convergence_rows: list[dict[str, Any]] = []
    budget_rows: list[dict[str, Any]] = []
    experiment_rows: list[dict[str, Any]] = []
    job_rows: list[dict[str, Any]] = []

    val_pred_frames: list[pd.DataFrame] = []
    hold_pred_frames: list[pd.DataFrame] = []
    ablation_pred_frames: list[pd.DataFrame] = []
    benchmark_frames: list[pd.DataFrame] = []

    # ------------------------------------------------------------------
    # Stage 2: Outer Walk-Forward Validation + Per-Fold Tuning
    # ------------------------------------------------------------------
    if "validation" in active_stages:
        logger.info("=== Stage: Walk-Forward Validation & Tuning ===")
        tracker = ProgressTracker(len(selected_models) * len(selected_horizons) * len(outer_splits))
        for model in selected_models:
            for h_label in selected_horizons:
                h_step = int(cfg["data"]["horizon_steps"][h_label])
                for fold, tr_df, ev_df in outer_splits:
                    job_id = f"val_{model}_{h_label}_f{fold}"
                    job_dir = dirs["validation"] / job_id

                    def _run_val_job(
                        _model=model, _h_label=h_label, _h_step=h_step,
                        _fold=fold, _tr_df=tr_df, _ev_df=ev_df, _job_id=job_id,
                    ):
                        t_ends = compute_target_end_dates(_ev_df["Date"], _h_step, trading_days)
                        extra_meta: dict[str, Any] = {
                            "experiment_type": "validation",
                            "model": _model,
                            "horizon": _h_label,
                            "fold": _fold,
                            "feature_set": "Full_Model",
                        }
                        if _model == "ARIMA":
                            tab = prepare_tabular_split(
                                _tr_df, _ev_df, _h_label, _h_step, feature_cols, trading_days,
                                scale=False, boundary_name=_job_id,
                            )
                            combined_y = np.concatenate([
                                _tr_df[f"Target_{_h_step}"].to_numpy(dtype=np.float64),
                                _ev_df[f"Target_{_h_step}"].to_numpy(dtype=np.float64),
                            ])
                            eval_idx = np.arange(len(_tr_df), len(_tr_df) + len(_ev_df), dtype=int)
                            preds, info = run_arima_fit_and_predict(
                                combined_y,
                                train_end_exclusive=len(tab.y_train),
                                eval_indices=eval_idx,
                                horizon_steps=_h_step,
                                candidate_orders=cfg["models"]["ARIMA"]["candidate_orders"],
                            )
                            extra_meta["best_params"] = info["best_params"]
                            extra_meta["sample_audit"] = tab.sample_audit
                            extra_meta["arima_info"] = info
                            y_true, y_hm = tab.y_eval, tab.y_hm
                            eval_dates = tab.eval_dates
                        elif _model == "Ridge":
                            tab = prepare_tabular_split(
                                _tr_df, _ev_df, _h_label, _h_step, feature_cols, trading_days,
                                scale=False, boundary_name=_job_id,
                            )
                            preds, info = tune_and_fit_ridge(
                                tab.X_train, tab.y_train, tab.train_dates, tab.X_eval,
                                _h_step, trading_days,
                                alphas=cfg["models"]["Ridge"]["alpha"],
                                n_inner_splits=int(cfg["protocol"]["inner_cv_splits"]),
                                random_state=int(cfg["models"]["Ridge"]["random_state"]),
                            )
                            write_json_atomic(dirs["tuning"] / f"{_job_id}_candidates.json", info["candidates"])
                            extra_meta["best_params"] = info["best_params"]
                            extra_meta["sample_audit"] = tab.sample_audit
                            y_true, y_hm, eval_dates = tab.y_eval, tab.y_hm, tab.eval_dates
                        elif _model == "SVR":
                            tab = prepare_tabular_split(
                                _tr_df, _ev_df, _h_label, _h_step, feature_cols, trading_days,
                                scale=False, boundary_name=_job_id,
                            )
                            s_cfg = cfg["models"]["SVR"]
                            preds, info = tune_and_fit_svr(
                                tab.X_train, tab.y_train, tab.train_dates, tab.X_eval,
                                _h_step, trading_days,
                                param_grid={
                                    "kernel": [s_cfg["kernel"]],
                                    "C": s_cfg["C"],
                                    "gamma": s_cfg["gamma"],
                                    "epsilon": s_cfg["epsilon"],
                                },
                                n_inner_splits=int(cfg["protocol"]["inner_cv_splits"]),
                                cache_size_mb=int(s_cfg["cache_size_mb"]),
                            )
                            write_json_atomic(dirs["tuning"] / f"{_job_id}_candidates.json", info["candidates"])
                            extra_meta["best_params"] = info["best_params"]
                            extra_meta["sample_audit"] = tab.sample_audit
                            y_true, y_hm, eval_dates = tab.y_eval, tab.y_hm, tab.eval_dates
                        elif _model == "XGBoost":
                            tab = prepare_tabular_split(
                                _tr_df, _ev_df, _h_label, _h_step, feature_cols, trading_days,
                                scale=False, boundary_name=_job_id,
                            )
                            preds, info = tune_and_fit_xgboost(
                                tab.X_train, tab.y_train, tab.train_dates, tab.X_eval, tab.y_eval,
                                _h_step, trading_days,
                                xgb_cfg=cfg["models"]["XGBoost"],
                                internal_val_ratio=float(cfg["protocol"]["internal_val_ratio"]),
                                sampler_seed=int(cfg["protocol"]["optuna_sampler_seed"]),
                            )
                            write_json_atomic(dirs["tuning"] / f"{_job_id}_trials.json", info["trials"])
                            extra_meta["best_params"] = info["best_params"]
                            extra_meta["sample_audit"] = tab.sample_audit
                            extra_meta["xgb_diagnostics"] = {"job_id": _job_id, "stage": "validation", "horizon": _h_label, "fold": _fold, **info["tree_diagnostics"]}
                            y_true, y_hm, eval_dates = tab.y_eval, tab.y_hm, tab.eval_dates
                        else:
                            # Standardized Neural Models (LSTM, Transformer, TCN, TSMixer)
                            seq = prepare_sequence_split(
                                _tr_df, _ev_df, _h_label, _h_step, feature_cols, trading_days,
                                internal_val_ratio=float(cfg["protocol"]["internal_val_ratio"]),
                                boundary_name=_job_id,
                            )
                            _allow_sub_resume = (
                                (not force_rerun)
                                and bool(cfg.get("allow_resume_completed_jobs", True))
                                and not ((dirs["validation"] / _job_id / "failed.json").is_file())
                            )
                            _ctx_hash = f"{cfg['_meta']['config_hash']}__{dataset_hash}"
                            if not _allow_sub_resume:
                                (dirs["tuning"] / f"{_job_id}_trials.partial.json").unlink(missing_ok=True)
                                (dirs["tuning"] / f"{_job_id}_active_trial_epoch.pt").unlink(missing_ok=True)
                                (dirs["tuning"] / f"{_job_id}_refit_epoch.pt").unlink(missing_ok=True)
                            tune_res = tune_neural_model(
                                _model,
                                seq,
                                cfg,
                                device,
                                resume_dir=dirs["tuning"] if _allow_sub_resume else None,
                                job_id=_job_id,
                                context_hash=_ctx_hash,
                                logger=logger,
                            )
                            write_json_atomic(dirs["tuning"] / f"{_job_id}_trials.json", tune_res)
                            fit_res = train_and_predict_neural(
                                model_name=_model,
                                split=seq,
                                params=tune_res["best_params"],
                                model_cfg=cfg["models"][_model],
                                common_cfg=cfg["models"]["neural_common"],
                                seed=ref_seed,
                                device=device,
                                deterministic_torch=bool(cfg["protocol"].get("deterministic_torch", True)),
                                predict_eval=True,
                                resume_checkpoint_path=(dirs["tuning"] / f"{_job_id}_refit_epoch.pt") if _allow_sub_resume else None,
                                resume_context_hash=f"{_ctx_hash}__{_job_id}__refit",
                                logger=logger,
                                progress_label=f"{_job_id}[refit]",
                            )
                            write_json_atomic(dirs["histories"] / f"{_job_id}_history.json", fit_res["history"])
                            preds = fit_res["predictions"]
                            extra_meta["best_params"] = tune_res["best_params"]
                            extra_meta["tuning_summary"] = {
                                "n_trials_completed": tune_res["n_trials_completed"],
                                "n_trials_pruned": tune_res["n_trials_pruned"],
                                "best_trial_number": tune_res["best_trial_number"],
                                "enqueued_prior": tune_res["enqueued_prior"],
                            }
                            extra_meta["sample_audit"] = fit_res["sample_audit"]
                            extra_meta["convergence"] = {"job_id": _job_id, "stage": "validation", "horizon": _h_label, "fold": _fold, **fit_res["convergence"]}
                            y_true, y_hm, eval_dates = seq.y_eval, seq.y_hm, seq.eval_dates

                        p_frame = format_prediction_frame(
                            run_id=cfg["run_id"],
                            experiment_id=_job_id,
                            experiment_type="validation",
                            model=_model,
                            horizon=_h_label,
                            seed=_model_seed_for_store(_model, cfg, ref_seed),
                            fold=_fold,
                            eval_dates=eval_dates,
                            target_end_dates=t_ends,
                            y_true=y_true,
                            y_pred=preds,
                            y_hm=y_hm,
                            cal_df=cal_df,
                            feature_set="Full_Model",
                            is_reference=True,
                            config_hash=cfg["_meta"]["config_hash"],
                            dataset_hash=dataset_hash,
                        )
                        return extra_meta, p_frame

                    try:
                        meta, p_df, skipped = _run_or_load_job(
                            job_id=job_id, job_dir=job_dir, cfg=cfg, dataset_hash=dataset_hash,
                            rerun_failed=rerun_failed, force_rerun=force_rerun,
                            fn=_run_val_job, logger=logger, compatible_resume_hash=compatible_resume_hash,
                        )
                        val_pred_frames.append(p_df)
                        tracker.record_done(meta.get("elapsed_sec"), skipped=skipped)
                        if not skipped:
                            logger.info("STAGE validation | %s", tracker.format_status())
                        if fold == 5:
                            selected_params_store[(model, h_label)] = meta["best_params"]
                            write_json_atomic(
                                selected_params_file,
                                {f"{m}__{h}": p for (m, h), p in selected_params_store.items()},
                            )
                        if "sample_audit" in meta:
                            sample_size_rows.append({"job_id": job_id, "model": model, **meta["sample_audit"]})
                        if "xgb_diagnostics" in meta:
                            xgb_diag_rows.append(meta["xgb_diagnostics"])
                        if "convergence" in meta:
                            convergence_rows.append(meta["convergence"])
                        if "tuning_summary" in meta:
                            budget_rows.append({"job_id": job_id, "model": model, "horizon": h_label, "fold": fold, **meta["tuning_summary"]})
                        job_rows.append({"job_id": job_id, "stage": "validation", "status": "completed", "elapsed_sec": meta.get("elapsed_sec")})
                        experiment_rows.append({"experiment_id": job_id, "experiment_type": "validation", "model": model, "horizon": h_label, "fold": fold, "seed": _model_seed_for_store(model, cfg, ref_seed), "feature_set": "Full_Model", "status": "completed"})
                    except Exception as exc:
                        tracker.record_failed()
                        job_rows.append({"job_id": job_id, "stage": "validation", "status": "failed", "error": str(exc)})
                        if not continue_on_error:
                            raise
        logger.info("Validation %s", tracker.format_status())

    # ------------------------------------------------------------------
    # Stage 3: Final Holdout & Multi-Seed (10 seeds for neural, 1 fit for conventional)
    # ------------------------------------------------------------------
    if "holdout" in active_stages:
        logger.info("=== Stage: Holdout & Multi-Seed Evaluation ===")
        hold_jobs_total = sum(
            len(selected_seeds) if m in cfg["models"]["neural"] else 1
            for m in selected_models
        ) * len(selected_horizons)
        tracker = ProgressTracker(hold_jobs_total)

        for model in selected_models:
            is_neural = model in cfg["models"]["neural"]
            run_seeds = selected_seeds if is_neural else [ref_seed]

            for h_label in selected_horizons:
                h_step = int(cfg["data"]["horizon_steps"][h_label])
                if (model, h_label) not in selected_params_store:
                    raise RuntimeError(
                        f"Missing Fold 5 selected hyperparameters for ({model}, {h_label}). "
                        f"Run validation stage first."
                    )
                chosen_params = selected_params_store[(model, h_label)]

                for s in run_seeds:
                    store_seed = _model_seed_for_store(model, cfg, s)
                    is_ref = (not is_neural) or (int(s) == ref_seed)
                    job_id = (
                        f"holdout_{model}_{h_label}_s{s}"
                        if is_neural
                        else f"holdout_{model}_{h_label}"
                    )
                    job_dir = (dirs["multiseed"] if (is_neural and not is_ref) else dirs["holdout"]) / job_id

                    def _run_hold_job(
                        _model=model, _h_label=h_label, _h_step=h_step,
                        _s=s, _store_seed=store_seed, _is_ref=is_ref,
                        _job_id=job_id, _params=chosen_params,
                    ):
                        t_ends = compute_target_end_dates(hold_eval_df["Date"], _h_step, trading_days)
                        extra_meta: dict[str, Any] = {
                            "experiment_type": "holdout",
                            "model": _model,
                            "horizon": _h_label,
                            "fold": 0,
                            "seed": _store_seed,
                            "is_reference": _is_ref,
                            "feature_set": "Full_Model",
                            "selected_params": _params,
                        }
                        if _model == "ARIMA":
                            tab = prepare_tabular_split(
                                hold_train_df, hold_eval_df, _h_label, _h_step, feature_cols, trading_days,
                                scale=False, boundary_name=_job_id,
                            )
                            combined_y = np.concatenate([
                                hold_train_df[f"Target_{_h_step}"].to_numpy(dtype=np.float64),
                                hold_eval_df[f"Target_{_h_step}"].to_numpy(dtype=np.float64),
                            ])
                            eval_idx = np.arange(len(hold_train_df), len(hold_train_df) + len(hold_eval_df), dtype=int)
                            preds, info = run_arima_fit_and_predict(
                                combined_y,
                                train_end_exclusive=len(tab.y_train),
                                eval_indices=eval_idx,
                                horizon_steps=_h_step,
                                candidate_orders=cfg["models"]["ARIMA"]["candidate_orders"],
                                fixed_order=tuple(_params["order"]),
                            )
                            extra_meta["sample_audit"] = tab.sample_audit
                            extra_meta["arima_info"] = info
                            y_true, y_hm, eval_dates = tab.y_eval, tab.y_hm, tab.eval_dates
                        elif _model == "Ridge":
                            tab = prepare_tabular_split(
                                hold_train_df, hold_eval_df, _h_label, _h_step, feature_cols, trading_days,
                                scale=False, boundary_name=_job_id,
                            )
                            preds, info = tune_and_fit_ridge(
                                tab.X_train, tab.y_train, tab.train_dates, tab.X_eval,
                                _h_step, trading_days,
                                alphas=cfg["models"]["Ridge"]["alpha"],
                                random_state=int(cfg["models"]["Ridge"]["random_state"]),
                                fixed_params=_params,
                            )
                            extra_meta["sample_audit"] = tab.sample_audit
                            y_true, y_hm, eval_dates = tab.y_eval, tab.y_hm, tab.eval_dates
                        elif _model == "SVR":
                            tab = prepare_tabular_split(
                                hold_train_df, hold_eval_df, _h_label, _h_step, feature_cols, trading_days,
                                scale=False, boundary_name=_job_id,
                            )
                            preds, info = tune_and_fit_svr(
                                tab.X_train, tab.y_train, tab.train_dates, tab.X_eval,
                                _h_step, trading_days,
                                param_grid={},
                                cache_size_mb=int(cfg["models"]["SVR"]["cache_size_mb"]),
                                fixed_params=_params,
                            )
                            extra_meta["sample_audit"] = tab.sample_audit
                            y_true, y_hm, eval_dates = tab.y_eval, tab.y_hm, tab.eval_dates
                        elif _model == "XGBoost":
                            tab = prepare_tabular_split(
                                hold_train_df, hold_eval_df, _h_label, _h_step, feature_cols, trading_days,
                                scale=False, boundary_name=_job_id,
                            )
                            preds, info = tune_and_fit_xgboost(
                                tab.X_train, tab.y_train, tab.train_dates, tab.X_eval, tab.y_eval,
                                _h_step, trading_days,
                                xgb_cfg=cfg["models"]["XGBoost"],
                                fixed_params=_params,
                            )
                            extra_meta["sample_audit"] = tab.sample_audit
                            extra_meta["xgb_diagnostics"] = {"job_id": _job_id, "stage": "holdout", "horizon": _h_label, "fold": 0, **info["tree_diagnostics"]}
                            y_true, y_hm, eval_dates = tab.y_eval, tab.y_hm, tab.eval_dates
                        else:
                            seq = prepare_sequence_split(
                                hold_train_df, hold_eval_df, _h_label, _h_step, feature_cols, trading_days,
                                internal_val_ratio=float(cfg["protocol"]["internal_val_ratio"]),
                                boundary_name=_job_id,
                            )
                            _hold_job_dir = (dirs["multiseed"] if not _is_ref else dirs["holdout"]) / _job_id
                            _allow_sub_resume = (
                                (not force_rerun)
                                and bool(cfg.get("allow_resume_completed_jobs", True))
                                and not ((_hold_job_dir / "failed.json").is_file())
                            )
                            _epoch_ckpt = _hold_job_dir / "epoch_resume.pt"
                            if not _allow_sub_resume:
                                _epoch_ckpt.unlink(missing_ok=True)
                            fit_res = train_and_predict_neural(
                                model_name=_model,
                                split=seq,
                                params=_params,
                                model_cfg=cfg["models"][_model],
                                common_cfg=cfg["models"]["neural_common"],
                                seed=int(_s),
                                device=device,
                                deterministic_torch=bool(cfg["protocol"].get("deterministic_torch", True)),
                                predict_eval=True,
                                resume_checkpoint_path=_epoch_ckpt if _allow_sub_resume else None,
                                resume_context_hash=f"{cfg['_meta']['config_hash']}__{dataset_hash}__{_job_id}",
                                logger=logger,
                                progress_label=_job_id,
                            )
                            save_torch_atomic(
                                dirs["checkpoints"] / f"{_job_id}_best.pt",
                                {
                                    "weights": fit_res["best_weights"],
                                    "params": _params,
                                    "model": _model,
                                    "horizon": _h_label,
                                    "seed": int(_s),
                                    "best_epoch": fit_res["best_epoch"],
                                    "best_val_mse": fit_res["best_val_mse"],
                                    "seed_record": fit_res["seed_record"],
                                },
                            )
                            write_json_atomic(dirs["histories"] / f"{_job_id}_history.json", fit_res["history"])
                            preds = fit_res["predictions"]
                            extra_meta["sample_audit"] = fit_res["sample_audit"]
                            extra_meta["convergence"] = {"job_id": _job_id, "stage": "holdout", "horizon": _h_label, "fold": 0, **fit_res["convergence"]}
                            y_true, y_hm, eval_dates = seq.y_eval, seq.y_hm, seq.eval_dates

                        p_frame = format_prediction_frame(
                            run_id=cfg["run_id"],
                            experiment_id=_job_id,
                            experiment_type="holdout",
                            model=_model,
                            horizon=_h_label,
                            seed=_store_seed,
                            fold=0,
                            eval_dates=eval_dates,
                            target_end_dates=t_ends,
                            y_true=y_true,
                            y_pred=preds,
                            y_hm=y_hm,
                            cal_df=cal_df,
                            feature_set="Full_Model",
                            is_reference=_is_ref,
                            config_hash=cfg["_meta"]["config_hash"],
                            dataset_hash=dataset_hash,
                        )
                        return extra_meta, p_frame

                    try:
                        meta, p_df, skipped = _run_or_load_job(
                            job_id=job_id, job_dir=job_dir, cfg=cfg, dataset_hash=dataset_hash,
                            rerun_failed=rerun_failed, force_rerun=force_rerun,
                            fn=_run_hold_job, logger=logger, compatible_resume_hash=compatible_resume_hash,
                        )
                        hold_pred_frames.append(p_df)
                        tracker.record_done(meta.get("elapsed_sec"), skipped=skipped)
                        if not skipped:
                            logger.info("STAGE holdout | %s", tracker.format_status())
                        if "sample_audit" in meta:
                            sample_size_rows.append({"job_id": job_id, "model": model, **meta["sample_audit"]})
                        if "xgb_diagnostics" in meta:
                            xgb_diag_rows.append(meta["xgb_diagnostics"])
                        if "convergence" in meta:
                            convergence_rows.append(meta["convergence"])
                        job_rows.append({"job_id": job_id, "stage": "holdout", "status": "completed", "elapsed_sec": meta.get("elapsed_sec")})
                        experiment_rows.append({"experiment_id": job_id, "experiment_type": "holdout", "model": model, "horizon": h_label, "fold": 0, "seed": store_seed, "feature_set": "Full_Model", "status": "completed"})
                    except Exception as exc:
                        tracker.record_failed()
                        job_rows.append({"job_id": job_id, "stage": "holdout", "status": "failed", "error": str(exc)})
                        if not continue_on_error:
                            raise
        logger.info("Holdout/Multi-seed %s", tracker.format_status())

    # ------------------------------------------------------------------
    # Stage 4: Feature-Group Ablation (Ridge, XGBoost, LSTM; 6 single + 2 joint)
    # ------------------------------------------------------------------
    if "ablation" in active_stages:
        logger.info("=== Stage: Feature-Group Ablation ===")
        subsets = get_feature_subsets(cfg)
        ablation_variants = {k: v for k, v in subsets.items() if k != "Full_Model"}
        ablation_models = [m for m in cfg["ablation"]["models"] if (models_filter is None or m in models_filter)]
        lstm_ab_seeds = [int(s) for s in cfg["ablation"].get("lstm_seeds", [ref_seed])]

        for model in ablation_models:
            run_seeds = lstm_ab_seeds if model == "LSTM" else [ref_seed]
            for h_label in selected_horizons:
                h_step = int(cfg["data"]["horizon_steps"][h_label])
                chosen_params = selected_params_store[(model, h_label)]
                for s in run_seeds:
                    full_exp_id = (
                        f"holdout_{model}_{h_label}_s{s}" if model == "LSTM" else f"holdout_{model}_{h_label}"
                    )
                    store_seed = _model_seed_for_store(model, cfg, s)
                    for variant_name, sub_feats in ablation_variants.items():
                        job_id = (
                            f"ablation_{model}_{h_label}_s{s}_{variant_name}"
                            if model == "LSTM"
                            else f"ablation_{model}_{h_label}_{variant_name}"
                        )
                        job_dir = dirs["ablation"] / job_id

                        def _run_ab_job(
                            _model=model, _h_label=h_label, _h_step=h_step,
                            _s=s, _store_seed=store_seed, _variant=variant_name,
                            _feats=sub_feats, _job_id=job_id, _params=chosen_params,
                            _full_id=full_exp_id,
                        ):
                            t_ends = compute_target_end_dates(hold_eval_df["Date"], _h_step, trading_days)
                            extra_meta: dict[str, Any] = {
                                "experiment_type": "ablation",
                                "model": _model,
                                "horizon": _h_label,
                                "fold": 0,
                                "seed": _store_seed,
                                "feature_set": _variant,
                                "paired_full_experiment_id": _full_id,
                                "selected_params": _params,
                            }
                            if _model == "Ridge":
                                tab = prepare_tabular_split(
                                    hold_train_df, hold_eval_df, _h_label, _h_step, _feats, trading_days,
                                    scale=False, boundary_name=_job_id,
                                )
                                preds, _ = tune_and_fit_ridge(
                                    tab.X_train, tab.y_train, tab.train_dates, tab.X_eval,
                                    _h_step, trading_days, alphas=cfg["models"]["Ridge"]["alpha"],
                                    random_state=int(cfg["models"]["Ridge"]["random_state"]),
                                    fixed_params=_params,
                                )
                                y_true, y_hm, eval_dates = tab.y_eval, tab.y_hm, tab.eval_dates
                            elif _model == "XGBoost":
                                tab = prepare_tabular_split(
                                    hold_train_df, hold_eval_df, _h_label, _h_step, _feats, trading_days,
                                    scale=False, boundary_name=_job_id,
                                )
                                preds, info = tune_and_fit_xgboost(
                                    tab.X_train, tab.y_train, tab.train_dates, tab.X_eval, tab.y_eval,
                                    _h_step, trading_days, xgb_cfg=cfg["models"]["XGBoost"],
                                    fixed_params=_params,
                                )
                                extra_meta["xgb_diagnostics"] = {"job_id": _job_id, "stage": "ablation", "horizon": _h_label, "fold": 0, **info["tree_diagnostics"]}
                                y_true, y_hm, eval_dates = tab.y_eval, tab.y_hm, tab.eval_dates
                            elif _model == "LSTM":
                                seq = prepare_sequence_split(
                                    hold_train_df, hold_eval_df, _h_label, _h_step, _feats, trading_days,
                                    internal_val_ratio=float(cfg["protocol"]["internal_val_ratio"]),
                                    boundary_name=_job_id,
                                )
                                _ab_job_dir = dirs["ablation"] / _job_id
                                _allow_sub_resume = (
                                    (not force_rerun)
                                    and bool(cfg.get("allow_resume_completed_jobs", True))
                                    and not ((_ab_job_dir / "failed.json").is_file())
                                )
                                _epoch_ckpt = _ab_job_dir / "epoch_resume.pt"
                                if not _allow_sub_resume:
                                    _epoch_ckpt.unlink(missing_ok=True)
                                fit_res = train_and_predict_neural(
                                    model_name="LSTM",
                                    split=seq,
                                    params=_params,
                                    model_cfg=cfg["models"]["LSTM"],
                                    common_cfg=cfg["models"]["neural_common"],
                                    seed=int(_s),
                                    device=device,
                                    deterministic_torch=bool(cfg["protocol"].get("deterministic_torch", True)),
                                    predict_eval=True,
                                    resume_checkpoint_path=_epoch_ckpt if _allow_sub_resume else None,
                                    resume_context_hash=f"{cfg['_meta']['config_hash']}__{dataset_hash}__{_job_id}",
                                    logger=logger,
                                    progress_label=_job_id,
                                )
                                preds = fit_res["predictions"]
                                extra_meta["convergence"] = {"job_id": _job_id, "stage": "ablation", "horizon": _h_label, "fold": 0, **fit_res["convergence"]}
                                y_true, y_hm, eval_dates = seq.y_eval, seq.y_hm, seq.eval_dates
                            else:
                                raise ValueError(f"Unsupported ablation model: {_model}")

                            p_frame = format_prediction_frame(
                                run_id=cfg["run_id"],
                                experiment_id=_job_id,
                                experiment_type="ablation",
                                model=_model,
                                horizon=_h_label,
                                seed=_store_seed,
                                fold=0,
                                eval_dates=eval_dates,
                                target_end_dates=t_ends,
                                y_true=y_true,
                                y_pred=preds,
                                y_hm=y_hm,
                                cal_df=cal_df,
                                feature_set=_variant,
                                is_reference=(int(_s) == ref_seed),
                                config_hash=cfg["_meta"]["config_hash"],
                                dataset_hash=dataset_hash,
                            )
                            return extra_meta, p_frame

                        meta, p_df, _ = _run_or_load_job(
                            job_id=job_id, job_dir=job_dir, cfg=cfg, dataset_hash=dataset_hash,
                            rerun_failed=rerun_failed, force_rerun=force_rerun,
                            fn=_run_ab_job, logger=logger,
                        )
                        ablation_pred_frames.append(p_df)
                        if "xgb_diagnostics" in meta:
                            xgb_diag_rows.append(meta["xgb_diagnostics"])
                        if "convergence" in meta:
                            convergence_rows.append(meta["convergence"])
                        job_rows.append({"job_id": job_id, "stage": "ablation", "status": "completed", "elapsed_sec": meta.get("elapsed_sec")})
                        experiment_rows.append({"experiment_id": job_id, "experiment_type": "ablation", "model": model, "horizon": h_label, "fold": 0, "seed": store_seed, "feature_set": variant_name, "paired_full_experiment_id": full_exp_id, "status": "completed"})

    # ------------------------------------------------------------------
    # Stage 5: Primary & 13 Alternative Benchmarks (resumable per split)
    # ------------------------------------------------------------------
    if "benchmarks" in active_stages:
        logger.info("=== Stage: Primary & Alternative Benchmarks ===")
        regime_series = cal_df["regime_20_33_67"]
        for h_label in selected_horizons:
            h_step = int(cfg["data"]["horizon_steps"][h_label])

            # Holdout (or smoke dev-only eval slice)
            bm_hold_id = f"benchmark_{h_label}_holdout"
            bm_hold_dir = dirs["benchmarks"] / bm_hold_id

            def _run_bm_hold(_h_label=h_label, _h_step=h_step):
                if smoke_dev_only:
                    dev = df[df["Split"].isin([1, 2])].reset_index(drop=True)
                    eval_idx = np.arange(len(dev) - smoke_eval_rows, len(dev), dtype=int)
                    b_df = compute_all_benchmarks_for_split(
                        dev, daily_returns, cal_df.loc[df["Split"].isin([1, 2]), "regime_20_33_67"].reset_index(drop=True),
                        eval_idx, _h_label, _h_step, trading_days, cfg,
                        fold=0, experiment_type="holdout", dataset_hash=dataset_hash,
                    )
                else:
                    eval_idx = np.flatnonzero(df["Split"].eq(3))
                    b_df = compute_all_benchmarks_for_split(
                        df, daily_returns, regime_series, eval_idx, _h_label, _h_step,
                        trading_days, cfg, fold=0, experiment_type="holdout", dataset_hash=dataset_hash,
                    )
                return {"experiment_type": "benchmark_holdout", "horizon": _h_label, "fold": 0}, b_df

            _, b_df, _ = _run_or_load_job(
                job_id=bm_hold_id, job_dir=bm_hold_dir, cfg=cfg, dataset_hash=dataset_hash,
                rerun_failed=rerun_failed, force_rerun=force_rerun,
                fn=_run_bm_hold, logger=logger,
            )
            benchmark_frames.append(b_df)

            # Validation folds
            for fold in folds:
                bm_val_id = f"benchmark_{h_label}_val_f{fold}"
                bm_val_dir = dirs["benchmarks"] / bm_val_id

                def _run_bm_val(_h_label=h_label, _h_step=h_step, _fold=fold):
                    if smoke_dev_only:
                        val_idx_all = np.flatnonzero(df["Val_Fold"].eq(_fold))
                        eval_idx_f = val_idx_all[:smoke_eval_rows]
                    else:
                        eval_idx_f = np.flatnonzero(df["Val_Fold"].eq(_fold))
                    b_val = compute_all_benchmarks_for_split(
                        df, daily_returns, regime_series, eval_idx_f, _h_label, _h_step,
                        trading_days, cfg, fold=int(_fold), experiment_type="validation", dataset_hash=dataset_hash,
                    )
                    return {"experiment_type": "benchmark_validation", "horizon": _h_label, "fold": int(_fold)}, b_val

                _, b_val, _ = _run_or_load_job(
                    job_id=bm_val_id, job_dir=bm_val_dir, cfg=cfg, dataset_hash=dataset_hash,
                    rerun_failed=rerun_failed, force_rerun=force_rerun,
                    fn=_run_bm_val, logger=logger,
                )
                benchmark_frames.append(b_val)

    # ------------------------------------------------------------------
    # Stage 6: Export Consolidated Prediction Store, Audits & Manifests
    # ------------------------------------------------------------------
    if "export" in active_stages:
        logger.info("=== Stage: Exporting Prediction Store & Manifests ===")
        # Collect from disk if export was invoked standalone
        if not val_pred_frames:
            for p in sorted(dirs["validation"].glob("*/predictions.parquet")):
                val_pred_frames.append(pd.read_parquet(p))
        if not hold_pred_frames:
            for base_d in (dirs["holdout"], dirs["multiseed"]):
                for p in sorted(base_d.glob("*/predictions.parquet")):
                    hold_pred_frames.append(pd.read_parquet(p))
        if not ablation_pred_frames:
            for p in sorted(dirs["ablation"].glob("*/predictions.parquet")):
                ablation_pred_frames.append(pd.read_parquet(p))
        if not benchmark_frames:
            for p in sorted(dirs["benchmarks"].glob("*/predictions.parquet")):
                benchmark_frames.append(pd.read_parquet(p))

        export_prediction_table(
            val_pred_frames,
            dirs["predictions"] / "validation_predictions.parquet",
            dirs["predictions"] / "validation_predictions.csv",
        )
        export_prediction_table(
            hold_pred_frames,
            dirs["predictions"] / "holdout_predictions.parquet",
            dirs["predictions"] / "holdout_predictions.csv",
        )
        export_prediction_table(
            ablation_pred_frames,
            dirs["predictions"] / "ablation_predictions.parquet",
            dirs["predictions"] / "ablation_predictions.csv",
        )

        if benchmark_frames:
            bench_all = pd.concat(benchmark_frames, ignore_index=True)
            write_parquet_atomic(dirs["predictions"] / "benchmark_predictions.parquet", bench_all)
            write_csv_atomic(dirs["predictions"] / "benchmark_predictions.csv", bench_all)

        write_parquet_atomic(dirs["predictions"] / "forecast_calendar.parquet", cal_df)
        write_csv_atomic(dirs["predictions"] / "forecast_calendar.csv", cal_df)

        # Export TC5, TC6, TC7 diagnostic CSVs
        if xgb_diag_rows:
            write_csv_atomic(dirs["audit"] / "xgboost_tree_diagnostics.csv", pd.DataFrame(xgb_diag_rows))
        if sample_size_rows:
            write_csv_atomic(dirs["audit"] / "effective_sample_sizes.csv", pd.DataFrame(sample_size_rows))
        if convergence_rows:
            write_csv_atomic(dirs["audit"] / "training_convergence.csv", pd.DataFrame(convergence_rows))
        if budget_rows:
            write_csv_atomic(dirs["audit"] / "training_budget.csv", pd.DataFrame(budget_rows))

        completed_at = _utc_now()
        export_schema_and_registries(
            dirs=dirs, cfg=cfg, env_meta=env_meta, dataset_checksums=checksums,
            experiment_rows=experiment_rows, job_rows=job_rows,
            started_at=started_at, completed_at=completed_at,
        )

    # ------------------------------------------------------------------
    # Stage 7: Artifact Validation
    # ------------------------------------------------------------------
    val_report = None
    if "validate" in active_stages:
        logger.info("=== Stage: Validating Exported Artifacts ===")
        val_report = validate_exported_artifacts(cfg)
        logger.info("Artifact validation status: %s | counts=%s", val_report["status"], val_report["row_counts"])
        if val_report["status"] != "PASS":
            raise RuntimeError(f"Artifact validation FAILED: {val_report['errors']}")

    return {
        "status": "PASS",
        "run_id": cfg["run_id"],
        "output_root": str(dirs["root"]),
        "validation_report": val_report,
    }

