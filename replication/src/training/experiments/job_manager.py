"""
Job management, config-hash-verified completion checks, dry-run workload estimation,
and failed-job tracking (Sections 2 & 11).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..data.dataset import get_feature_subsets
from ..utils.io_atomic import read_json, sha256_file, write_json_atomic


def is_job_valid_complete(
    job_dir: Path,
    expected_config_hash: str,
    expected_dataset_hash: str,
    require_predictions: bool = True,
) -> dict[str, Any] | None:
    """
    Verify that a job completed cleanly under the exact current config_hash and dataset_hash.
    Never treats mere file existence as completion.
    Returns parsed done.json metadata if valid; otherwise None.
    """
    done_path = job_dir / "done.json"
    if not done_path.is_file():
        return None
    try:
        meta = read_json(done_path)
    except Exception:
        return None

    if meta.get("status") != "completed":
        return None
    if meta.get("config_hash") != expected_config_hash:
        return None
    if meta.get("dataset_hash") != expected_dataset_hash:
        return None

    if require_predictions:
        pred_path = job_dir / "predictions.parquet"
        if not pred_path.is_file():
            return None
        expected_sha = meta.get("prediction_sha256")
        if not expected_sha or sha256_file(pred_path) != expected_sha:
            return None

    return meta


def record_job_failure(
    job_dir: Path,
    job_id: str,
    config_hash: str,
    dataset_hash: str,
    error: Exception,
    tb_text: str,
) -> dict[str, Any]:
    """Atomically record a failed job so it can be audited and rerun from scratch."""
    payload = {
        "job_id": job_id,
        "status": "failed",
        "config_hash": config_hash,
        "dataset_hash": dataset_hash,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "traceback": tb_text,
    }
    write_json_atomic(job_dir / "failed.json", payload)
    # Remove any stale done.json so failed job is never mistaken for complete
    done_path = job_dir / "done.json"
    if done_path.exists():
        done_path.unlink()
    return payload


def compute_dry_run_plan(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Compute exact workload counts, Optuna trial budgets, dependencies, and estimated disk usage
    without executing any training (Section 11).
    """
    horizons = list(cfg["data"]["horizons"])
    n_h = len(horizons)
    folds = list(cfg["protocol"].get("smoke_folds", [1, 2, 3, 4, 5]))
    n_f = len(folds)

    conv_models = list(cfg["models"]["conventional"])
    neural_models = list(cfg["models"]["neural"])
    seeds = list(cfg["protocol"]["multiseed_seeds"])
    n_seeds = len(seeds)

    neural_trials_per_task = int(cfg["models"]["neural_common"]["n_trials"])
    xgb_trials_per_task = int(cfg["models"]["XGBoost"]["n_trials"])

    feature_subsets = get_feature_subsets(cfg)
    n_ablation_variants = len([k for k in feature_subsets if k != "Full_Model"])
    ablation_models = list(cfg["ablation"]["models"])
    lstm_ablation_seeds = list(cfg["ablation"].get("lstm_seeds", [cfg["protocol"]["reference_seed"]]))

    # Exact counts
    neural_tuning_tasks = len(neural_models) * n_h * n_f
    neural_optuna_trials = neural_tuning_tasks * neural_trials_per_task
    neural_val_fits = len(neural_models) * n_h * n_f
    neural_holdout_multiseed_fits = len(neural_models) * n_h * n_seeds  # includes seed 42 once (no duplicate)
    lstm_ablation_fits = (
        n_ablation_variants * n_h * len(lstm_ablation_seeds)
        if "LSTM" in ablation_models
        else 0
    )
    total_neural_fitting_jobs = (
        neural_optuna_trials + neural_val_fits + neural_holdout_multiseed_fits + lstm_ablation_fits
    )

    conv_val_fits = len(conv_models) * n_h * n_f
    conv_holdout_fits = len(conv_models) * n_h
    xgb_tuning_tasks = (n_h * n_f) if "XGBoost" in conv_models else 0
    xgb_optuna_trials = xgb_tuning_tasks * xgb_trials_per_task
    conv_ablation_models = [m for m in ablation_models if m in conv_models]
    conv_ablation_fits = len(conv_ablation_models) * n_h * n_ablation_variants

    benchmark_tasks = n_h * (n_f + 1)

    # Rough disk estimate (MB): checkpoints + histories + parquet/csv prediction store
    est_disk_mb = round(
        (neural_holdout_multiseed_fits + neural_val_fits + lstm_ablation_fits) * 0.45
        + (neural_optuna_trials * 0.005)
        + 120.0,
        1,
    )

    return {
        "mode": cfg["mode"],
        "run_id": cfg["run_id"],
        "config_hash": cfg["_meta"]["config_hash"],
        "horizons": horizons,
        "validation_folds": folds,
        "final_selection_rule": cfg["protocol"]["final_selection_rule"],
        "neural_models": neural_models,
        "conventional_models": conv_models,
        "multiseed_seeds": seeds,
        "counts": {
            "neural_tuning_tasks": neural_tuning_tasks,
            "neural_optuna_trials": neural_optuna_trials,
            "neural_validation_fits": neural_val_fits,
            "neural_holdout_multiseed_fits": neural_holdout_multiseed_fits,
            "lstm_ablation_fits": lstm_ablation_fits,
            "total_neural_fitting_jobs": total_neural_fitting_jobs,
            "xgboost_tuning_tasks": xgb_tuning_tasks,
            "xgboost_optuna_trials": xgb_optuna_trials,
            "conventional_validation_fits": conv_val_fits,
            "conventional_holdout_fits": conv_holdout_fits,
            "conventional_ablation_fits": conv_ablation_fits,
            "benchmark_split_tasks": benchmark_tasks,
            "expected_holdout_candidate_rows_full": (
                len(neural_models) * n_h * n_seeds * int(cfg["data"]["expected_holdout_rows"])
                + len(conv_models) * n_h * int(cfg["data"]["expected_holdout_rows"])
            ),
        },
        "estimated_disk_usage_mb": est_disk_mb,
        "job_dependencies": [
            "1. audit (data integrity + leakage checks) -> required before any training",
            "2. validation (includes per-fold tuning for all 8 models) -> produces Fold 5 selected configs",
            "3. holdout_multiseed (depends on Fold 5 selected configs; seed 42 is single reference fit)",
            "4. ablation (depends on Fold 5 selected configs & links to Full_Model holdout experiment_id)",
            "5. benchmarks (independent of candidate models; shares locked dataset & forecast calendar)",
            "6. export & validate-artifacts (aggregates completed jobs into versioned Parquet/CSV store)",
        ],
    }

