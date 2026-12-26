"""Schema, duplicate-key, dry-run, and isolated end-to-end smoke test."""

from __future__ import annotations

import pandas as pd
import pytest

from src.training_v3.experiments.job_manager import compute_dry_run_plan
from src.training_v3.experiments.prediction_store import PREDICTION_REQUIRED_COLUMNS
from src.training_v3.experiments.runner import execute_pipeline
from src.training_v3.utils.config_loader import load_config
from src.training_v3.validation.artifact_validator import (
    validate_exported_artifacts,
    validate_prediction_dataframe,
)


def test_production_dry_run_exact_job_counts():
    cfg = load_config("configs/training_v3/production.yaml")
    plan = compute_dry_run_plan(cfg)
    c = plan["counts"]
    assert c["neural_tuning_tasks"] == 100
    assert c["neural_optuna_trials"] == 3000
    assert c["neural_validation_fits"] == 100
    assert c["neural_holdout_multiseed_fits"] == 200
    assert c["lstm_ablation_fits"] == 40
    assert c["total_neural_fitting_jobs"] == 3340
    assert c["expected_holdout_candidate_rows_full"] == 299640


def test_duplicate_key_and_schema_validation():
    row = {
        "run_id": "t", "experiment_id": "e1", "experiment_type": "holdout",
        "model": "LSTM", "horizon": "1D", "seed": 42, "fold": 0,
        "forecast_origin": pd.Timestamp("2020-11-02"),
        "target_end_date": pd.Timestamp("2020-11-03"),
        "y_true": 0.01, "y_pred": 0.005, "y_hm": 0.0003, "y_zero": 0.0,
        "regime_20_33_67": "Normal", "regime_10_33_67": "Normal", "regime_60_33_67": "Normal",
        "regime_20_25_75": "Normal", "regime_20_20_80": "Normal",
        "calendar_block": "2020-11-12", "h3_block_eligible": False,
        "feature_set": "Full_Model", "is_reference": True,
        "config_hash": "abc", "dataset_hash": "def",
    }
    df_ok = pd.DataFrame([row])[PREDICTION_REQUIRED_COLUMNS]
    assert validate_prediction_dataframe(df_ok, "ok") == []

    df_dup = pd.DataFrame([row, row])[PREDICTION_REQUIRED_COLUMNS]
    errs = validate_prediction_dataframe(df_dup, "dup")
    assert any("duplicate natural keys" in e for e in errs)

    df_bad_col = df_ok.drop(columns=["y_hm"])
    errs_col = validate_prediction_dataframe(df_bad_col, "bad_col")
    assert any("missing required columns" in e for e in errs_col)


def test_smoke_end_to_end_all_8_models_isolated():
    """
    Run full isolated end-to-end smoke test (dev-only slice, 2 trials, 3 epochs, 2 seeds,
    all 8 models + ablation + 14 benchmarks + export + artifact validation).
    Outputs strictly to results/training_v3_smoke/.
    """
    cfg = load_config("configs/training_v3/smoke.yaml")
    assert cfg["mode"] == "smoke"
    assert "training_v3_smoke" in cfg["paths"]["output_root"]

    res = execute_pipeline(cfg, force_rerun=True)
    assert res["status"] == "PASS"

    val_rep = validate_exported_artifacts(cfg)
    assert val_rep["status"] == "PASS", f"Validation errors: {val_rep['errors']}"
    assert val_rep["row_counts"]["holdout_predictions.parquet"] > 0
    assert val_rep["row_counts"]["validation_predictions.parquet"] > 0
    assert val_rep["row_counts"]["ablation_predictions.parquet"] > 0
    assert val_rep["row_counts"]["benchmark_predictions.parquet"] > 0
    # Verify volatility history & thresholds exported to forecast_calendar.parquet (Item 5)
    cal = pd.read_parquet("results/training_v3_smoke/predictions/forecast_calendar.parquet")
    for col in ("volatility_20d", "q_low_20_33_67", "q_high_20_33_67"):
        assert col in cal.columns, f"Missing volatility threshold column {col} in forecast_calendar.parquet"


def test_failed_job_restart_from_scratch_and_zero_smoke_contamination(tmp_path):
    """Verify failed jobs are never reused as completed, can restart cleanly from scratch,
    and smoke runs never contaminate production results/training_v3/predictions."""
    from pathlib import Path
    from src.training_v3.experiments.job_manager import (
        is_job_valid_complete,
        record_job_failure,
    )
    from src.training_v3.utils.io_atomic import sha256_file, write_json_atomic, write_parquet_atomic

    job_dir = tmp_path / "dummy_job"
    pred_path = job_dir / "predictions.parquet"
    cfg_h = "cfg_hash_v1"
    ds_h = "ds_hash_v1"

    # 1. Record failure -> removes stale done.json and must NOT be considered completed
    write_parquet_atomic(pred_path, pd.DataFrame({"a": [1.0]}))
    write_json_atomic(job_dir / "done.json", {"status": "completed", "config_hash": cfg_h, "dataset_hash": ds_h})
    record_job_failure(job_dir, "dummy_job", cfg_h, ds_h, RuntimeError("simulated OOM"), "tb")
    assert (job_dir / "failed.json").is_file()
    assert not (job_dir / "done.json").exists()
    assert is_job_valid_complete(job_dir, cfg_h, ds_h) is None

    # 2. Restart from scratch & write valid done.json -> must pass hash verification
    write_parquet_atomic(pred_path, pd.DataFrame({"a": [2.0]}))
    write_json_atomic(
        job_dir / "done.json",
        {
            "job_id": "dummy_job",
            "status": "completed",
            "config_hash": cfg_h,
            "dataset_hash": ds_h,
            "prediction_sha256": sha256_file(pred_path),
        },
    )
    assert is_job_valid_complete(job_dir, cfg_h, ds_h) is not None
    # Changing config hash must invalidate reuse
    assert is_job_valid_complete(job_dir, "cfg_hash_changed", ds_h) is None

    # 3. Zero contamination of production prediction store by smoke runs
    prod_pred_dir = Path("results/training_v3/predictions")
    if prod_pred_dir.exists():
        assert list(prod_pred_dir.glob("*.parquet")) == [], "Production predictions dir contaminated!"


def test_resume_skips_completed_and_runs_incomplete_on_smoke():
    """Verify running the exact same command resumes by skipping completed jobs
    and re-running only deleted/incomplete jobs (including benchmarks)."""
    from pathlib import Path
    cfg = load_config("configs/training_v3/smoke.yaml")
    # Ensure smoke artifacts exist (fast resume if already present)
    res1 = execute_pipeline(cfg, force_rerun=False)
    assert res1["status"] == "PASS"

    # Simulate an interrupted job by deleting its done.json
    target_done = Path("results/training_v3_smoke/holdout/holdout_Ridge_1D/done.json")
    assert target_done.is_file()
    target_done.unlink()

    # Re-run WITHOUT force_rerun: must skip everything else and re-create only the interrupted job
    res2 = execute_pipeline(cfg, force_rerun=False)
    assert res2["status"] == "PASS"
    assert target_done.is_file()


