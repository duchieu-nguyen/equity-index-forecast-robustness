"""
Artifact Validator (Sections 10 & 12):
Validates exported Parquet/CSV prediction store against schema v1.0, natural keys,
expected row counts, finite values, date alignment, and checksums.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..experiments.prediction_store import (
    BENCHMARK_REQUIRED_COLUMNS,
    NATURAL_KEY_COLUMNS,
    PREDICTION_REQUIRED_COLUMNS,
)
from ..utils.config_loader import ensure_output_dirs
from ..utils.io_atomic import read_json, sha256_file


def validate_prediction_dataframe(
    df: pd.DataFrame,
    name: str,
    allow_empty: bool = False,
) -> list[str]:
    """Validate schema, finiteness, dates, and natural keys of a prediction table."""
    errors: list[str] = []
    missing_cols = [c for c in PREDICTION_REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"{name}: missing required columns {missing_cols}")
        return errors

    if len(df) == 0:
        if not allow_empty:
            errors.append(f"{name}: prediction table is empty.")
        return errors

    for num_col in ("y_true", "y_pred", "y_hm", "y_zero"):
        vals = df[num_col].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            errors.append(f"{name}: non-finite values found in {num_col}.")

    if (df["target_end_date"] <= df["forecast_origin"]).any():
        errors.append(f"{name}: target_end_date must be strictly after forecast_origin.")

    dup_check = df[NATURAL_KEY_COLUMNS].copy()
    dup_check["seed"] = dup_check["seed"].astype(object).fillna("__NULL__")
    if dup_check.duplicated().any():
        errors.append(f"{name}: duplicate natural keys detected ({int(dup_check.duplicated().sum())} rows).")

    # Reference seed 42 must not be double-counted
    ref_neural = df[(df["is_reference"] == True) & (df["model"].isin(["LSTM", "Transformer", "TCN", "TSMixer"]))]
    if not ref_neural.empty and not (ref_neural["seed"] == 42).all():
        errors.append(f"{name}: non-42 neural seed marked as is_reference=True.")

    return errors


def validate_exported_artifacts(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full artifact validation on the configured output_root."""
    dirs = ensure_output_dirs(cfg)
    p_dir = dirs["predictions"]
    m_dir = dirs["manifests"]

    errors: list[str] = []
    summary: dict[str, Any] = {}

    for fname in ["holdout_predictions.parquet", "validation_predictions.parquet", "ablation_predictions.parquet"]:
        path = p_dir / fname
        if not path.is_file():
            errors.append(f"Missing required artifact: {path}")
            continue
        df = pd.read_parquet(path)
        summary[fname] = int(len(df))
        errors.extend(validate_prediction_dataframe(df, fname, allow_empty=False))

    # Validate production exact row counts across all 5 prediction store tables (Pre-Flight Item 4)
    if cfg.get("mode") == "production":
        n_hold = int(cfg["data"]["expected_holdout_rows"])
        n_val = int(cfg["data"]["expected_val_rows"])
        n_h = len(cfg["data"]["horizons"])
        n_neural = len(cfg["models"]["neural"])
        n_conv = len(cfg["models"]["conventional"])
        n_seeds = len(cfg["protocol"]["multiseed_seeds"])

        hold_path = p_dir / "holdout_predictions.parquet"
        if hold_path.is_file():
            exp_hold = (n_neural * n_h * n_seeds + n_conv * n_h) * n_hold
            got_hold = summary.get("holdout_predictions.parquet", 0)
            if got_hold != exp_hold:
                errors.append(f"holdout_predictions.parquet row count mismatch: got {got_hold}, expected {exp_hold}.")

        val_path = p_dir / "validation_predictions.parquet"
        if val_path.is_file():
            exp_val = (n_neural + n_conv) * n_h * n_val
            got_val = summary.get("validation_predictions.parquet", 0)
            if got_val != exp_val:
                errors.append(f"validation_predictions.parquet row count mismatch: got {got_val}, expected {exp_val}.")

        abl_path = p_dir / "ablation_predictions.parquet"
        if abl_path.is_file():
            from ..data.dataset import get_feature_subsets
            n_abl_vars = len([k for k in get_feature_subsets(cfg) if k != "Full_Model"])
            abl_models = list(cfg["ablation"]["models"])
            lstm_seeds = list(cfg["ablation"].get("lstm_seeds", [cfg["protocol"]["reference_seed"]]))
            n_abl_jobs = sum(len(lstm_seeds) if m == "LSTM" else 1 for m in abl_models) * n_h * n_abl_vars
            exp_abl = n_abl_jobs * n_hold
            got_abl = summary.get("ablation_predictions.parquet", 0)
            if got_abl != exp_abl:
                errors.append(f"ablation_predictions.parquet row count mismatch: got {got_abl}, expected {exp_abl}.")

    # Validate benchmark table
    bench_path = p_dir / "benchmark_predictions.parquet"
    if not bench_path.is_file():
        errors.append(f"Missing required artifact: {bench_path}")
    else:
        bdf = pd.read_parquet(bench_path)
        summary["benchmark_predictions.parquet"] = int(len(bdf))
        missing_b = [c for c in BENCHMARK_REQUIRED_COLUMNS if c not in bdf.columns]
        if missing_b:
            errors.append(f"benchmark_predictions.parquet: missing columns {missing_b}")
        elif not np.isfinite(bdf[["y_true", "y_pred"]].to_numpy(dtype=np.float64)).all():
            errors.append("benchmark_predictions.parquet: non-finite y_true or y_pred.")
        if cfg.get("mode") == "production" and "experiment_type" in bdf.columns:
            n_bm = 14
            n_h = len(cfg["data"]["horizons"])
            exp_bm_hold = n_bm * n_h * int(cfg["data"]["expected_holdout_rows"])
            exp_bm_val = n_bm * n_h * int(cfg["data"]["expected_val_rows"])
            got_bm_hold = int((bdf["experiment_type"] == "holdout").sum())
            got_bm_val = int((bdf["experiment_type"] == "validation").sum())
            summary["benchmark_holdout_rows"] = got_bm_hold
            summary["benchmark_validation_rows"] = got_bm_val
            if got_bm_hold != exp_bm_hold:
                errors.append(f"benchmark holdout row count mismatch: got {got_bm_hold}, expected {exp_bm_hold}.")
            if got_bm_val != exp_bm_val:
                errors.append(f"benchmark validation row count mismatch: got {got_bm_val}, expected {exp_bm_val}.")

    # Validate forecast calendar
    cal_path = p_dir / "forecast_calendar.parquet"
    if not cal_path.is_file():
        errors.append(f"Missing required artifact: {cal_path}")
    else:
        cdf = pd.read_parquet(cal_path)
        summary["forecast_calendar.parquet"] = int(len(cdf))

    # Validate manifests & checksums
    for mf in [
        "prediction_schema.json",
        "run_manifest.json",
        "model_registry.csv",
        "experiment_registry.csv",
        "job_status.csv",
        "artifact_checksums.csv",
    ]:
        if not (m_dir / mf).is_file():
            errors.append(f"Missing manifest: {mf}")

    chk_path = m_dir / "artifact_checksums.csv"
    if chk_path.is_file():
        chk_df = pd.read_csv(chk_path)
        for row in chk_df.itertuples(index=False):
            target = dirs["root"] / row.relative_path
            if not target.is_file() or sha256_file(target) != row.sha256:
                errors.append(f"Checksum mismatch for {row.relative_path}")

    if (m_dir / "prediction_schema.json").is_file():
        schema = read_json(m_dir / "prediction_schema.json")
        if schema.get("schema_version") != cfg.get("schema_version", "1.0"):
            errors.append("Schema version mismatch in prediction_schema.json.")

    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "row_counts": summary,
    }

