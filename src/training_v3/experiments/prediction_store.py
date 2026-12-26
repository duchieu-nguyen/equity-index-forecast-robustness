"""
Section 10: Versioned Prediction Store (schema_version = 1.0).
Exports Parquet (primary) + CSV (inspection/compatibility) and schema/manifests.
Independent of any Statistical Evaluation Pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils.io_atomic import (
    sha256_file,
    write_csv_atomic,
    write_json_atomic,
    write_parquet_atomic,
)


SCHEMA_VERSION = "1.0"

PREDICTION_REQUIRED_COLUMNS = [
    "run_id",
    "experiment_id",
    "experiment_type",
    "model",
    "horizon",
    "seed",
    "fold",
    "forecast_origin",
    "target_end_date",
    "y_true",
    "y_pred",
    "y_hm",
    "y_zero",
    "regime_20_33_67",
    "regime_10_33_67",
    "regime_60_33_67",
    "regime_20_25_75",
    "regime_20_20_80",
    "calendar_block",
    "h3_block_eligible",
    "feature_set",
    "is_reference",
    "config_hash",
    "dataset_hash",
]

BENCHMARK_REQUIRED_COLUMNS = [
    "forecast_origin",
    "target_end_date",
    "horizon",
    "benchmark",
    "y_true",
    "y_pred",
    "fold",
    "experiment_type",
    "dataset_hash",
]

NATURAL_KEY_COLUMNS = [
    "experiment_type",
    "model",
    "horizon",
    "seed",
    "fold",
    "feature_set",
    "forecast_origin",
]


def build_prediction_schema_doc() -> dict[str, Any]:
    """Return formal JSON schema specification for manifests/prediction_schema.json."""
    return {
        "schema_version": SCHEMA_VERSION,
        "primary_format": "parquet (pyarrow)",
        "compatibility_format": "csv (full float64 precision, unrounded)",
        "units": "raw decimal log returns (NOT multiplied by 100)",
        "natural_key": NATURAL_KEY_COLUMNS,
        "prediction_columns": {
            "run_id": "string",
            "experiment_id": "string",
            "experiment_type": "string (validation | holdout | ablation)",
            "model": "string (ARIMA | Ridge | SVR | XGBoost | LSTM | Transformer | TCN | TSMixer)",
            "horizon": "string (1D | 5D | 20D | 60D | 120D)",
            "seed": "nullable int64 (null for deterministic models ARIMA/SVR; fixed int for Ridge/XGBoost; 42..909 for neural)",
            "fold": "int64 (1..5 for validation; 0 for holdout/ablation)",
            "forecast_origin": "timestamp[ns] (trading session close date t)",
            "target_end_date": "timestamp[ns] (exact trading session date t+h)",
            "y_true": "float64 (raw decimal cumulative log return)",
            "y_pred": "float64 (raw decimal forecast, unrounded)",
            "y_hm": "float64 (Fixed Purged Historical Mean benchmark)",
            "y_zero": "float64 (Zero-Return benchmark = 0.0)",
            "regime_20_33_67": "string (Low | Normal | High)",
            "regime_10_33_67": "string (Low | Normal | High)",
            "regime_60_33_67": "string (Low | Normal | High)",
            "regime_20_25_75": "string (Low | Normal | High)",
            "regime_20_20_80": "string (Low | Normal | High)",
            "calendar_block": "string",
            "h3_block_eligible": "bool (false for 2020-11-12 holdout block; dates retained)",
            "feature_set": "string (Full_Model | wo_*)",
            "is_reference": "bool (true for conventional models & neural seed 42; false for non-reference neural seeds)",
            "config_hash": "string (SHA-256 of frozen config)",
            "dataset_hash": "string (SHA-256 of locked dataset)",
        },
        "benchmark_columns": {
            "forecast_origin": "timestamp[ns]",
            "target_end_date": "timestamp[ns]",
            "horizon": "string",
            "benchmark": "string",
            "y_true": "float64",
            "y_pred": "float64",
            "fold": "int64",
            "experiment_type": "string",
            "dataset_hash": "string",
        },
    }


def format_prediction_frame(
    *,
    run_id: str,
    experiment_id: str,
    experiment_type: str,
    model: str,
    horizon: str,
    seed: int | None,
    fold: int,
    eval_dates: pd.DatetimeIndex,
    target_end_dates: pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_hm: np.ndarray,
    cal_df: pd.DataFrame,
    feature_set: str,
    is_reference: bool,
    config_hash: str,
    dataset_hash: str,
) -> pd.DataFrame:
    """Assemble a strictly schema-compliant prediction DataFrame for one job."""
    if len(eval_dates) != len(y_pred) or len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch in {experiment_id}: dates={len(eval_dates)}, pred={len(y_pred)}")
    if not np.isfinite(y_pred).all() or not np.isfinite(y_true).all():
        raise ValueError(f"Non-finite values in {experiment_id}; missing outputs must never be masked.")

    cal_idx = cal_df.set_index("forecast_origin").loc[eval_dates]
    seed_series = pd.Series([seed] * len(eval_dates), dtype="Int64")

    frame = pd.DataFrame(
        {
            "run_id": str(run_id),
            "experiment_id": str(experiment_id),
            "experiment_type": str(experiment_type),
            "model": str(model),
            "horizon": str(horizon),
            "seed": seed_series,
            "fold": np.int64(fold),
            "forecast_origin": pd.DatetimeIndex(eval_dates),
            "target_end_date": pd.DatetimeIndex(target_end_dates),
            "y_true": np.asarray(y_true, dtype=np.float64),
            "y_pred": np.asarray(y_pred, dtype=np.float64),
            "y_hm": np.asarray(y_hm, dtype=np.float64),
            "y_zero": np.zeros(len(eval_dates), dtype=np.float64),
            "regime_20_33_67": cal_idx["regime_20_33_67"].to_numpy(),
            "regime_10_33_67": cal_idx["regime_10_33_67"].to_numpy(),
            "regime_60_33_67": cal_idx["regime_60_33_67"].to_numpy(),
            "regime_20_25_75": cal_idx["regime_20_25_75"].to_numpy(),
            "regime_20_20_80": cal_idx["regime_20_20_80"].to_numpy(),
            "calendar_block": cal_idx["calendar_block"].to_numpy(),
            "h3_block_eligible": cal_idx["h3_block_eligible"].astype(bool).to_numpy(),
            "feature_set": str(feature_set),
            "is_reference": bool(is_reference),
            "config_hash": str(config_hash),
            "dataset_hash": str(dataset_hash),
        }
    )
    return frame[PREDICTION_REQUIRED_COLUMNS]


def export_prediction_table(
    frames: list[pd.DataFrame],
    parquet_path: Path,
    csv_path: Path,
) -> pd.DataFrame:
    """Concatenate, deduplicate-check, sort, and atomically export Parquet + CSV."""
    if not frames:
        empty = pd.DataFrame(columns=PREDICTION_REQUIRED_COLUMNS)
        write_parquet_atomic(parquet_path, empty)
        write_csv_atomic(csv_path, empty)
        return empty

    combined = pd.concat(frames, ignore_index=True)
    combined["seed"] = combined["seed"].astype("Int64")
    combined["fold"] = combined["fold"].astype(np.int64)
    combined["forecast_origin"] = pd.to_datetime(combined["forecast_origin"])
    combined["target_end_date"] = pd.to_datetime(combined["target_end_date"])

    # Enforce unique natural keys (handling nullable seed via sentinel for dup check)
    dup_check = combined[NATURAL_KEY_COLUMNS].copy()
    dup_check["seed"] = dup_check["seed"].astype(object).fillna("__NULL__")
    if dup_check.duplicated().any():
        n_dup = int(dup_check.duplicated().sum())
        raise ValueError(f"Duplicate natural keys detected ({n_dup} rows) before export to {parquet_path}.")

    combined = combined.sort_values(
        ["experiment_type", "model", "horizon", "feature_set", "fold", "seed", "forecast_origin"],
        na_position="first",
    ).reset_index(drop=True)

    write_parquet_atomic(parquet_path, combined)
    write_csv_atomic(csv_path, combined)
    return combined


def write_artifact_checksums(out_root: Path, manifests_dir: Path) -> pd.DataFrame:
    """Compute SHA-256 checksums for all primary prediction, audit, and manifest artifacts."""
    rows = []
    for folder in ["predictions", "audit", "configurations", "manifests"]:
        d = out_root / folder
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.name != "artifact_checksums.csv":
                rows.append(
                    {
                        "relative_path": p.relative_to(out_root).as_posix(),
                        "bytes": int(p.stat().st_size),
                        "sha256": sha256_file(p),
                    }
                )
    df = pd.DataFrame(rows)
    write_csv_atomic(manifests_dir / "artifact_checksums.csv", df)
    return df


def export_schema_and_registries(
    dirs: dict[str, Path],
    cfg: dict[str, Any],
    env_meta: dict[str, Any],
    dataset_checksums: dict[str, str],
    experiment_rows: list[dict[str, Any]],
    job_rows: list[dict[str, Any]],
    started_at: str,
    completed_at: str,
) -> None:
    """Export all required manifests under manifests/."""
    m_dir = dirs["manifests"]
    write_json_atomic(m_dir / "prediction_schema.json", build_prediction_schema_doc())

    # Model registry
    model_rows = []
    for m in cfg["models"]["conventional"]:
        m_cfg = cfg["models"][m]
        model_rows.append(
            {
                "model": m,
                "family": "conventional",
                "tuning_method": (
                    "AIC" if m == "ARIMA" else ("Purged_Grid_CV" if m in ("Ridge", "SVR") else "Optuna_TPE")
                ),
                "optimizer": "N/A",
                "weight_decay": None,
                "deterministic_or_seed": (
                    "deterministic" if m in ("ARIMA", "SVR") else str(m_cfg.get("random_state", 42))
                ),
            }
        )
    for m in cfg["models"]["neural"]:
        m_cfg = cfg["models"][m]
        model_rows.append(
            {
                "model": m,
                "family": "neural",
                "tuning_method": f"Optuna_TPE_{cfg['models']['neural_common']['n_trials']}_trials",
                "optimizer": m_cfg["optimizer"],
                "weight_decay": m_cfg["weight_decay"],
                "deterministic_or_seed": str(cfg["protocol"]["multiseed_seeds"]),
            }
        )
    write_csv_atomic(m_dir / "model_registry.csv", pd.DataFrame(model_rows))

    if experiment_rows:
        write_csv_atomic(m_dir / "experiment_registry.csv", pd.DataFrame(experiment_rows))
    else:
        write_csv_atomic(m_dir / "experiment_registry.csv", pd.DataFrame(columns=["experiment_id", "status"]))

    if job_rows:
        write_csv_atomic(m_dir / "job_status.csv", pd.DataFrame(job_rows))
    else:
        write_csv_atomic(m_dir / "job_status.csv", pd.DataFrame(columns=["job_id", "status"]))

    run_manifest = {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": cfg.get("pipeline_version", "3.0.0"),
        "run_id": cfg["run_id"],
        "mode": cfg["mode"],
        "config_path": cfg["_meta"]["config_path"],
        "config_hash": cfg["_meta"]["config_hash"],
        "dataset_checksums": dataset_checksums,
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "environment": env_meta,
    }
    write_json_atomic(m_dir / "run_manifest.json", run_manifest)
    write_artifact_checksums(dirs["root"], m_dir)

