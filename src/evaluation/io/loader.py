"""Schema-v1.0 V3 Parquet/CSV loader and Legacy V2 reproduction adapter.

Strictly independent of training code, PyTorch, Optuna, and model checkpoints.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ..config import resolve_path, sha256_file

REQUIRED_CANDIDATE_COLUMNS = [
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
    "feature_set",
    "is_reference",
    "config_hash",
    "dataset_hash",
]

REQUIRED_BENCHMARK_COLUMNS = [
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


@dataclass
class EvaluationDataset:
    input_format: str
    schema_version: str
    holdout: pd.DataFrame
    validation: Optional[pd.DataFrame] = None
    ablation: Optional[pd.DataFrame] = None
    benchmarks: Optional[pd.DataFrame] = None
    calendar: Optional[pd.DataFrame] = None
    manifests: Dict[str, Any] = field(default_factory=dict)
    source_files: Dict[str, str] = field(default_factory=dict)
    source_checksums: Dict[str, str] = field(default_factory=dict)


def _read_table(base_dir: Path, stem: str) -> tuple[Optional[pd.DataFrame], Optional[Path]]:
    pq = base_dir / f"{stem}.parquet"
    csv = base_dir / f"{stem}.csv"
    if pq.exists():
        return pd.read_parquet(pq), pq
    if csv.exists():
        return pd.read_csv(csv), csv
    return None, None


def _normalize_dates(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in ("forecast_origin", "target_end_date"):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col])
    if "seed" in out.columns:
        out["seed"] = pd.to_numeric(out["seed"], errors="coerce").astype("Int64")
    if "fold" in out.columns:
        out["fold"] = pd.to_numeric(out["fold"], errors="coerce").astype("int64")
    if "is_reference" in out.columns:
        out["is_reference"] = out["is_reference"].astype(bool)
    if "h3_block_eligible" not in out.columns and "calendar_block" in out.columns:
        out["h3_block_eligible"] = out["calendar_block"].astype(str) != "2020-11-12"
    return out


def _calendar_block_from_date(dt: pd.Timestamp, is_holdout: bool) -> str:
    y = int(dt.year)
    if is_holdout:
        if y == 2020:
            return "2020-11-12"
        if y in (2021, 2022):
            return "2021-2022"
        if y in (2023, 2024):
            return "2023-2024"
        return "2025-2026"
    if y in (2015, 2016):
        return "2015-2016"
    if y in (2017, 2018):
        return "2017-2018"
    return "2019-2020"


def load_v3_dataset(cfg: Dict[str, Any]) -> EvaluationDataset:
    pred_dir = resolve_path(cfg["paths"]["predictions_dir"])
    man_dir = resolve_path(cfg["paths"]["manifests_dir"])

    source_files: Dict[str, str] = {}
    source_checksums: Dict[str, str] = {}

    tables: Dict[str, Optional[pd.DataFrame]] = {}
    for key, stem in [
        ("holdout", "holdout_predictions"),
        ("validation", "validation_predictions"),
        ("ablation", "ablation_predictions"),
        ("benchmarks", "benchmark_predictions"),
        ("calendar", "forecast_calendar"),
    ]:
        df, path = _read_table(pred_dir, stem)
        tables[key] = _normalize_dates(df)
        if path is not None:
            source_files[key] = str(path)
            source_checksums[key] = sha256_file(path)

    if tables["holdout"] is None:
        raise FileNotFoundError(f"Mandatory holdout predictions not found in {pred_dir}")

    manifests: Dict[str, Any] = {}
    if man_dir.exists():
        for name in ("prediction_schema.json", "run_manifest.json"):
            p = man_dir / name
            if p.exists():
                manifests[name] = json.loads(p.read_text(encoding="utf-8"))
                source_files[name] = str(p)
                source_checksums[name] = sha256_file(p)
        for name in ("model_registry.csv", "experiment_registry.csv", "job_status.csv"):
            p = man_dir / name
            if p.exists():
                manifests[name] = pd.read_csv(p)
                source_files[name] = str(p)
                source_checksums[name] = sha256_file(p)

    schema_ver = (
        manifests.get("prediction_schema.json", {}).get("schema_version")
        or str(cfg.get("schema_version", "1.0"))
    )

    return EvaluationDataset(
        input_format="v3_parquet",
        schema_version=str(schema_ver),
        holdout=tables["holdout"],
        validation=tables["validation"],
        ablation=tables["ablation"],
        benchmarks=tables["benchmarks"],
        calendar=tables["calendar"],
        manifests=manifests,
        source_files=source_files,
        source_checksums=source_checksums,
    )


def _compute_legacy_regimes(dataset_csv: Path) -> pd.DataFrame:
    """Recompute all 5 expanding-quantile volatility regimes from dataset CSV (no lookahead)."""
    raw = pd.read_csv(dataset_csv, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    log_ret = pd.to_numeric(raw["Return_lag_1"], errors="coerce") if "Return_lag_1" in raw.columns else np.log(raw["Close"] / raw["Close"].shift(1))
    # Match src/evaluation/regime_thresholds.py expanding-quantile specification
    vol_map = {
        10: raw["Vol_10"] if "Vol_10" in raw.columns else log_ret.rolling(10).std(),
        20: raw["Vol_20"] if "Vol_20" in raw.columns else log_ret.rolling(20).std(),
        60: raw["Vol_60"] if "Vol_60" in raw.columns else log_ret.rolling(60).std(),
    }
    specs = [
        ("regime_20_33_67", 20, 1 / 3, 2 / 3),
        ("regime_10_33_67", 10, 1 / 3, 2 / 3),
        ("regime_60_33_67", 60, 1 / 3, 2 / 3),
        ("regime_20_25_75", 20, 0.25, 0.75),
        ("regime_20_20_80", 20, 0.20, 0.80),
    ]
    out = pd.DataFrame({"forecast_origin": pd.to_datetime(raw["Date"])})
    for col_name, win, q_lo, q_hi in specs:
        s = pd.to_numeric(vol_map[win], errors="coerce")
        lo = s.expanding(min_periods=20).quantile(q_lo)
        hi = s.expanding(min_periods=20).quantile(q_hi)
        labels = np.where(s <= lo, "Low", np.where(s >= hi, "High", "Normal"))
        labels = np.where(s.isna() | lo.isna() | hi.isna(), "Normal", labels)
        out[col_name] = labels
    return out


def load_legacy_v2_dataset(cfg: Dict[str, Any]) -> EvaluationDataset:
    """Adapter converting legacy V2 CSVs in results/sequence_v2/paper/ into canonical V3 schema."""
    in_dir = resolve_path(cfg["paths"]["input_dir"])
    dataset_csv = resolve_path(cfg["paths"]["dataset_csv"])

    source_files: Dict[str, str] = {}
    source_checksums: Dict[str, str] = {}

    holdout_path = in_dir / "holdout_predictions.csv"
    if not holdout_path.exists():
        raise FileNotFoundError(f"Legacy holdout_predictions.csv not found at {holdout_path}")
    source_files["holdout"] = str(holdout_path)
    source_checksums["holdout"] = sha256_file(holdout_path)

    raw_h = pd.read_csv(holdout_path, parse_dates=["Date"])
    regimes_df = _compute_legacy_regimes(dataset_csv)
    dhash = sha256_file(dataset_csv)
    horizon_days = cfg["research_design"]["horizon_days"]
    neural_models = set(cfg["research_design"]["neural_models"])
    conv_models = set(cfg["research_design"]["conventional_models"])

    # Extract Historical_Mean benchmark per (Date, Horizon)
    hm_h = raw_h[raw_h["Model"] == "Historical_Mean"][["Date", "Horizon", "Prediction"]].rename(
        columns={"Prediction": "y_hm"}
    )
    cand_h = raw_h[raw_h["Model"] != "Historical_Mean"].merge(hm_h, on=["Date", "Horizon"], how="left")

    def _to_v3_frame(df: pd.DataFrame, exp_type: str, default_seed: Optional[int] = None) -> pd.DataFrame:
        out = pd.DataFrame()
        out["run_id"] = "legacy_v2_paper"
        out["experiment_type"] = exp_type
        out["model"] = df["Model"].astype(str)
        out["horizon"] = df["Horizon"].astype(str)
        if "Seed" in df.columns:
            out["seed"] = pd.to_numeric(df["Seed"], errors="coerce").astype("Int64")
        else:
            seeds = [
                42 if m in neural_models else (42 if m in ("Ridge", "XGBoost") else pd.NA)
                for m in out["model"]
            ]
            out["seed"] = pd.array(seeds, dtype="Int64")
        out["fold"] = pd.to_numeric(df["Fold"], errors="coerce").fillna(0).astype("int64") if "Fold" in df.columns else 0
        out["forecast_origin"] = pd.to_datetime(df["Date"])
        # Approximate target_end_date using calendar offset only for legacy adapter (exact calendar used in V3)
        out["target_end_date"] = out["forecast_origin"] + pd.to_timedelta(
            out["horizon"].map(horizon_days).astype(int), unit="D"
        )
        out["y_true"] = pd.to_numeric(df["Actual"], errors="coerce").astype("float64")
        out["y_pred"] = pd.to_numeric(df["Prediction"], errors="coerce").astype("float64")
        out["y_hm"] = pd.to_numeric(df["y_hm"] if "y_hm" in df.columns else df["Benchmark"], errors="coerce").astype("float64")
        out["y_zero"] = 0.0
        out["feature_set"] = df["Variant"].astype(str) if "Variant" in df.columns else "Full_Model"
        out["is_reference"] = np.where(
            out["model"].isin(conv_models),
            True,
            out["seed"].fillna(-1).astype(int) == 42,
        )
        out["config_hash"] = "legacy_v2"
        out["dataset_hash"] = dhash
        out["experiment_id"] = (
            out["experiment_type"] + "_" + out["model"] + "_" + out["horizon"]
            + "_s" + out["seed"].astype(str) + "_" + out["feature_set"]
        )
        # Merge 5 expanding volatility regimes, preserving exact V2 Regime column as regime_20_33_67
        out = out.merge(regimes_df, on="forecast_origin", how="left")
        if "Regime" in df.columns:
            out["regime_20_33_67"] = df["Regime"].astype(str).values
        out["calendar_block"] = [
            _calendar_block_from_date(dt, is_holdout=(exp_type != "validation"))
            for dt in out["forecast_origin"]
        ]
        out["h3_block_eligible"] = out["calendar_block"] != "2020-11-12"
        return out

    holdout_ref = _to_v3_frame(cand_h, "holdout")

    # Append non-reference seeds (101..909) from seeds_predictions.csv without double-counting seed 42
    seeds_path = in_dir / "seeds_predictions.csv"
    if seeds_path.exists():
        source_files["seeds"] = str(seeds_path)
        source_checksums["seeds"] = sha256_file(seeds_path)
        raw_s = pd.read_csv(seeds_path, parse_dates=["Date"])
        raw_s_nonref = raw_s[pd.to_numeric(raw_s["Seed"], errors="coerce") != 42].copy()
        if not raw_s_nonref.empty:
            holdout_nonref = _to_v3_frame(raw_s_nonref, "holdout")
            holdout_df = pd.concat([holdout_ref, holdout_nonref], ignore_index=True)
        else:
            holdout_df = holdout_ref
    else:
        holdout_df = holdout_ref

    # Validation predictions
    val_df = None
    val_path = in_dir / "validation_predictions.csv"
    if val_path.exists():
        source_files["validation"] = str(val_path)
        source_checksums["validation"] = sha256_file(val_path)
        raw_v = pd.read_csv(val_path, parse_dates=["Date"])
        hm_v = raw_v[raw_v["Model"] == "Historical_Mean"][["Date", "Horizon", "Fold", "Prediction"]].rename(
            columns={"Prediction": "y_hm"}
        )
        cand_v = raw_v[raw_v["Model"] != "Historical_Mean"].merge(hm_v, on=["Date", "Horizon", "Fold"], how="left")
        val_df = _to_v3_frame(cand_v, "validation")

    # Ablation predictions
    abl_df = None
    abl_path = in_dir / "ablation_predictions.csv"
    if abl_path.exists():
        source_files["ablation"] = str(abl_path)
        source_checksums["ablation"] = sha256_file(abl_path)
        raw_a = pd.read_csv(abl_path, parse_dates=["Date"])
        abl_df = _to_v3_frame(raw_a, "ablation")

    return EvaluationDataset(
        input_format="legacy_v2_csv",
        schema_version="legacy_v2",
        holdout=holdout_df,
        validation=val_df,
        ablation=abl_df,
        benchmarks=None,
        calendar=regimes_df,
        manifests={},
        source_files=source_files,
        source_checksums=source_checksums,
    )


def load_dataset(cfg: Dict[str, Any]) -> EvaluationDataset:
    fmt = cfg.get("input_format", "v3_parquet")
    if fmt == "v3_parquet":
        return load_v3_dataset(cfg)
    if fmt == "legacy_v2_csv":
        return load_legacy_v2_dataset(cfg)
    raise ValueError(f"Unsupported input_format: {fmt}")

