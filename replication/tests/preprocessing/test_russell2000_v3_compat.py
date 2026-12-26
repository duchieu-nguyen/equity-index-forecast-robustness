"""V3.2-B Compatibility & Integrity Test Suite (No model training)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "Russell2000_Preprocessing_V3_2"
sys.path.insert(0, str(REPO_ROOT))

from src.training.data.splits import (
    build_evaluation_sequences,
    build_training_sequences,
    get_holdout_split,
    get_outer_splits,
    prepare_sequence_split,
    prepare_tabular_split,
)


def test_processed_schema_and_no_missing() -> None:
    sp = pd.read_csv(REPO_ROOT / "dataset" / "3.0.3_val_folds.csv", nrows=5)
    rut = pd.read_csv(PKG_ROOT / "07_PROCESSED_DATA" / "3.0.3_val_folds.csv", parse_dates=["Date"], float_precision="round_trip")
    assert list(rut.columns) == list(sp.columns)
    assert len(rut) == 9073
    assert rut["Date"].is_monotonic_increasing and rut["Date"].is_unique
    num_cols = rut.select_dtypes(include=[np.number]).columns
    assert not rut[num_cols].isna().any().any()
    assert not np.isinf(rut[num_cols]).any().any()


def test_splits_and_folds() -> None:
    rut = pd.read_csv(PKG_ROOT / "07_PROCESSED_DATA" / "3.0.3_val_folds.csv", parse_dates=["Date"])
    assert (rut["Split"] == 1).sum() == 6351
    assert (rut["Split"] == 2).sum() == 1360
    assert (rut["Split"] == 3).sum() == 1362
    for f in range(1, 6):
        assert (rut["Val_Fold"] == f).sum() == 272


def test_v3_split_and_dataloader_compat() -> None:
    with open(REPO_ROOT / "configs" / "preprocessing" / "russell2000_v3_2.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    rut = pd.read_csv(PKG_ROOT / "07_PROCESSED_DATA" / "3.0.3_val_folds.csv", parse_dates=["Date"], float_precision="round_trip")
    raw_rut = pd.read_csv(PKG_ROOT / "03_RAW_DATA" / "1.0.0_russell2000.csv", parse_dates=["Date"])
    trading_days = pd.DatetimeIndex(raw_rut["Date"])
    feature_cols = list(cfg["data"]["features"])

    dev_df, hold_df = get_holdout_split(rut)
    pt = prepare_tabular_split(dev_df, hold_df, "60D", 60, feature_cols, trading_days, scale=True)
    assert pt.X_train.shape[1] == 16
    assert pt.X_eval.shape == (1362, 16)

    ps = prepare_sequence_split(dev_df, hold_df, "60D", 60, feature_cols, trading_days, internal_val_ratio=0.15)
    X_seq, y_seq = build_training_sequences(ps.X_train_inner, ps.y_train_inner, lookback=20)
    X_ev_seq = build_evaluation_sequences(ps.X_outer_history, ps.X_eval, lookback=20)
    assert X_seq.shape[1:] == (20, 16)
    assert X_ev_seq.shape == (1362, 20, 16)

    loader = DataLoader(TensorDataset(torch.from_numpy(X_seq), torch.from_numpy(y_seq)), batch_size=64, shuffle=False)
    xb, yb = next(iter(loader))
    assert xb.shape[1:] == (20, 16) and yb.ndim == 1

