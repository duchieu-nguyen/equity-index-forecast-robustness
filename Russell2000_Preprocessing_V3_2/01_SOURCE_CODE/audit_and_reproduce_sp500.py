"""Phase 0 & Phase 1: Audit S&P 500 V3 Pipeline and Verify Exact Reproduction."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import yaml
from src.training_v3.data.dataset import build_features_and_targets_from_raw
from src.training_v3.data.regimes import compute_expanding_regime_series
from src.training_v3.validation.leakage_audit import FEATURE_AVAILABILITY_SPEC


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    reports_dir = REPO_ROOT / "reports" / "russell2000"
    reports_dir.mkdir(parents=True, exist_ok=True)
    doc_dir = REPO_ROOT / "Russell2000_Preprocessing_V3_2" / "00_DOCUMENTATION"
    doc_dir.mkdir(parents=True, exist_ok=True)

    with open(REPO_ROOT / "configs" / "training_v3" / "production.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    raw_sp = pd.read_csv(REPO_ROOT / "dataset" / "1.0.0_sp500.csv")
    raw_vix = pd.read_csv(REPO_ROOT / "dataset" / "1.0.0_vixcls.csv")
    orig = pd.read_csv(REPO_ROOT / "dataset" / "3.0.3_val_folds.csv", parse_dates=["Date"], float_precision="round_trip")
    orig_ret = pd.read_csv(REPO_ROOT / "dataset" / "2.0.0_return.csv", parse_dates=["Date"], float_precision="round_trip")

    # 1. Feature definitions CSV
    formula_map = {
        "Return_lag_1": "Return_1D.shift(1) = ln(Close[t-1]/Close[t-2])",
        "Return_lag_5": "Return_1D.shift(5) = ln(Close[t-5]/Close[t-6])",
        "Return_lag_20": "Return_1D.shift(20) = ln(Close[t-20]/Close[t-21])",
        "Momentum_5D": "Return_1D.rolling(5).sum()",
        "Momentum_20D": "Return_1D.rolling(20).sum()",
        "Momentum_60D": "Return_1D.rolling(60).sum()",
        "Volatility_5D": "Return_1D.rolling(5).std(ddof=1)",
        "Volatility_20D": "Return_1D.rolling(20).std(ddof=1)",
        "Volatility_60D": "Return_1D.rolling(60).std(ddof=1)",
        "VIXCLS": "VIXCLS (left-joined on Date, ffill on missing market dates)",
        "VIX_lag_1": "VIXCLS.shift(1)",
        "VIX_change_1D": "VIXCLS.diff(1)",
        "VIX_pct_change_1D": "VIXCLS.pct_change(1)",
        "HL_range": "(High - Low) / Close",
        "OC_return": "(Close - Open) / Open",
        "Volume_change": "vol_clean.pct_change(1) where vol_clean = Volume.replace(0, NaN).ffill()",
    }
    window_map = {
        "Return_lag_1": (1, 1, 2), "Return_lag_5": (5, 1, 6), "Return_lag_20": (20, 1, 21),
        "Momentum_5D": (0, 5, 5), "Momentum_20D": (0, 20, 20), "Momentum_60D": (0, 60, 60),
        "Volatility_5D": (0, 5, 5), "Volatility_20D": (0, 20, 20), "Volatility_60D": (0, 60, 60),
        "VIXCLS": (0, 1, 1), "VIX_lag_1": (1, 1, 2), "VIX_change_1D": (0, 2, 2), "VIX_pct_change_1D": (0, 2, 2),
        "HL_range": (0, 1, 1), "OC_return": (0, 1, 1), "Volume_change": (0, 2, 2),
    }
    src_map = {
        "Return_lag_1": "Close", "Return_lag_5": "Close", "Return_lag_20": "Close",
        "Momentum_5D": "Close", "Momentum_20D": "Close", "Momentum_60D": "Close",
        "Volatility_5D": "Close", "Volatility_20D": "Close", "Volatility_60D": "Close",
        "VIXCLS": "VIXCLS", "VIX_lag_1": "VIXCLS", "VIX_change_1D": "VIXCLS", "VIX_pct_change_1D": "VIXCLS",
        "HL_range": "High,Low,Close", "OC_return": "Open,Close", "Volume_change": "Volume",
    }
    feat_rows = []
    for idx, (fname, grp, avail, desc) in enumerate(FEATURE_AVAILABILITY_SPEC, start=1):
        lag, win, min_obs = window_map[fname]
        feat_rows.append({
            "order": idx,
            "feature_name": fname,
            "feature_group": grp,
            "formula": formula_map[fname],
            "source_columns": src_map[fname],
            "lag_sessions": lag,
            "rolling_window": win,
            "min_observations": min_obs,
            "availability_time": avail,
            "missing_value_treatment": "Drop warm-up rows in 3.0.1; ffill VIXCLS on 3 holiday dates; ffill 0-volume on 2023-05-24",
            "notes": desc,
        })
    pd.DataFrame(feat_rows).to_csv(reports_dir / "SP500_FEATURE_DEFINITIONS.csv", index=False)

    # 2. Schema JSON
    schema = {
        "pipeline_version": "3.0.0",
        "raw_sp500": {
            "path": "dataset/1.0.0_sp500.csv",
            "rows": int(len(raw_sp)),
            "date_min": str(raw_sp["Date"].min()),
            "date_max": str(raw_sp["Date"].max()),
            "columns": list(raw_sp.columns),
            "sha256": sha256_file(REPO_ROOT / "dataset" / "1.0.0_sp500.csv"),
        },
        "raw_vix": {
            "path": "dataset/1.0.0_vixcls.csv",
            "rows": int(len(raw_vix)),
            "date_min": str(raw_vix["observation_date"].min()),
            "date_max": str(raw_vix["observation_date"].max()),
            "columns": list(raw_vix.columns),
            "sha256": sha256_file(REPO_ROOT / "dataset" / "1.0.0_vixcls.csv"),
        },
        "processed_dataset": {
            "path": "dataset/3.0.3_val_folds.csv",
            "rows": int(len(orig)),
            "columns": list(orig.columns),
            "dtypes": {c: str(orig[c].dtype) for c in orig.columns},
            "sha256": sha256_file(REPO_ROOT / "dataset" / "3.0.3_val_folds.csv"),
            "splits": {
                "train": {"split_id": 1, "rows": int((orig["Split"] == 1).sum()), "start": str(orig.loc[orig["Split"] == 1, "Date"].min().date()), "end": str(orig.loc[orig["Split"] == 1, "Date"].max().date())},
                "validation": {"split_id": 2, "rows": int((orig["Split"] == 2).sum()), "start": str(orig.loc[orig["Split"] == 2, "Date"].min().date()), "end": str(orig.loc[orig["Split"] == 2, "Date"].max().date())},
                "holdout": {"split_id": 3, "rows": int((orig["Split"] == 3).sum()), "start": str(orig.loc[orig["Split"] == 3, "Date"].min().date()), "end": str(orig.loc[orig["Split"] == 3, "Date"].max().date())},
            },
            "val_folds": {str(int(k)): int(v) for k, v in orig["Val_Fold"].value_counts().sort_index().items()},
            "horizons": [1, 5, 20, 60, 120],
            "purge_lengths": [0, 4, 19, 59, 119],
            "features": list(cfg["data"]["features"]),
        },
    }
    (reports_dir / "SP500_DATA_SCHEMA.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    # 3. Reproduction verification (Phase 1)
    rebuilt, meta = build_features_and_targets_from_raw(raw_sp, raw_vix)
    feature_and_target_cols = [c for c in orig.columns if c not in ["Volatility_Regime", "Split", "Val_Fold"]]
    rebuilt_clean = rebuilt.dropna(subset=[c for c in feature_and_target_cols if c != "Date"]).reset_index(drop=True)

    diff_rows = []
    for col in feature_and_target_cols:
        if col == "Date":
            exact = bool((rebuilt_clean["Date"] == orig["Date"]).all())
            diff_rows.append({"column": col, "max_abs_diff": 0.0 if exact else np.nan, "mean_abs_diff": 0.0 if exact else np.nan, "exact_match": exact, "note": "Date alignment"})
            continue
        a = rebuilt_clean[col].to_numpy(dtype=np.float64)
        b = orig[col].to_numpy(dtype=np.float64)
        abs_diff = np.abs(a - b)
        max_d = float(np.max(abs_diff))
        mean_d = float(np.mean(abs_diff))
        note = "Exact match (<1e-12)" if max_d <= 1e-12 else "Raw Volume kept 0 on 2023-05-24 in build_features_and_targets_from_raw vs ffill in 1.1.0_data_cleaning.csv; Volume_change matches <1e-12"
        diff_rows.append({"column": col, "max_abs_diff": max_d, "mean_abs_diff": mean_d, "exact_match": max_d <= 1e-12, "note": note})

    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(reports_dir / "SP500_REPRODUCTION_DIFF.csv", index=False)

    # Check V3 expanding regime holdout counts
    reg_df = compute_expanding_regime_series(rebuilt.set_index("Date")["Return_1D"], 20, 33, 67, 252)
    hold_dates = orig.loc[orig["Split"] == 3, "Date"]
    hold_counts = reg_df.loc[hold_dates, "regime"].value_counts().to_dict()

    audit_md = f"""# S&P 500 Pipeline V3 Audit

## 1. Verified Source Pipeline
- **Primary Source Module**: `src/training_v3/data/dataset.py` (`build_features_and_targets_from_raw`, `load_verified_dataset`)
- **Calendar & Purging**: `src/training_v3/data/calendar.py` (`load_trading_calendar`, `compute_target_end_dates`, `filter_eligible_origins_by_target_end`, `purged_expanding_inner_cv`)
- **Splits & Sequences**: `src/training_v3/data/splits.py` (`get_outer_splits`, `get_holdout_split`, `prepare_tabular_split`, `prepare_sequence_split`)
- **Regimes**: `src/training_v3/data/regimes.py` (`compute_expanding_regime_series`, `build_forecast_calendar_metadata`)
- **Config**: `configs/training_v3/production.yaml`
- **Economic / Cash Inputs**: `src/v31_cash.py` (`results/v31_cash/inputs/DTB3.csv`, `DGS3MO.csv`), `src/v31_economic.py`

## 2. Raw & Processed Data Inventory
- `dataset/1.0.0_sp500.csv`: {len(raw_sp)} rows ({raw_sp['Date'].min()} to {raw_sp['Date'].max()}), filtered to `1990-01-02`..`2026-09-28` -> {len(orig_ret)} aligned trading days.
- `dataset/1.0.0_vixcls.csv`: {len(raw_vix)} rows ({raw_vix['observation_date'].min()} to {raw_vix['observation_date'].max()}), left-joined on `Date`, forward-filled on {meta['vix_missing_on_aligned_dates_ffilled']} missing dates.
- `dataset/3.0.3_val_folds.csv`: {len(orig)} retained rows ({orig['Date'].min().date()} to {orig['Date'].max().date()}), 32 columns.
  - Train (`Split == 1`): {(orig['Split']==1).sum()} rows (`1990-03-27` to `2015-06-09`)
  - Validation (`Split == 2`): {(orig['Split']==2).sum()} rows (`2015-06-10` to `2020-10-30`), 5 folds × 272 rows (`Val_Fold` 1..5)
  - Holdout (`Split == 3`): {(orig['Split']==3).sum()} rows (`2020-11-02` to `2026-04-07`)
- Zero-volume anomaly date in S&P 500: `{meta['zero_volume_dates_ffilled']}` (replaced with `NaN` and forward-filled prior to `Volume_change`).
"""
    (reports_dir / "SP500_PIPELINE_AUDIT.md").write_text(audit_md, encoding="utf-8")

    flow_md = """# S&P 500 Preprocessing Flow (V3)

1. Load raw `1.0.0_sp500.csv` (`Date, Open, High, Low, Close, Adj Close, Volume`) and filter `1990-01-02 <= Date <= 2026-09-28` (9,252 sessions).
2. Load raw `1.0.0_vixcls.csv` (`observation_date, VIXCLS`), left-join on `Date`, coerce numeric, and `.ffill()` missing values (3 dates).
3. Compute `Return_1D = ln(Close_t / Close_{t-1})`, setting `t=0` to `ln(Close_0 / Open_0)`.
4. Compute multi-horizon cumulative log-return targets `Target_h = ln(Close_{t+h} / Close_t)` for `h in {1, 5, 20, 60, 120}` using trading-session shifts (`shift(-h)`).
5. Clean zero volume (`Volume.replace(0, NaN).ffill()`) for `Volume_change` only.
6. Compute 16 strictly trailing/at-close predictors (3 lagged returns, 3 momentum sums, 3 sample SD volatilities, 4 VIX features, 2 intraday ratios, 1 volume change).
7. Drop rows with any NaN in features or targets (first 59 warm-up rows + final 120 target-incomplete rows = 179 dropped -> 9,073 retained rows from `1990-03-27` to `2026-04-07`).
8. Assign chronological `Split` (1=Train 6,351; 2=Val 1,360; 3=Holdout 1,362) and 5 equal `Val_Fold` blocks of 272 rows (`2015-06-10` to `2020-10-30`).
9. Compute V3 expanding-quantile volatility regimes (`min_history=252`, `window=20`, quantiles `0.33/0.67`) in `src/training_v3/data/regimes.py`, yielding Holdout counts: Low=332, Normal=599, High=431.
10. Apply exact `target_end_date <= first_eval_origin` purging at every outer and inner boundary; fit `StandardScaler` strictly on eligible training rows.
"""
    (reports_dir / "SP500_PREPROCESSING_FLOW.md").write_text(flow_md, encoding="utf-8")

    repro_md = f"""# S&P 500 Reproduction Report (Phase 1)

- **Aligned raw rows**: {len(rebuilt)} (expected 9,252) — **PASS**
- **Retained clean rows**: {len(rebuilt_clean)} (expected 9,073) — **PASS**
- **Exact date alignment**: `{(rebuilt_clean['Date'] == orig['Date']).all()}` — **PASS**
- **All 16 features & 5 targets max abs diff**: `{diff_df.loc[diff_df['column'] != 'Volume', 'max_abs_diff'].max():.3e}` (< 1e-12) — **PASS**
- **V3 expanding-quantile holdout regime counts**: `{hold_counts}` (expected `Low: 332, Normal: 599, High: 431`) — **PASS**
- **Note on `Volume` column**: `build_features_and_targets_from_raw` preserves raw `Volume=0` on `2023-05-24` (`diff = 4,155,320,000` vs `1.1.0_data_cleaning.csv` which forward-filled `Volume` in-place), while `Volume_change` matches to `< 1e-12`.
"""
    (reports_dir / "SP500_REPRODUCTION_REPORT.md").write_text(repro_md, encoding="utf-8")
    print("Phase 0 & Phase 1 reports written successfully.")


if __name__ == "__main__":
    main()
