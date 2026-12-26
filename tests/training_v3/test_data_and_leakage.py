"""Unit & leakage tests: target construction, feature alignment, trading calendar, purges, scaler isolation, future perturbation, benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.training_v3.benchmarks.baselines import compute_all_benchmarks_for_split
from src.training_v3.data.calendar import (
    assert_target_end_boundary,
    compute_target_end_dates,
    purged_expanding_inner_cv,
)
from src.training_v3.data.dataset import build_features_and_targets_from_raw, load_verified_dataset
from src.training_v3.data.regimes import build_forecast_calendar_metadata
from src.training_v3.data.splits import (
    build_evaluation_sequences,
    build_training_sequences,
    get_holdout_split,
    get_outer_splits,
    prepare_sequence_split,
    prepare_tabular_split,
)
from src.training_v3.models.ridge_model import tune_and_fit_ridge
from src.training_v3.utils.config_loader import load_config, resolve_path
from src.training_v3.validation.leakage_audit import run_future_perturbation_check


@pytest.fixture(scope="module")
def prod_cfg():
    return load_config("configs/training_v3/production.yaml")


@pytest.fixture(scope="module")
def verified_data(prod_cfg):
    df, trading_days, checksums = load_verified_dataset(prod_cfg)
    cal = build_forecast_calendar_metadata(df, prod_cfg)
    return df, trading_days, checksums, cal


def test_target_and_feature_construction_from_raw(prod_cfg, verified_data):
    df, _, _, _ = verified_data
    root = Path(prod_cfg["_meta"]["repo_root"])
    raw_sp = pd.read_csv(resolve_path(prod_cfg["paths"]["raw_sp500"], root))
    raw_vix = pd.read_csv(resolve_path(prod_cfg["paths"]["raw_vix"], root))
    rebuilt, meta = build_features_and_targets_from_raw(raw_sp, raw_vix)
    assert meta["aligned_rows"] == 9252
    assert len(df) == 9073

    rebuilt_idx = rebuilt.set_index("Date").loc[df["Date"]]
    for col in prod_cfg["data"]["features"]:
        np.testing.assert_allclose(df[col].to_numpy(), rebuilt_idx[col].to_numpy(), rtol=0, atol=1e-12)
    for h_step in prod_cfg["data"]["horizon_steps"].values():
        col = f"Target_{h_step}"
        np.testing.assert_allclose(df[col].to_numpy(), rebuilt_idx[col].to_numpy(), rtol=0, atol=1e-12)


def test_trading_calendar_and_purge_boundaries_all_horizons(prod_cfg, verified_data):
    df, trading_days, _, _ = verified_data
    outer = get_outer_splits(df, folds=[1, 2, 3, 4, 5])
    hold_tr, hold_ev = get_holdout_split(df)
    feats = list(prod_cfg["data"]["features"])

    for h_label, h_step in prod_cfg["data"]["horizon_steps"].items():
        for fold, tr_df, ev_df in outer + [(0, hold_tr, hold_ev)]:
            tab = prepare_tabular_split(tr_df, ev_df, h_label, h_step, feats, trading_days, scale=True)
            assert tab.sample_audit["outer_purged_obs"] == h_step - 1
            assert pd.Timestamp(tab.sample_audit["max_train_target_end_date"]) <= ev_df["Date"].iloc[0]

            seq = prepare_sequence_split(tr_df, ev_df, h_label, h_step, feats, trading_days)
            assert seq.sample_audit["outer_purged_obs"] == h_step - 1
            assert seq.sample_audit["removed_by_internal_purge"] == h_step - 1
            assert pd.Timestamp(seq.sample_audit["max_train_target_end_date"]) <= pd.Timestamp(seq.sample_audit["first_val_date"])
            assert pd.Timestamp(seq.sample_audit["max_selection_target_end_date"]) <= ev_df["Date"].iloc[0]

            # Inner CV purged splits
            cuts = purged_expanding_inner_cv(tab.train_dates, h_step, 3, trading_days)
            assert len(cuts) == 3

            # Leakage assertion must raise if unpurged multi-day dates are passed
            if h_step > 1:
                with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
                    assert_target_end_boundary(tr_df["Date"], ev_df["Date"].iloc[0], h_step, trading_days, "leak_test")


def test_scaler_leakage_isolation_and_sequence_alignment(prod_cfg, verified_data):
    df, trading_days, _, _ = verified_data
    hold_tr, hold_ev = get_holdout_split(df)
    feats = list(prod_cfg["data"]["features"])

    seq = prepare_sequence_split(hold_tr, hold_ev, "120D", 120, feats, trading_days)
    # Scaler must ONLY see internal training samples (pre-internal-purge and pre-internal-val)
    assert int(seq.scaler.n_samples_seen_) == len(seq.X_train_inner)
    assert int(seq.scaler.n_samples_seen_) < len(hold_tr) - 119

    # Sequence windows must end at their own origin using continuous observed history
    L = 20
    X_tr_seq, y_tr_seq = build_training_sequences(seq.X_train_inner, seq.y_train_inner, L)
    assert len(X_tr_seq) == len(seq.X_train_inner) - L + 1
    assert len(y_tr_seq) == len(X_tr_seq)
    np.testing.assert_array_equal(X_tr_seq[-1, -1, :], seq.X_train_inner[-1].astype(np.float32))

    X_ev_seq = build_evaluation_sequences(seq.X_outer_history, seq.X_eval, L)
    assert X_ev_seq.shape == (len(hold_ev), L, len(feats))
    # First eval window ends at first holdout origin and preceded by last L-1 rows of full pre-holdout history
    np.testing.assert_array_equal(X_ev_seq[0, -1, :], seq.X_eval[0].astype(np.float32))
    np.testing.assert_array_equal(X_ev_seq[0, :-1, :], seq.X_outer_history[-(L - 1):].astype(np.float32))


def test_future_perturbation_invariance_features_scaler_and_predictions(prod_cfg, verified_data):
    root = Path(prod_cfg["_meta"]["repo_root"])
    raw_sp = pd.read_csv(resolve_path(prod_cfg["paths"]["raw_sp500"], root))
    raw_vix = pd.read_csv(resolve_path(prod_cfg["paths"]["raw_vix"], root))
    pert = run_future_perturbation_check(raw_sp, raw_vix, cutoff_date="2020-10-30")
    assert pert["status"] == "PASS"

    # Also verify that perturbing Split 3 (holdout) targets & features does NOT alter
    # Fold 5 fitted scaler or Fold 5 predictions!
    df, trading_days, _, _ = verified_data
    feats = list(prod_cfg["data"]["features"])
    _, tr5, ev5 = get_outer_splits(df, folds=[5])[0]

    df_mut = df.copy()
    mask_hold = df_mut["Split"] == 3
    df_mut.loc[mask_hold, feats] = 999.0
    df_mut.loc[mask_hold, "Target_20"] = -5.0
    _, tr5_m, ev5_m = get_outer_splits(df_mut, folds=[5])[0]

    t1 = prepare_tabular_split(tr5, ev5, "20D", 20, feats, trading_days, scale=True)
    t2 = prepare_tabular_split(tr5_m, ev5_m, "20D", 20, feats, trading_days, scale=True)
    np.testing.assert_allclose(t1.scaler.mean_, t2.scaler.mean_, rtol=0, atol=1e-12)
    p1, _ = tune_and_fit_ridge(t1.X_train, t1.y_train, t1.train_dates, t1.X_eval, 20, trading_days, [1.0, 100.0])
    p2, _ = tune_and_fit_ridge(t2.X_train, t2.y_train, t2.train_dates, t2.X_eval, 20, trading_days, [1.0, 100.0])
    np.testing.assert_allclose(p1, p2, rtol=0, atol=1e-12)


def test_holdout_alignment_regimes_and_all_14_benchmarks(prod_cfg, verified_data):
    df, trading_days, checksums, cal = verified_data
    hold_counts = cal.loc[cal["split"] == 3, "regime_20_33_67"].value_counts().to_dict()
    assert hold_counts == {"Low": 332, "Normal": 599, "High": 431}

    root = Path(prod_cfg["_meta"]["repo_root"])
    daily_df = pd.read_csv(resolve_path(prod_cfg["paths"]["daily_returns"], root), parse_dates=["Date"])
    daily_ret = daily_df.sort_values("Date").set_index("Date")["Return_1D"]

    eval_idx = np.flatnonzero(df["Split"].eq(3))
    b_df = compute_all_benchmarks_for_split(
        df, daily_ret, cal["regime_20_33_67"], eval_idx, "20D", 20,
        trading_days, prod_cfg, fold=0, experiment_type="holdout",
        dataset_hash=checksums["processed_dataset_sha256"],
    )
    expected_benchmarks = {
        "Fixed_Purged_HM", "Zero_Return", "Expanding_HM", "Expanding_HM_NonOverlapping",
        "Rolling_HM_60", "Rolling_HM_120", "Rolling_HM_252",
        "Direct_AR1", "Iterated_Daily_AR1", "AR2", "ARp_BIC",
        "OLS_Return_lag_1", "OLS_VIXCLS", "Regime_Conditional_Mean",
    }
    assert set(b_df["benchmark"].unique()) == expected_benchmarks
    assert len(b_df) == 14 * 1362
    assert np.isfinite(b_df[["y_true", "y_pred"]].to_numpy()).all()


def test_missing_data_detection():
    # Corrupting a date outside calendar must raise ValueError
    days = pd.bdate_range("2020-01-01", periods=10)
    with pytest.raises(ValueError):
        compute_target_end_dates([pd.Timestamp("2020-01-01"), pd.Timestamp("2099-01-01")], 1, days)


def test_arima_exact_state_space_no_future_leakage():
    """Verify ARIMA exact_state_space_filter NEVER updates Kalman state with incomplete
    targets Y_{t-h+1}^{(h)} .. Y_{t-1}^{(h)} when forecasting Y_t^{(h)} for h > 1."""
    from src.training_v3.models.arima_model import run_arima_fit_and_predict

    rng = np.random.default_rng(2026)
    n = 350
    y = rng.normal(0.001, 0.02, size=n)
    for i in range(1, n):
        y[i] += 0.35 * y[i - 1]

    for h in [1, 5, 20, 60, 120]:
        train_end = 200
        origin_idx = 330
        eval_idx = np.array([origin_idx], dtype=int)
        last_completed = origin_idx - h  # >= 210 > train_end (respects h-1 purge)

        pred_orig, _ = run_arima_fit_and_predict(
            full_target_series=y,
            train_end_exclusive=train_end,
            eval_indices=eval_idx,
            horizon_steps=h,
            candidate_orders=[[1, 0, 1]],
            fixed_order=(1, 0, 1),
        )

        # Perturb ALL targets strictly after last_completed (including incomplete Y_{t-h+1}..Y_{t-1})
        y_pert = y.copy()
        y_pert[last_completed + 1 :] += 1000.0
        pred_pert, _ = run_arima_fit_and_predict(
            full_target_series=y_pert,
            train_end_exclusive=train_end,
            eval_indices=eval_idx,
            horizon_steps=h,
            candidate_orders=[[1, 0, 1]],
            fixed_order=(1, 0, 1),
        )
        assert np.array_equal(pred_orig, pred_pert), (
            f"ARIMA leakage detected at h={h}: forecast changed when perturbing incomplete targets > {last_completed}"
        )


