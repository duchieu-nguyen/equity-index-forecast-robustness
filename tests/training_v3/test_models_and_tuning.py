"""Model-level tests: ARIMA exact state-space filtering, XGBoost TC5 diagnostics, neural optimizer consistency, early stopping, checkpoint restoration, reproducibility, TCN receptive field."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

from src.training_v3.data.dataset import load_verified_dataset
from src.training_v3.data.splits import get_outer_splits, prepare_sequence_split
from src.training_v3.models.arima_model import forecast_arima_exact_fixed_params
from src.training_v3.models.neural_architectures import (
    VanillaTransformerRegressor,
    compute_tcn_receptive_field,
)
from src.training_v3.models.xgboost_model import compute_xgboost_tree_diagnostics
from src.training_v3.training.neural_trainer import create_optimizer, train_and_predict_neural
from src.training_v3.utils.config_loader import load_config


def test_arima_exact_filter_matches_statsmodels_h_step_forecast():
    """Verify exact closed-form ARMA(1,0,1) h-step forecast matches statsmodels.apply().forecast(h)."""
    rng = np.random.default_rng(123)
    n = 300
    eps = rng.normal(0.0, 0.02, size=n)
    y = np.zeros(n)
    mu, phi, theta = 0.005, 0.45, -0.3
    for t in range(1, n):
        y[t] = mu + phi * (y[t - 1] - mu) + eps[t] + theta * eps[t - 1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(y[:200], order=(1, 0, 1)).fit()

    for h in (1, 5, 20):
        eval_indices = np.array([220, 235, 250], dtype=int)
        fast_preds = forecast_arima_exact_fixed_params(res, y, eval_indices, horizon_steps=h)
        ref_preds = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in eval_indices:
                s = i - h
                app = res.apply(y[: s + 1])
                ref_preds.append(float(app.forecast(steps=h)[-1]))
        np.testing.assert_allclose(fast_preds, np.array(ref_preds), rtol=0, atol=1e-10)


def test_xgboost_tc5_constant_prediction_diagnostics():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 4))
    y = rng.normal(0.0, 0.01, size=200)
    # High gamma forces single-leaf constant trees (reproducing 60D diagnostic condition)
    m = XGBRegressor(n_estimators=20, max_depth=3, gamma=100.0, random_state=42, tree_method="hist")
    m.fit(X, y)
    preds = m.predict(X[:50])
    diag = compute_xgboost_tree_diagnostics(m, y, y[:50], preds, val_rmse=0.01)
    assert diag["total_trees"] == 20
    assert diag["trees_with_splits"] == 0
    assert diag["total_split_count"] == 0
    assert diag["is_constant_prediction"] is True
    assert diag["unique_predictions_tol"] == 1


def test_optimizer_consistency_and_transformer_divisibility():
    cfg = load_config("configs/training_v3/production.yaml")
    assert cfg["models"]["LSTM"]["optimizer"] == "Adam"
    assert cfg["models"]["LSTM"]["weight_decay"] == 0.0
    assert cfg["models"]["Transformer"]["optimizer"] == "AdamW"
    assert cfg["models"]["Transformer"]["weight_decay"] == 0.01
    assert cfg["models"]["TCN"]["optimizer"] == "AdamW"
    assert cfg["models"]["TCN"]["weight_decay"] == 1e-4
    assert cfg["models"]["TSMixer"]["optimizer"] == "AdamW"
    assert cfg["models"]["TSMixer"]["weight_decay"] == 1e-4

    dummy = torch.nn.Linear(4, 1)
    opt_adam = create_optimizer(dummy, "Adam", 1e-3, 0.0)
    assert isinstance(opt_adam, torch.optim.Adam) and not isinstance(opt_adam, torch.optim.AdamW)
    assert opt_adam.param_groups[0]["weight_decay"] == 0.0

    opt_adamw = create_optimizer(dummy, "AdamW", 1e-4, 0.01)
    assert isinstance(opt_adamw, torch.optim.AdamW)
    assert opt_adamw.param_groups[0]["weight_decay"] == 0.01

    with pytest.raises(ValueError, match="divisible"):
        VanillaTransformerRegressor(input_size=16, lookback=20, d_model=30, nhead=4)


def test_tcn_receptive_field_formula():
    # L=3, k=3 -> 1 + 2*(2)*(7) = 29
    assert compute_tcn_receptive_field(3, 3) == 29
    # L=4, k=5 -> 1 + 2*(4)*(15) = 121
    assert compute_tcn_receptive_field(4, 5) == 121


def test_neural_reproducibility_early_stopping_and_checkpoint_restoration():
    cfg = load_config("configs/training_v3/smoke.yaml")
    df, trading_days, _ = load_verified_dataset(cfg)
    _, tr, ev = get_outer_splits(df, folds=[5], smoke_dev_only=True, smoke_max_train_rows=250, smoke_eval_rows=20)[0]
    seq = prepare_sequence_split(tr, ev, "1D", 1, list(cfg["data"]["features"]), trading_days)

    params = {"lookback": 10, "hidden_size": 16, "num_layers": 1, "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 32}
    common = {"max_epochs": 5, "patience": 2, "grad_clip_norm": 1.0, "num_workers": 0}
    dev = torch.device("cpu")

    r1 = train_and_predict_neural("LSTM", seq, params, cfg["models"]["LSTM"], common, seed=42, device=dev)
    r2 = train_and_predict_neural("LSTM", seq, params, cfg["models"]["LSTM"], common, seed=42, device=dev)

    np.testing.assert_allclose(r1["predictions"], r2["predictions"], rtol=0, atol=1e-6)
    assert r1["best_epoch"] == r2["best_epoch"]
    assert 1 <= r1["best_epoch"] <= r1["convergence"]["stopping_epoch"] <= 5
    # Verify best_weights matches best_epoch minimum val_mse in history
    min_hist = min(h["val_mse"] for h in r1["history"])
    assert np.isclose(r1["best_val_mse"], min_hist, rtol=0, atol=1e-12)


def test_transformer_cuda_sdpa_bitwise_determinism():
    """Verify Transformer achieves exact bitwise reproducibility and zero SDPA
    nondeterminism warnings when deterministic_torch=True (math SDPA backend)."""
    import warnings
    cfg = load_config("configs/training_v3/smoke.yaml")
    df, trading_days, _ = load_verified_dataset(cfg)
    _, tr, ev = get_outer_splits(df, folds=[5], smoke_dev_only=True, smoke_max_train_rows=300, smoke_eval_rows=20)[0]
    seq = prepare_sequence_split(tr, ev, "1D", 1, list(cfg["data"]["features"]), trading_days)

    params = {
        "lookback": 20, "d_model": 32, "nhead": 4, "num_encoder_layers": 2,
        "dim_feedforward": 64, "dropout": 0.1, "learning_rate": 1e-4, "batch_size": 32,
    }
    common = {"max_epochs": 6, "patience": 7, "grad_clip_norm": 1.0, "num_workers": 0}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r1 = train_and_predict_neural("Transformer", seq, params, cfg["models"]["Transformer"], common, seed=42, device=dev, deterministic_torch=True)
        r2 = train_and_predict_neural("Transformer", seq, params, cfg["models"]["Transformer"], common, seed=42, device=dev, deterministic_torch=True)

    nd_warns = [str(w.message) for w in caught if "non-deterministic" in str(w.message).lower()]
    assert nd_warns == [], f"Unexpected nondeterminism warnings: {nd_warns}"
    assert r1["convergence"]["best_epoch"] == r2["convergence"]["best_epoch"]
    assert r1["convergence"]["stopping_epoch"] == r2["convergence"]["stopping_epoch"]
    assert [e["train_mse"] for e in r1["history"]] == [e["train_mse"] for e in r2["history"]]
    assert [e["val_mse"] for e in r1["history"]] == [e["val_mse"] for e in r2["history"]]
    assert np.array_equal(r1["predictions"], r2["predictions"])


def test_epoch_level_resume_exact_parity(tmp_path):
    """Interrupting mid-training after epoch 3 and resuming must reproduce exact weights,
    loss history, and predictions of an uninterrupted run, then clean up the temp checkpoint."""
    cfg = load_config("configs/training_v3/smoke.yaml")
    df, trading_days, _ = load_verified_dataset(cfg)
    _, tr, ev = get_outer_splits(df, folds=[5], smoke_dev_only=True, smoke_max_train_rows=250, smoke_eval_rows=20)[0]
    seq = prepare_sequence_split(tr, ev, "1D", 1, list(cfg["data"]["features"]), trading_days)

    params = {"lookback": 10, "hidden_size": 16, "num_layers": 2, "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 32}
    common = {"max_epochs": 6, "patience": 10, "grad_clip_norm": 1.0, "num_workers": 0}
    dev = torch.device("cpu")

    ref = train_and_predict_neural("LSTM", seq, params, cfg["models"]["LSTM"], common, seed=42, device=dev)

    ckpt_path = tmp_path / "epoch_resume.pt"

    def _stop_at_epoch_3(ep: int) -> None:
        if ep == 3:
            raise KeyboardInterrupt("Simulated mid-epoch interruption")

    with pytest.raises(KeyboardInterrupt):
        train_and_predict_neural(
            "LSTM", seq, params, cfg["models"]["LSTM"], common, seed=42, device=dev,
            resume_checkpoint_path=ckpt_path,
            resume_context_hash="ctx_test_epoch",
            on_epoch_end=_stop_at_epoch_3,
        )

    assert ckpt_path.is_file(), "Epoch checkpoint must persist after interruption"

    resumed = train_and_predict_neural(
        "LSTM", seq, params, cfg["models"]["LSTM"], common, seed=42, device=dev,
        resume_checkpoint_path=ckpt_path,
        resume_context_hash="ctx_test_epoch",
    )

    assert not ckpt_path.exists(), "Temp epoch checkpoint must be cleaned up after completion"
    assert len(resumed["history"]) == len(ref["history"]) == 6
    assert [e["train_mse"] for e in resumed["history"]] == [e["train_mse"] for e in ref["history"]]
    assert [e["val_mse"] for e in resumed["history"]] == [e["val_mse"] for e in ref["history"]]
    assert resumed["best_epoch"] == ref["best_epoch"]
    assert resumed["best_val_mse"] == ref["best_val_mse"]
    assert np.array_equal(resumed["predictions"], ref["predictions"])


def test_trial_level_resume_exact_parity(tmp_path):
    """Interrupting Optuna tuning after trial 2 (3/5 trials done) and resuming must reproduce
    the exact same 5-trial sequence, hyperparameters, and best_val_rmse."""
    import copy
    from src.training_v3.tuning.optuna_tuner import tune_neural_model

    cfg = copy.deepcopy(load_config("configs/training_v3/smoke.yaml"))
    cfg["models"]["neural_common"]["n_trials"] = 5
    cfg["models"]["neural_common"]["max_epochs"] = 3
    cfg["models"]["neural_common"]["patience"] = 5

    df, trading_days, _ = load_verified_dataset(cfg)
    _, tr, ev = get_outer_splits(df, folds=[5], smoke_dev_only=True, smoke_max_train_rows=220, smoke_eval_rows=20)[0]
    seq = prepare_sequence_split(tr, ev, "1D", 1, list(cfg["data"]["features"]), trading_days)
    dev = torch.device("cpu")

    for model_name in ("TCN", "LSTM"):
        ref = tune_neural_model(model_name, seq, cfg, dev)

        resume_dir = tmp_path / f"resume_{model_name}"
        job_id = f"val_{model_name}_1D_f5"
        partial_path = resume_dir / f"{job_id}_trials.partial.json"

        def _stop_after_trial_2(trial_num: int) -> None:
            if trial_num == 2:
                raise KeyboardInterrupt("Simulated mid-tuning interruption")

        with pytest.raises(KeyboardInterrupt):
            tune_neural_model(
                model_name, seq, cfg, dev,
                resume_dir=resume_dir,
                job_id=job_id,
                context_hash="ctx_test_trial",
                on_trial_end=_stop_after_trial_2,
            )

        assert partial_path.is_file(), f"Partial trials file must exist for {model_name}"

        resumed = tune_neural_model(
            model_name, seq, cfg, dev,
            resume_dir=resume_dir,
            job_id=job_id,
            context_hash="ctx_test_trial",
        )

        assert not partial_path.exists(), "Partial trials file must be cleaned up after completion"
        assert resumed["n_trials_completed"] == 5
        assert resumed["best_trial_number"] == ref["best_trial_number"]
        assert resumed["best_params"] == ref["best_params"]
        assert resumed["best_val_rmse"] == ref["best_val_rmse"]
        for t_res, t_ref in zip(resumed["trials"], ref["trials"]):
            assert t_res["trial_number"] == t_ref["trial_number"]
            assert t_res["val_rmse"] == t_ref["val_rmse"]
            assert t_res["best_epoch"] == t_ref["best_epoch"]



