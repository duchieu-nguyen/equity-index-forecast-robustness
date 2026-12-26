"""Mathematical unit tests covering all Section 16 edge cases and reference checks."""

from __future__ import annotations

import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.evaluation.bootstrap.mbb import (
    bootstrap_empirical_pvalues,
    draw_moving_block_indices,
    vectorized_bartlett_hac_wald,
)
from src.evaluation.inference.dm_and_da import diebold_mariano_hln, excess_da_test
from src.evaluation.inference.h1_horizon import build_contrast_matrix, build_synchronized_matrix
from src.evaluation.inference.h3_stability import run_h3_calendar_blocks
from src.evaluation.inference.hac_wald import newey_west_covariance, wald_test
from src.evaluation.inference.holm import holm_bonferroni
from src.evaluation.metrics.accuracy import compute_accuracy_metrics, compute_regime_metrics
from src.evaluation.robustness.multiseed import build_seed_panel
from src.evaluation.robustness.non_overlapping import evaluate_non_overlapping
from src.evaluation.validation.input_validator import validate_evaluation_inputs
from src.evaluation.io.loader import EvaluationDataset


def test_independence_no_training_or_torch_imports():
    """Evaluation V3 must never import torch, optuna, or src.training."""
    # Other suites import torch during test collection. Inspect a fresh interpreter.
    probe = """
import importlib
import pkgutil
import sys
import src.evaluation as evaluation

for module in pkgutil.walk_packages(evaluation.__path__, evaluation.__name__ + "."):
    importlib.import_module(module.name)
for name in ("torch", "optuna", "src.training"):
    if name in sys.modules:
        raise RuntimeError(f"Forbidden dependency in evaluation: {name}")
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_accuracy_edge_cases():
    y = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    bench = np.zeros_like(y)

    # 1. Perfect forecast -> OOS R2 = 1.0, RMSE = 0, MAE = 0, DA = 1.0
    m_perf = compute_accuracy_metrics(y, y, bench)
    assert np.isclose(m_perf["oos_r2"], 1.0)
    assert np.isclose(m_perf["rmse"], 0.0)
    assert np.isclose(m_perf["mae"], 0.0)
    assert np.isclose(m_perf["da"], 1.0)
    assert m_perf["identity_abs_error"] < 1e-12

    # 2. Forecast equal to benchmark -> OOS R2 = 0.0, mean_d = 0.0
    m_eq = compute_accuracy_metrics(y, bench, bench)
    assert np.isclose(m_eq["oos_r2"], 0.0)
    assert np.isclose(m_eq["mean_d"], 0.0)
    assert m_eq["identity_abs_error"] < 1e-12

    # 3. Constant forecast -> forecast_std = 0, corr = NaN
    m_const = compute_accuracy_metrics(y, np.full_like(y, 0.005), bench)
    assert np.isclose(m_const["forecast_std"], 0.0)
    assert np.isnan(m_const["forecast_target_corr"])

    # 4. Negative OOS R2 -> worse than benchmark
    m_neg = compute_accuracy_metrics(y, -2.0 * y, bench)
    assert m_neg["oos_r2"] < 0.0
    assert m_neg["identity_abs_error"] < 1e-12

    # 5. Zero denominator (y == bench) -> NaN OOS R2 + explicit status
    m_zero = compute_accuracy_metrics(bench, np.full_like(bench, 0.01), bench)
    assert np.isnan(m_zero["oos_r2"])
    assert m_zero["status"] == "zero_benchmark_sse"


def test_wald_known_statistic_and_singular_covariance():
    # Known 2-df Wald statistic: theta = [2, 3], cov = diag(1, 4), H0: theta = 0 -> W = 4/1 + 9/4 = 6.25
    theta = np.array([2.0, 3.0])
    cov = np.diag([1.0, 4.0])
    wt = wald_test(theta, cov)
    assert wt["status"] == "ok"
    assert np.isclose(wt["stat"], 6.25)
    assert wt["df"] == 2 and wt["effective_df"] == 2
    assert np.isclose(wt["pvalue"], stats.chi2.sf(6.25, df=2))

    # Singular covariance must NOT silently fabricate a full-rank Wald p-value
    cov_sing = np.array([[1.0, 1.0], [1.0, 1.0]])
    wt_s = wald_test(theta, cov_sing)
    assert wt_s["status"] == "singular_covariance"
    assert np.isnan(wt_s["pvalue"])
    assert wt_s["is_full_rank"] is False

    # Near-zero covariance
    cov_zero = np.zeros((2, 2))
    wt_z = wald_test(theta, cov_zero)
    assert wt_z["status"] == "singular_covariance"
    assert np.isnan(wt_z["pvalue"])


def test_holm_matches_statsmodels_and_handles_nan():
    pvals = np.array([0.004, 0.02, 0.015, 0.5, 0.001, 0.08, 0.2, 0.03])
    adj, rej = holm_bonferroni(pvals, alpha=0.05)
    sm_rej, sm_adj, _, _ = multipletests(pvals, alpha=0.05, method="holm")
    assert np.allclose(adj, sm_adj, atol=1e-12)
    assert np.array_equal(rej, sm_rej)

    # NaN in family: must preserve full m=4 conservative multiplier and NOT contaminate valid entries
    p_nan = np.array([0.01, np.nan, 0.02, 0.5])
    adj_n, rej_n = holm_bonferroni(p_nan, alpha=0.05)
    assert np.isclose(adj_n[0], 0.04)  # 0.01 * 4 = 0.04 (NOT 0.01 * 3)
    assert np.isnan(adj_n[1])
    assert not rej_n[1]
    assert np.isclose(adj_n[2], 0.06)  # 0.02 * 3 = 0.06
    assert rej_n[0] and not rej_n[2]


def test_dm_and_excess_da_diagnostics():
    rng = np.random.default_rng(123)
    T = 200
    y = rng.normal(0.001, 0.02, size=T)
    bench = np.zeros(T)

    # Positive loss differential (better model)
    p_good = 0.5 * y
    dm_pos = diebold_mariano_hln(y, p_good, bench, horizon_days=1)
    assert dm_pos["test_status"] == "ok"
    assert dm_pos["mean_d"] > 0.0 and dm_pos["dm_stat_hln"] > 0.0 and dm_pos["raw_p"] < 0.01

    # Negative loss differential (worse model)
    p_bad = -1.0 * y
    dm_neg = diebold_mariano_hln(y, p_bad, bench, horizon_days=1)
    assert dm_neg["test_status"] == "ok"
    assert dm_neg["mean_d"] < 0.0 and dm_neg["dm_stat_hln"] < 0.0 and dm_neg["raw_p"] > 0.99

    # Identical forecasts -> flagged explicitly, NOT fabricated p=1.0
    dm_id = diebold_mariano_hln(y, bench, bench, horizon_days=5)
    assert dm_id["test_status"] == "identical_forecasts"
    assert np.isnan(dm_id["raw_p"])

    # Excess DA identical directional predictions (all positive forecasts == naive positive)
    eda_id = excess_da_test(y, np.full(T, 0.005), bandwidth=0)
    assert eda_id["test_status"] == "identical_to_naive_positive"
    assert np.isnan(eda_id["raw_p"])


def test_bootstrap_reproducibility_and_pvalues():
    idx1 = draw_moving_block_indices(T=100, block_length=10, n_boot=50, seed=777)
    idx2 = draw_moving_block_indices(T=100, block_length=10, n_boot=50, seed=777)
    assert np.array_equal(idx1, idx2)
    assert idx1.shape == (50, 100)
    assert idx1.min() >= 0 and idx1.max() < 100

    p_fin = bootstrap_empirical_pvalues(0, 4999, convention="finite_mc")
    assert np.isclose(p_fin["pvalue"], 1.0 / 5000.0)
    assert np.isclose(p_fin["pvalue_legacy"], 0.0)


def test_regime_normalization_distinction():
    dates = pd.date_range("2021-01-01", periods=60, freq="B")
    rng = np.random.default_rng(7)
    y = rng.normal(0.0, 0.01, size=60)
    y[40:] *= 4.0  # High vol regime has 16x larger variance
    p = 0.2 * y
    hm = np.zeros(60)
    reg = np.array(["Low"] * 20 + ["Normal"] * 20 + ["High"] * 20)
    df = pd.DataFrame({"forecast_origin": dates, "y_true": y, "y_pred": p, "y_hm": hm, "regime_20_33_67": reg})
    full_mse = float(np.mean((y - hm) ** 2))
    reg_df = compute_regime_metrics(df, "regime_20_33_67", full_bench_mse=full_mse)
    # Within-regime OOS R2 uses local MSE_hm, whereas within-regime mean_norm_skill uses full MSE_hm -> must differ!
    high_row = reg_df[reg_df["regime"] == "High"].iloc[0]
    assert not np.isclose(high_row["within_regime_oos_r2"], high_row["within_regime_mean_norm_skill"])


def test_calendar_boundary_and_seed_panel_construction():
    dates = pd.date_range("2020-11-02", periods=90, freq="B")
    blocks = ["2020-11-12"] * 30 + ["2021-2022"] * 30 + ["2023-2024"] * 30
    rng = np.random.default_rng(99)
    panel = pd.DataFrame({
        "model": ["Ridge"] * 90,
        "horizon": ["1D"] * 90,
        "forecast_origin": dates,
        "y_true": rng.normal(0, 0.01, 90),
        "y_pred": rng.normal(0, 0.01, 90),
        "y_hm": np.zeros(90),
        "calendar_block": blocks,
    })
    res = run_h3_calendar_blocks(
        panel_df=panel,
        sample_label="holdout",
        target_blocks=["2021-2022", "2023-2024"],
        models=["Ridge"],
        horizons=["1D"],
        bandwidths=[5],
    )
    assert len(res) == 1
    assert int(res["n_excluded_origins"].iloc[0]) == 30
    assert int(res["n_origins_tested"].iloc[0]) == 60

    # Seed panel construction must keep conventional models fixed + select requested neural seed
    df_h = pd.DataFrame({
        "model": ["Ridge", "LSTM", "LSTM"],
        "seed": pd.array([42, 42, 101], dtype="Int64"),
        "is_reference": [True, True, False],
    })
    p101 = build_seed_panel(df_h, seed=101, conventional_models=["Ridge"], neural_models=["LSTM"])
    assert len(p101) == 2
    assert set(p101["model"]) == {"Ridge", "LSTM"}
    assert int(p101[p101["model"] == "LSTM"]["seed"].iloc[0]) == 101


def test_non_overlapping_offsets_and_small_sample_flag():
    dates = pd.date_range("2021-01-01", periods=100, freq="B")
    rng = np.random.default_rng(5)
    df = pd.DataFrame({
        "model": ["Ridge"] * 100,
        "horizon": ["20D"] * 100,
        "forecast_origin": dates,
        "y_true": rng.normal(0, 0.02, 100),
        "y_pred": rng.normal(0, 0.01, 100),
        "y_hm": np.zeros(100),
    })
    off_df, sum_df = evaluate_non_overlapping(df, ["Ridge"], ["20D"], {"20D": 20}, small_sample_threshold=25)
    assert len(off_df) == 20  # all offsets 0..19
    assert bool(sum_df["limited_independent_info_flag"].iloc[0]) is True


def test_input_validator_detects_duplicates_unsorted_and_nan(tmp_path):
    dates = pd.date_range("2021-01-01", periods=4, freq="B")
    # Deliberately unsorted + duplicate + NaN
    bad_df = pd.DataFrame({
        "run_id": ["r1"] * 4,
        "experiment_id": ["e1"] * 4,
        "experiment_type": ["holdout"] * 4,
        "model": ["Ridge"] * 4,
        "horizon": ["1D"] * 4,
        "seed": pd.array([42] * 4, dtype="Int64"),
        "fold": [0] * 4,
        "forecast_origin": [dates[1], dates[0], dates[0], dates[3]],
        "target_end_date": [dates[2], dates[1], dates[1], dates[3]],  # last violates > origin
        "y_true": [0.01, 0.02, 0.02, 0.03],
        "y_pred": [0.01, np.nan, 0.02, 0.03],
        "y_hm": [0.0] * 4,
        "y_zero": [0.0] * 4,
        "regime_20_33_67": ["Normal"] * 4,
        "regime_10_33_67": ["Normal"] * 4,
        "regime_60_33_67": ["Normal"] * 4,
        "regime_20_25_75": ["Normal"] * 4,
        "regime_20_20_80": ["Normal"] * 4,
        "calendar_block": ["2021-2022"] * 4,
        "feature_set": ["Full_Model"] * 4,
        "is_reference": [True] * 4,
        "config_hash": ["abc"] * 4,
        "dataset_hash": ["def"] * 4,
    })
    ds = EvaluationDataset(input_format="v3_parquet", schema_version="1.0", holdout=bad_df)
    cfg = {
        "mode": "production",
        "schema_version": "1.0",
        "research_design": {
            "models": ["Ridge"],
            "conventional_models": ["Ridge"],
            "neural_models": [],
            "horizons": ["1D"],
            "neural_seeds": [],
            "expected_candidate_holdout_rows": 4,
        },
        "inference": {"h2_regimes": {"all_regime_cols": ["regime_20_33_67"]}},
    }
    res = validate_evaluation_inputs(ds, cfg, tmp_path, strict=False)
    failed = {c["check"] for c in res["checks"] if c["status"] == "FAIL"}
    assert "holdout_no_duplicate_keys" in failed
    assert "holdout_no_nan_inf" in failed
    assert "chronological_sorting" in failed
    assert "target_end_date_after_origin" in failed

