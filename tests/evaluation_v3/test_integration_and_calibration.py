"""Statistical calibration smoke test (software validation) & V3 smoke integration test."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation_v3.config import load_config, resolve_path
from src.evaluation_v3.inference.h1_horizon import build_contrast_matrix
from src.evaluation_v3.inference.hac_wald import newey_west_covariance, wald_test
from src.evaluation_v3.runner import run_evaluation_pipeline


def test_software_validation_wald_null_vs_alternative_calibration():
    """Software validation exercise: verify Wald test rejects near nominal alpha under H0
    and rejects with high power under a clear H1 shift."""
    rng = np.random.default_rng(2026)
    R = build_contrast_matrix(3)
    T = 250
    n_mc = 150

    null_rej = 0
    alt_rej = 0
    for _ in range(n_mc):
        # Null: equal mean across 3 horizons
        X0 = rng.normal(0.0, 1.0, size=(T, 3))
        wt0 = wald_test(X0.mean(axis=0), newey_west_covariance(X0, bandwidth=5) / T, R=R)
        if wt0["pvalue"] < 0.05:
            null_rej += 1

        # Alternative: horizon 3 shifted by +0.45 SD
        X1 = X0.copy()
        X1[:, 2] += 0.45
        wt1 = wald_test(X1.mean(axis=0), newey_west_covariance(X1, bandwidth=5) / T, R=R)
        if wt1["pvalue"] < 0.05:
            alt_rej += 1

    null_rate = null_rej / n_mc
    alt_rate = alt_rej / n_mc
    assert 0.01 <= null_rate <= 0.15, f"Null rejection rate out of reasonable MC range: {null_rate}"
    assert alt_rate >= 0.85, f"Alternative power unexpectedly low: {alt_rate}"


def test_v3_smoke_end_to_end_integration():
    """Run full Evaluation V3 pipeline on Training V3 smoke predictions (isolated output dir)."""
    smoke_pred = resolve_path("results/training_v3_smoke/predictions/holdout_predictions.parquet")
    assert smoke_pred.exists(), "Training V3 smoke artifacts must exist for integration test."

    cfg = load_config("configs/evaluation_v3/smoke_v3.yaml")
    res = run_evaluation_pipeline(cfg)

    assert res["validation_summary"]["passed"] is True
    assert not res["reference_accuracy"].empty
    assert not res["h1_hac"].empty
    assert not res["h1_boot"].empty
    # Every volatility definition must include the non-baseline lags too.
    gw = res["h2_gw"].groupby(["regime_col", "bandwidth_spec"]).size()
    inter = res["h2_inter"].groupby(["regime_col", "bandwidth"]).size()
    coefficients = res["h2_coeffs"].groupby(["regime_col", "bandwidth"]).size()
    assert len(gw) == 5 * 3 and gw.eq(8 * 2).all()
    assert len(inter) == 5 * 2 and inter.eq(8).all()
    assert coefficients.equals(inter * 2 * 3)
    assert not res["regime_accuracy"].duplicated(["regime_col", "model", "horizon", "regime"]).any()
    assert not res["h3_fluct"].empty
    assert not res["multiseed_summary"].empty
    assert not res["ablation"].empty
    assert not res["benchmarks_main"].empty
    assert not res["non_overlapping_summary"].empty
    assert len(res["exported_tables"]) >= 10
    assert len(res["exported_figures"]) >= 5

    # Verify component-level resume: deleting h1 checkpoint re-runs ONLY h1 (+ tables/figures) and skips the rest
    h1_ckpt = resolve_path("results/evaluation_v3_smoke/manifests/checkpoints/h1.done.json")
    assert h1_ckpt.is_file()
    h1_ckpt.unlink()

    res_resume = run_evaluation_pipeline(cfg, force_rerun=False)
    skipped = set(res_resume["manifest"]["skipped_resumed_tasks"])
    assert "h1" not in skipped
    assert {"reference", "h2", "h3", "multiseed", "ablation", "benchmarks", "non_overlapping"}.issubset(skipped)
    assert h1_ckpt.is_file()
    assert len(res_resume["exported_tables"]) >= 10

