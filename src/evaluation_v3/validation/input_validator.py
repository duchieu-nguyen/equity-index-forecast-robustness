"""Comprehensive input data validation (Section 4 of Evaluation V3 spec).

Exports:
- audit/prediction_integrity.csv
- audit/alignment_report.md
- audit/missing_predictions.csv
- audit/benchmark_consistency.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ..config import atomic_write_csv, atomic_write_text
from ..io.loader import EvaluationDataset, REQUIRED_BENCHMARK_COLUMNS, REQUIRED_CANDIDATE_COLUMNS

NATURAL_KEY = [
    "experiment_type",
    "model",
    "horizon",
    "seed",
    "fold",
    "feature_set",
    "forecast_origin",
]


def _check_finite(df: pd.DataFrame, cols: List[str]) -> int:
    total = 0
    for c in cols:
        if c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            total += int(np.sum(~np.isfinite(vals)))
    return total


def validate_evaluation_inputs(
    ds: EvaluationDataset,
    cfg: Dict[str, Any],
    audit_dir: Path,
    strict: bool = True,
) -> Dict[str, Any]:
    audit_dir.mkdir(parents=True, exist_ok=True)
    rd = cfg["research_design"]
    expected_models = set(rd["models"])
    expected_horizons = set(rd["horizons"])
    expected_seeds = set(rd["neural_seeds"])
    neural_models = set(rd["neural_models"])
    conv_models = set(rd["conventional_models"])

    checks: List[Dict[str, Any]] = []
    missing_rows: List[Dict[str, Any]] = []
    bench_rows: List[Dict[str, Any]] = []

    def _add(name: str, passed: bool, detail: str, severity: str = "ERROR") -> None:
        checks.append({
            "check": name,
            "status": "PASS" if passed else ("WARN" if severity == "WARN" else "FAIL"),
            "severity": severity,
            "detail": detail,
        })

    h = ds.holdout
    # 1. Schema version & required columns
    _add(
        "schema_version",
        ds.schema_version == str(cfg.get("schema_version", "1.0")),
        f"observed={ds.schema_version}, expected={cfg.get('schema_version')}",
    )
    missing_cols = [c for c in REQUIRED_CANDIDATE_COLUMNS if c not in h.columns]
    _add("holdout_required_columns", len(missing_cols) == 0, f"missing={missing_cols}")

    # 2. Model names, horizons, seeds
    obs_models = set(h["model"].astype(str).unique())
    obs_horizons = set(h["horizon"].astype(str).unique())
    _add("model_names_match", obs_models == expected_models, f"observed={sorted(obs_models)}")
    _add("horizon_values_match", obs_horizons == expected_horizons, f"observed={sorted(obs_horizons)}")

    neural_h = h[h["model"].isin(neural_models)]
    obs_neural_seeds = set(neural_h["seed"].dropna().astype(int).unique())
    _add(
        "neural_seeds_match",
        obs_neural_seeds == expected_seeds,
        f"observed={sorted(obs_neural_seeds)}, expected={sorted(expected_seeds)}",
    )

    # 3. Single dataset hash & config hash consistency
    n_dhash = h["dataset_hash"].nunique(dropna=False)
    n_chash = h["config_hash"].nunique(dropna=False)
    _add("dataset_hash_consistent", n_dhash == 1, f"unique_dataset_hashes={n_dhash}")
    _add("config_hash_consistent", n_chash == 1, f"unique_config_hashes={n_chash}")

    # 4. Duplicate natural keys & NaN/Inf
    dup_key_df = h.copy()
    dup_key_df["_seed_key"] = dup_key_df["seed"].astype(str)
    n_dups = int(dup_key_df.duplicated(subset=[c if c != "seed" else "_seed_key" for c in NATURAL_KEY]).sum())
    _add("holdout_no_duplicate_keys", n_dups == 0, f"duplicate_rows={n_dups}")

    n_nonfinite = _check_finite(h, ["y_true", "y_pred", "y_hm", "y_zero"])
    _add("holdout_no_nan_inf", n_nonfinite == 0, f"non_finite_values={n_nonfinite}")

    # 5. Target-end-date strictly after forecast_origin
    bad_dates = int((h["target_end_date"] <= h["forecast_origin"]).sum())
    _add("target_end_date_after_origin", bad_dates == 0, f"violations={bad_dates}")

    # 6. Chronological sorting within each (model, horizon, seed) series
    unsorted_groups = 0
    for _, grp in h.groupby(["model", "horizon", "seed"], dropna=False, sort=False):
        if not grp["forecast_origin"].is_monotonic_increasing:
            unsorted_groups += 1
    _add("chronological_sorting", unsorted_groups == 0, f"unsorted_series={unsorted_groups}")

    # 7. Reference seed 42 not double-counted
    ref_h = h[h["is_reference"]]
    ref_dups = int(ref_h.duplicated(subset=["model", "horizon", "forecast_origin"]).sum())
    _add("reference_seed_no_double_count", ref_dups == 0, f"reference_duplicate_keys={ref_dups}")

    # 8. Expected row count
    exp_rows = int(rd.get("expected_candidate_holdout_rows", len(h)))
    _add(
        "expected_holdout_row_count",
        len(h) == exp_rows,
        f"observed={len(h)}, expected={exp_rows}",
        severity="ERROR" if cfg.get("mode") == "production" else "WARN",
    )

    # 9. Cross-model, cross-horizon, cross-seed origin alignment & realized return consistency
    origin_sets = {}
    for (m, hz, sd), grp in h.groupby(["model", "horizon", "seed"], dropna=False):
        origins = tuple(sorted(grp["forecast_origin"].unique()))
        origin_sets[(m, hz, sd)] = origins

    unique_origin_tuples = set(origin_sets.values())
    common_origins = set.intersection(*(set(v) for v in origin_sets.values())) if origin_sets else set()
    _add(
        "cross_model_horizon_seed_origin_alignment",
        len(unique_origin_tuples) == 1,
        f"distinct_origin_sets={len(unique_origin_tuples)}, common_origins={len(common_origins)}",
    )
    if len(unique_origin_tuples) > 1:
        union_origins = set.union(*(set(v) for v in origin_sets.values()))
        for (m, hz, sd), origins in origin_sets.items():
            diff = sorted(union_origins - set(origins))
            for dt in diff[:200]:
                missing_rows.append({
                    "experiment_type": "holdout",
                    "model": m,
                    "horizon": hz,
                    "seed": sd,
                    "forecast_origin": dt,
                    "reason": "missing_forecast_origin",
                })

    # Realized return & benchmark consistency across models/seeds within (horizon, forecast_origin)
    max_ytrue_diff = 0.0
    max_yhm_diff = 0.0
    max_yzero_abs = float(np.max(np.abs(h["y_zero"].to_numpy(dtype=float)))) if len(h) else 0.0
    for hz, grp in h.groupby("horizon"):
        yt_rng = grp.groupby("forecast_origin")["y_true"].agg(lambda s: float(s.max() - s.min())).max()
        yh_rng = grp.groupby("forecast_origin")["y_hm"].agg(lambda s: float(s.max() - s.min())).max()
        max_ytrue_diff = max(max_ytrue_diff, float(yt_rng))
        max_yhm_diff = max(max_yhm_diff, float(yh_rng))
        bench_rows.append({
            "horizon": hz,
            "n_origins": int(grp["forecast_origin"].nunique()),
            "max_y_true_discrepancy": float(yt_rng),
            "max_y_hm_discrepancy": float(yh_rng),
            "y_hm_mean": float(grp.drop_duplicates("forecast_origin")["y_hm"].mean()),
            "y_hm_std": float(grp.drop_duplicates("forecast_origin")["y_hm"].std()),
        })

    _add("y_true_consistency_across_models_seeds", max_ytrue_diff <= 1e-12, f"max_diff={max_ytrue_diff:.3e}")
    _add("y_hm_consistency_across_models_seeds", max_yhm_diff <= 1e-12, f"max_diff={max_yhm_diff:.3e}")
    _add("y_zero_exact_zero", max_yzero_abs <= 1e-15, f"max_abs={max_yzero_abs:.3e}")

    # 10. Regime & calendar_block consistency across models/horizons at each origin
    regime_cols = cfg["inference"]["h2_regimes"]["all_regime_cols"]
    meta_cols = [c for c in [*regime_cols, "calendar_block"] if c in h.columns]
    meta_conflicts = 0
    for c in meta_cols:
        nunique_per_origin = h.groupby("forecast_origin")[c].nunique(dropna=False)
        meta_conflicts += int((nunique_per_origin > 1).sum())
    _add("regime_and_calendar_consistency", meta_conflicts == 0, f"origin_metadata_conflicts={meta_conflicts}")

    # 11. Ablation pairing check
    if ds.ablation is not None and not ds.ablation.empty:
        abl = ds.ablation
        abl_nonfinite = _check_finite(abl, ["y_true", "y_pred", "y_hm"])
        _add("ablation_no_nan_inf", abl_nonfinite == 0, f"non_finite_values={abl_nonfinite}")
        abl_origins = set(abl["forecast_origin"].unique())
        _add(
            "ablation_origin_alignment",
            abl_origins == common_origins,
            f"ablation_origins={len(abl_origins)}, holdout_origins={len(common_origins)}",
        )
        # Verify full-model pairing exists for every (model, horizon) in ablation
        ref_pairs = set(zip(ref_h["model"].astype(str), ref_h["horizon"].astype(str)))
        abl_pairs = set(zip(abl["model"].astype(str), abl["horizon"].astype(str)))
        unpaired = sorted(abl_pairs - ref_pairs)
        _add("ablation_full_model_pairing", len(unpaired) == 0, f"unpaired={unpaired}")

    # 12. Benchmark file check
    if ds.benchmarks is not None and not ds.benchmarks.empty:
        bm = ds.benchmarks
        miss_bm_cols = [c for c in REQUIRED_BENCHMARK_COLUMNS if c not in bm.columns]
        _add("benchmark_required_columns", len(miss_bm_cols) == 0, f"missing={miss_bm_cols}")
        bm_nonfinite = _check_finite(bm, ["y_true", "y_pred"])
        _add("benchmark_no_nan_inf", bm_nonfinite == 0, f"non_finite_values={bm_nonfinite}")

        # Cross-check Fixed_Purged_HM in benchmark_predictions vs y_hm in holdout_predictions
        bm_h = bm[(bm["experiment_type"] == "holdout") & (bm["benchmark"] == "Fixed_Purged_HM")]
        if not bm_h.empty:
            ref_hm = h.drop_duplicates(["horizon", "forecast_origin"])[["horizon", "forecast_origin", "y_hm"]]
            merged = bm_h.merge(ref_hm, on=["horizon", "forecast_origin"], how="inner")
            hm_diff = float(np.max(np.abs(merged["y_pred"] - merged["y_hm"]))) if len(merged) else float("nan")
            _add(
                "benchmark_fixed_hm_matches_holdout",
                bool(np.isfinite(hm_diff) and hm_diff <= 1e-12),
                f"max_abs_diff={hm_diff:.3e}, matched_rows={len(merged)}",
                severity="ERROR" if cfg.get("mode") == "production" else "WARN",
            )

    # Export audit artifacts
    integrity_df = pd.DataFrame(checks)
    missing_df = pd.DataFrame(
        missing_rows,
        columns=["experiment_type", "model", "horizon", "seed", "forecast_origin", "reason"],
    )
    bench_df = pd.DataFrame(bench_rows)

    atomic_write_csv(integrity_df, audit_dir / "prediction_integrity.csv")
    atomic_write_csv(missing_df, audit_dir / "missing_predictions.csv")
    atomic_write_csv(bench_df, audit_dir / "benchmark_consistency.csv")

    n_fail = int((integrity_df["status"] == "FAIL").sum())
    n_warn = int((integrity_df["status"] == "WARN").sum())
    n_pass = int((integrity_df["status"] == "PASS").sum())

    md_lines = [
        "# Prediction Alignment & Input Integrity Report",
        "",
        f"- **Input format:** `{ds.input_format}` (schema `{ds.schema_version}`)",
        f"- **Holdout rows:** `{len(h):,}`",
        f"- **Common holdout forecast origins:** `{len(common_origins):,}`",
        f"- **Validation rows:** `{len(ds.validation):,}`" if ds.validation is not None else "- **Validation rows:** `N/A`",
        f"- **Ablation rows:** `{len(ds.ablation):,}`" if ds.ablation is not None else "- **Ablation rows:** `N/A`",
        f"- **Benchmark rows:** `{len(ds.benchmarks):,}`" if ds.benchmarks is not None else "- **Benchmark rows:** `N/A`",
        f"- **Checks summary:** `{n_pass} PASS`, `{n_warn} WARN`, `{n_fail} FAIL`",
        "",
        "## Check Details",
        "",
        "| Check | Status | Severity | Detail |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for row in checks:
        md_lines.append(f"| `{row['check']}` | **{row['status']}** | {row['severity']} | {row['detail']} |")
    atomic_write_text(audit_dir / "alignment_report.md", "\n".join(md_lines) + "\n")

    if strict and n_fail > 0:
        failed_names = [r["check"] for r in checks if r["status"] == "FAIL"]
        raise RuntimeError(f"Mandatory input validation failed ({n_fail} errors): {failed_names}")

    return {
        "passed": n_fail == 0,
        "n_pass": n_pass,
        "n_warn": n_warn,
        "n_fail": n_fail,
        "n_holdout_rows": int(len(h)),
        "n_common_origins": int(len(common_origins)),
        "checks": checks,
    }
