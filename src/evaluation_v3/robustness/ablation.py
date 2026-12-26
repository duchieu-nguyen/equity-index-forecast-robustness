"""Feature-Group Ablation Evaluation (Section 12).

Verifies exact pairing between ablated and full-feature predictions:
- Same evaluation dates, forecast horizons, targets, benchmark, and seed.
- Computes Delta OOS R2 = R2_ablated - R2_full (reported both decimal and pp).
- Flags constant-prediction models (e.g. single-leaf XGBoost) explicitly.
- Labels LSTM primary ablation as conditional on reference seed 42.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..metrics.accuracy import compute_accuracy_metrics


def evaluate_ablation(
    holdout_df: pd.DataFrame,
    ablation_df: Optional[pd.DataFrame],
    models: List[str],
    horizons: List[str],
    reference_seed: int = 42,
    full_feature_set: str = "Full_Model",
    experiment_registry: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    if ablation_df is None or ablation_df.empty:
        return pd.DataFrame()

    # Map experiment_id -> paired_full_experiment_id if available in Training V3 manifest
    parent_map: Dict[str, str] = {}
    if experiment_registry is not None and not experiment_registry.empty:
        if "experiment_id" in experiment_registry.columns and "paired_full_experiment_id" in experiment_registry.columns:
            for _, r in experiment_registry.dropna(subset=["paired_full_experiment_id"]).iterrows():
                parent_map[str(r["experiment_id"])] = str(r["paired_full_experiment_id"])

    rows: List[Dict[str, Any]] = []
    for (m, hz, fset, sd), grp in ablation_df.groupby(["model", "horizon", "feature_set", "seed"], dropna=False):
        if m not in models or hz not in horizons:
            continue
        grp = grp.sort_values("forecast_origin")
        exp_id = str(grp["experiment_id"].iloc[0])
        paired_id = parent_map.get(exp_id)

        # Locate exact paired full-feature run
        if paired_id:
            full_g = holdout_df[holdout_df["experiment_id"] == paired_id].sort_values("forecast_origin")
        else:
            mask = (holdout_df["model"] == m) & (holdout_df["horizon"] == hz) & (holdout_df["feature_set"] == full_feature_set)
            if pd.notna(sd):
                mask = mask & (holdout_df["seed"] == int(sd))
            else:
                mask = mask & holdout_df["is_reference"]
            full_g = holdout_df[mask].sort_values("forecast_origin")

        if full_g.empty:
            rows.append({
                "model": m,
                "horizon": hz,
                "feature_set": fset,
                "seed": int(sd) if pd.notna(sd) else None,
                "ablation_experiment_id": exp_id,
                "paired_full_experiment_id": paired_id,
                "status": "missing_paired_full_model",
            })
            continue

        # Verify identical forecast origins, y_true, y_hm
        merged = grp[["forecast_origin", "y_true", "y_pred", "y_hm"]].merge(
            full_g[["forecast_origin", "y_true", "y_pred", "y_hm", "experiment_id"]],
            on="forecast_origin",
            suffixes=("_abl", "_full"),
            how="inner",
        )
        origins_match = (len(merged) == len(grp) == len(full_g))
        ytrue_match = bool(np.max(np.abs(merged["y_true_abl"] - merged["y_true_full"])) <= 1e-12) if len(merged) else False
        yhm_match = bool(np.max(np.abs(merged["y_hm_abl"] - merged["y_hm_full"])) <= 1e-12) if len(merged) else False

        m_abl = compute_accuracy_metrics(
            merged["y_true_abl"].to_numpy(),
            merged["y_pred_abl"].to_numpy(),
            merged["y_hm_abl"].to_numpy(),
        )
        m_full = compute_accuracy_metrics(
            merged["y_true_full"].to_numpy(),
            merged["y_pred_full"].to_numpy(),
            merged["y_hm_full"].to_numpy(),
        )

        delta_r2 = float(m_abl["oos_r2"] - m_full["oos_r2"])
        is_const_abl = bool(m_abl["forecast_std"] <= 1e-12)
        is_const_full = bool(m_full["forecast_std"] <= 1e-12)

        rows.append({
            "model": m,
            "horizon": hz,
            "feature_set": fset,
            "seed": int(sd) if pd.notna(sd) else None,
            "ablation_experiment_id": exp_id,
            "paired_full_experiment_id": str(merged["experiment_id"].iloc[0]) if len(merged) else paired_id,
            "n_origins": int(len(merged)),
            "origins_exact_match": origins_match,
            "y_true_exact_match": ytrue_match,
            "y_hm_exact_match": yhm_match,
            "oos_r2_full": m_full["oos_r2"],
            "oos_r2_ablated": m_abl["oos_r2"],
            "delta_oos_r2": delta_r2,
            "delta_oos_r2_pp": delta_r2 * 100.0,
            "rmse_full": m_full["rmse"],
            "rmse_ablated": m_abl["rmse"],
            "is_constant_pred_full": is_const_full,
            "is_constant_pred_ablated": is_const_abl,
            "seed_condition_note": (
                f"conditional_on_reference_seed_{reference_seed}" if m == "LSTM" and pd.notna(sd) and int(sd) == int(reference_seed)
                else ("fixed_seed" if pd.notna(sd) else "deterministic")
            ),
            "status": "ok" if (origins_match and ytrue_match and yhm_match) else "alignment_mismatch",
        })

    return pd.DataFrame(rows)

