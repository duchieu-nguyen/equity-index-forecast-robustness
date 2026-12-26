"""Generates a factual, non-fabricated Markdown summary directly from evaluation outputs (Section 18)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from ..config import atomic_write_text


def write_results_summary(
    results: Dict[str, Any],
    cfg: Dict[str, Any],
    out_path: Path,
) -> Path:
    mode = cfg.get("mode", "unknown")
    lines = [
        f"# Statistical Evaluation V3 Results Summary (`mode={mode}`)",
        "",
        "> **Methodological Guardrail:** All figures below are computed directly from exported predictions. "
        "Two-sided equality rejections (H1, H2, H3) do not imply predictive superiority over HM; "
        "persistent one-sided underperformance in rolling fluctuation tests is distinguished from sign-switching instability; "
        "multi-seed summaries are conditional robustness diagnostics on a single shared holdout.",
        "",
    ]

    ref_acc = results.get("reference_accuracy")
    if isinstance(ref_acc, pd.DataFrame) and not ref_acc.empty:
        lines.append("## 1. Reference-Fit Leading Models by Horizon")
        lines.append("")
        lines.append("| Horizon | Leading Model | Reference OOS R2 (%) | Any Model > 0%? |")
        lines.append("| :--- | :--- | :---: | :---: |")
        for hz, grp in ref_acc.groupby("horizon", sort=False):
            best = grp.sort_values("oos_r2", ascending=False).iloc[0]
            any_pos = bool((grp["oos_r2"] > 0.0).any())
            lines.append(f"| {hz} | {best['model']} | {best['oos_r2']*100:.2f}% | {'Yes' if any_pos else 'No'} |")
        lines.append("")

    ref_dm = results.get("reference_dm")
    if isinstance(ref_dm, pd.DataFrame) and not ref_dm.empty:
        n_rej_h = int(ref_dm["holm_reject_within_horizon"].sum())
        n_rej_40 = int(ref_dm["holm_reject_joint_40"].sum())
        n_nonpos = int((ref_dm["test_status"] == "non_positive_variance").sum())
        lines.extend([
            "## 2. Diebold-Mariano vs Fixed Purged HM",
            f"- Holm rejections (within-horizon family of 8): **{n_rej_h}**",
            f"- Holm rejections (joint family of 40): **{n_rej_40}**",
            f"- Flagged non-positive rectangular variance cases: **{n_nonpos}**",
            "",
        ])

    for title, key, col in [
        ("3. H1 Multi-Horizon (HAC Wald)", "h1_hac", "holm_reject"),
        ("4. H1 Multi-Horizon (Synchronized Bootstrap)", "h1_boot", "holm_reject"),
        ("5. H2 GW-CPA Conditional Benchmark Parity", "h2_gw", "holm_reject"),
        ("6. H2 Horizon-Regime Interaction", "h2_inter", "holm_reject"),
        ("7. H3 Holdout Calendar-Block Stability", "h3_blocks_holdout", "holm_reject"),
        ("8. H3 Rolling Fluctuation", "h3_fluct", "holm_reject"),
    ]:
        df = results.get(key)
        if isinstance(df, pd.DataFrame) and not df.empty and col in df.columns:
            lines.append(f"## {title}")
            lines.append(f"- Total evaluated rows: **{len(df)}**; Holm rejections across all specs: **{int(df[col].sum())}**")
            lines.append("")

    ms_sum = results.get("multiseed_summary")
    if isinstance(ms_sum, pd.DataFrame) and not ms_sum.empty:
        lines.append("## 9. Multi-Seed Neural Robustness (Descriptive Conditional Summary)")
        lines.append("")
        lines.append("| Model | Horizon | Valid Seeds | Mean OOS R2 (%) | SD (%) | Positive Runs | Ref Seed 42 (%) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for _, r in ms_sum.iterrows():
            lines.append(
                f"| {r['model']} | {r['horizon']} | {int(r['n_valid_runs'])} | "
                f"{r['mean_oos_r2']*100:.2f}% | {r['sd_oos_r2']*100:.2f}% | "
                f"{int(r['positive_run_count'])}/{int(r['n_valid_runs'])} | {r['reference_oos_r2']*100:.2f}% |"
            )
        lines.append("")

    atomic_write_text(out_path, "\n".join(lines) + "\n")
    return out_path

