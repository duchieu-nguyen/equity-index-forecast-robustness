"""CLI entrypoint for Statistical Evaluation Pipeline V3.

Strictly independent of training code, PyTorch, Optuna, and model checkpoints.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .config import load_config, resolve_path
from .reporting.audit_inventory import export_method_inventory
from .runner import ALL_COMPONENTS, compare_with_legacy_v2, run_evaluation_pipeline


def _parse_list(val: Optional[str]) -> Optional[List[str]]:
    if not val:
        return None
    return [x.strip() for x in val.split(",") if x.strip()]


def _parse_int_list(val: Optional[str]) -> Optional[List[int]]:
    if not val:
        return None
    return [int(x.strip()) for x in val.split(",") if x.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation_v3.cli",
        description="Statistical Evaluation Pipeline V3 (independent of training pipeline).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. validate-inputs
    p_val = sub.add_parser("validate-inputs", help="Validate prediction schema, alignment, and benchmark consistency.")
    p_val.add_argument("--config", default="configs/evaluation_v3/production.yaml")

    # 2. run
    p_run = sub.add_parser("run", help="Run full or partial statistical evaluation pipeline.")
    p_run.add_argument("--config", default="configs/evaluation_v3/production.yaml")
    p_run.add_argument(
        "--components",
        default=None,
        help=f"Comma-separated subset of: {','.join(ALL_COMPONENTS)}",
    )
    p_run.add_argument("--models", default=None, help="Optional comma-separated models filter.")
    p_run.add_argument("--horizons", default=None, help="Optional comma-separated horizons filter.")
    p_run.add_argument("--seeds", default=None, help="Optional comma-separated neural seeds filter.")
    p_run.add_argument("--force-rerun", action="store_true", help="Ignore component checkpoints and recompute from scratch.")

    # 3. reproduce-v2
    p_v2 = sub.add_parser("reproduce-v2", help="Run legacy V2 reproduction & regression comparison.")
    p_v2.add_argument("--config", default="configs/evaluation_v3/legacy_v2_repro.yaml")

    # 4. export-inventory
    p_inv = sub.add_parser("export-inventory", help="Export statistical_method_inventory.csv.")
    p_inv.add_argument("--output-dir", default="results/evaluation_v3/audit")

    args = parser.parse_args(argv)

    if args.command == "export-inventory":
        out = export_method_inventory(resolve_path(args.output_dir))
        print(f"Exported method inventory: {out}")
        return 0

    if args.command == "validate-inputs":
        cfg = load_config(args.config)
        res = run_evaluation_pipeline(cfg, components=["validate"])
        vs = res["validation_summary"]
        print(f"Validation complete: PASS={vs['n_pass']} WARN={vs['n_warn']} FAIL={vs['n_fail']} (rows={vs['n_holdout_rows']}, origins={vs['n_common_origins']})")
        return 0 if vs["passed"] else 1

    if args.command == "reproduce-v2":
        cfg = load_config(args.config)
        res = run_evaluation_pipeline(cfg, components=["validate", "reference", "h1", "h2", "h3", "multiseed"])
        cmp_df = compare_with_legacy_v2(res, cfg)
        print(cmp_df.to_string(index=False))
        return 0

    if args.command == "run":
        cfg = load_config(args.config)
        comps = _parse_list(args.components)
        res = run_evaluation_pipeline(
            cfg,
            components=comps,
            models_filter=_parse_list(args.models),
            horizons_filter=_parse_list(args.horizons),
            seeds_filter=_parse_int_list(args.seeds),
            force_rerun=bool(args.force_rerun),
        )
        m = res["manifest"]
        print(
            f"Evaluation V3 completed in {m['elapsed_seconds']}s | mode={m['mode']} | "
            f"tasks={m['completed_tasks']} | resumed_skipped={m.get('skipped_resumed_tasks', [])}"
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

