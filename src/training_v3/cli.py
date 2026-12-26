"""
Unified CLI for Training Pipeline V3.

Examples:
  python -m src.training_v3.cli audit --config configs/training_v3/production.yaml
  python -m src.training_v3.cli dry-run --config configs/training_v3/production.yaml
  python -m src.training_v3.cli run --config configs/training_v3/smoke.yaml
  python -m src.training_v3.cli run --config configs/training_v3/production.yaml --models LSTM --horizons 1D 5D
  python -m src.training_v3.cli validate-artifacts --config configs/training_v3/production.yaml
"""

from __future__ import annotations

import argparse
import json
import sys

from .experiments.job_manager import compute_dry_run_plan
from .experiments.runner import execute_pipeline
from .utils.config_loader import load_config
from .validation.artifact_validator import validate_exported_artifacts
from .validation.leakage_audit import run_full_data_and_leakage_audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Training Pipeline V3 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--config",
            default="configs/training_v3/production.yaml",
            help="Path to YAML config relative to repo root.",
        )

    p_audit = sub.add_parser("audit", help="Run data integrity and leakage audit.")
    _add_common(p_audit)

    p_dry = sub.add_parser("dry-run", help="Compute exact job counts, trials, and dependencies.")
    _add_common(p_dry)

    p_run = sub.add_parser("run", help="Execute training pipeline stages.")
    _add_common(p_run)
    p_run.add_argument(
        "--stages",
        nargs="+",
        choices=["audit", "validation", "holdout", "ablation", "benchmarks", "export", "validate"],
        default=None,
        help="Subset of stages to run (default: all stages).",
    )
    p_run.add_argument("--models", nargs="+", default=None, help="Filter specific models.")
    p_run.add_argument("--horizons", nargs="+", default=None, help="Filter specific horizons.")
    p_run.add_argument("--seeds", nargs="+", type=int, default=None, help="Filter specific seeds.")
    p_run.add_argument("--rerun-failed", action="store_true", help="Rerun previously failed jobs from scratch.")
    p_run.add_argument("--force-rerun", action="store_true", help="Force rerun from scratch ignoring completed jobs.")
    p_run.add_argument("--continue-on-error", action="store_true", help="Continue batch if an individual job fails.")

    p_export = sub.add_parser("export", help="Aggregate completed jobs and export prediction store.")
    _add_common(p_export)

    p_val = sub.add_parser("validate-artifacts", help="Validate exported Parquet/CSV store and checksums.")
    _add_common(p_val)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "audit":
        res = run_full_data_and_leakage_audit(cfg)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "dry-run":
        plan = compute_dry_run_plan(cfg)
        print(json.dumps(plan, indent=2))
        return 0

    if args.command == "run":
        res = execute_pipeline(
            cfg,
            stages=args.stages,
            models_filter=args.models,
            horizons_filter=args.horizons,
            seeds_filter=args.seeds,
            rerun_failed=args.rerun_failed,
            force_rerun=args.force_rerun,
            continue_on_error=args.continue_on_error,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "export":
        res = execute_pipeline(cfg, stages=["export"])
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "validate-artifacts":
        res = validate_exported_artifacts(cfg)
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())

