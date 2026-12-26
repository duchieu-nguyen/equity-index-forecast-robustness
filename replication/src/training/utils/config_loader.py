"""Centralized YAML configuration loading, validation, and hashing."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def get_repo_root() -> Path:
    """Resolve replication directory relative to this module (no hardcoded paths)."""
    return Path(__file__).resolve().parents[3]


def resolve_path(path_str: str | Path, repo_root: Path | None = None) -> Path:
    """Resolve a path relative to the replication directory, enforcing workspace isolation."""
    root = (repo_root or get_repo_root()).resolve()
    p = Path(path_str)
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Workspace isolation violation: '{resolved}' is outside replication directory '{root}'."
        ) from exc
    return resolved


def compute_dict_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash of a JSON-serializable dictionary."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config(config_path: str | Path, repo_root: Path | None = None) -> dict[str, Any]:
    """Load and validate a Training Pipeline V3 YAML configuration."""
    root = (repo_root or get_repo_root()).resolve()
    cfg_file = resolve_path(config_path, root)
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config structure in {cfg_file}")

    # Validate critical isolation and from-scratch invariants
    if cfg.get("allow_warm_start_from_old_checkpoints", False):
        raise ValueError("Warm starting from old checkpoints is strictly forbidden in V3.")

    out_root = str(cfg["paths"]["output_root"]).replace("\\", "/")
    if "sequence_v2" in out_root or "backup" in out_root:
        raise ValueError(f"Output root '{out_root}' must not overwrite legacy directories.")

    if cfg.get("mode") == "smoke" and out_root.rstrip("/") == "results/training_v3":
        raise ValueError("Smoke-test output_root must be isolated from production results/training_v3.")

    # Compute deterministic config hash BEFORE injecting runtime paths
    cfg_copy = copy.deepcopy(cfg)
    cfg_hash = compute_dict_hash(cfg_copy)

    cfg["_meta"] = {
        "repo_root": str(root),
        "config_path": str(cfg_file.relative_to(root).as_posix()),
        "config_hash": cfg_hash,
    }
    return cfg


def ensure_output_dirs(cfg: dict[str, Any], repo_root: Path | None = None) -> dict[str, Path]:
    """Create and return standardized V3 output subdirectories."""
    root = Path(cfg["_meta"]["repo_root"]) if "_meta" in cfg else (repo_root or get_repo_root())
    out_root = resolve_path(cfg["paths"]["output_root"], root)
    subdirs = [
        "audit",
        "manifests",
        "configurations",
        "tuning",
        "validation",
        "holdout",
        "multiseed",
        "ablation",
        "benchmarks",
        "predictions",
        "checkpoints",
        "histories",
        "logs",
    ]
    dirs = {"root": out_root}
    out_root.mkdir(parents=True, exist_ok=True)
    for name in subdirs:
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        dirs[name] = d
    return dirs

