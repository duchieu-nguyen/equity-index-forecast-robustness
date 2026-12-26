"""Determinism, seeding, and environment metadata capture."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import torch


TRACKED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "xgboost",
    "statsmodels",
    "torch",
    "optuna",
    "pyarrow",
    "PyYAML",
    "filelock",
]


def set_deterministic_seed(seed: int, deterministic_torch: bool = True) -> dict[str, Any]:
    """Seed Python, NumPy, PyTorch, and CUDA; return seed record."""
    seed_int = int(seed)
    random.seed(seed_int)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    cuda_seeded = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_int)
        torch.cuda.manual_seed_all(seed_int)
        cuda_seeded = True
    sdpa_math_only = False
    if deterministic_torch:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Disable nondeterministic CUDA SDPA kernels (Flash / Memory-Efficient / cuDNN)
        # so Transformer attention uses the deterministic math SDPA backend without altering architecture.
        if torch.cuda.is_available() and hasattr(torch.backends, "cuda"):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            sdpa_math_only = True
        # Avoid hard crash on ops without deterministic CUDA kernels while documenting
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    return {
        "python_seed": seed_int,
        "numpy_seed": seed_int,
        "torch_seed": seed_int,
        "cuda_seed": seed_int if cuda_seeded else None,
        "dataloader_generator_seed": seed_int,
        "deterministic_torch": bool(deterministic_torch),
        "sdpa_math_only": bool(sdpa_math_only),
    }


def make_dataloader_generator(seed: int) -> torch.Generator:
    """Create a seeded PyTorch CPU Generator for DataLoader determinism."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def resolve_device(device_setting: str = "auto") -> torch.device:
    """Resolve compute device from config ('auto', 'cuda', 'cpu')."""
    if device_setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device_setting)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested in config but no CUDA device is available.")
    return dev


def get_git_commit(repo_root: Path) -> str | None:
    """Return current git HEAD hash if available."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def capture_environment_metadata(repo_root: Path) -> dict[str, Any]:
    """Capture full software, hardware, and git provenance for manifests."""
    pkg_versions: dict[str, str | None] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            pkg_versions[pkg] = version(pkg)
        except PackageNotFoundError:
            pkg_versions[pkg] = None

    gpu_info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "device_count": torch.cuda.device_count(),
                "device_name": torch.cuda.get_device_name(0),
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "total_vram_gb": round(props.total_memory / (1024**3), 2),
            }
        )

    return {
        "python_version": sys.version,
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_commit": get_git_commit(repo_root),
        "packages": pkg_versions,
        "gpu": gpu_info,
        "nondeterminism_notes": (
            "torch.use_deterministic_algorithms(True, warn_only=True) and "
            "cudnn.deterministic=True are enabled. Residual floating-point "
            "nondeterminism may still arise in certain CUDA atomic reductions "
            "(e.g., backward pass of Conv1d/LayerNorm/MultiheadAttention) and "
            "multi-threaded XGBoost histogram aggregation."
        ),
    }
