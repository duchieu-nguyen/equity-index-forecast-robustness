"""Atomic file I/O helpers and SHA-256 integrity utilities."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch
import yaml


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: str | Path, writer: Callable[[Path], None]) -> Path:
    """Write to a temporary file in the same directory and atomically replace target."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        writer(tmp)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return target


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """Atomically write strict JSON (rejecting NaN/Infinity)."""
    def _write(tmp: Path) -> None:
        text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, default=str)
        tmp.write_text(text + "\n", encoding="utf-8")

    return atomic_write(path, _write)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_yaml_atomic(path: str | Path, payload: Any) -> Path:
    def _write(tmp: Path) -> None:
        text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        tmp.write_text(text, encoding="utf-8")

    return atomic_write(path, _write)


def write_text_atomic(path: str | Path, text: str) -> Path:
    return atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def write_csv_atomic(path: str | Path, df: pd.DataFrame) -> Path:
    """Atomically write CSV without rounding floats."""
    return atomic_write(path, lambda tmp: df.to_csv(tmp, index=False))


def write_parquet_atomic(path: str | Path, df: pd.DataFrame) -> Path:
    """Atomically write Parquet using pyarrow engine."""
    return atomic_write(path, lambda tmp: df.to_parquet(tmp, index=False, engine="pyarrow"))


def save_torch_atomic(path: str | Path, obj: Any) -> Path:
    """Atomically save a PyTorch checkpoint."""
    return atomic_write(path, lambda tmp: torch.save(obj, tmp))

