"""
Standardized Neural Network Trainer (Sections 5 & 6.2):
- Identical optimizer, weight_decay, MSE loss, gradient clipping (1.0), max_epochs (1000),
  and early stopping (patience=7) across tuning, validation, holdout, multi-seed, and ablation.
- Captures full per-epoch loss, learning rate, pre-clip gradient norm, peak GPU memory,
  and TC7 convergence diagnostics (early overfitting, distribution shift, intercept baseline check, etc.).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ..data.splits import (
    PreparedSequenceSplit,
    build_evaluation_sequences,
    build_training_sequences,
)
from ..models.neural_architectures import (
    build_neural_model,
    compute_tcn_receptive_field,
    count_trainable_parameters,
)
from ..utils.io_atomic import save_torch_atomic
from ..utils.logging_utils import format_duration
from ..utils.reproducibility import make_dataloader_generator, set_deterministic_seed


def create_optimizer(
    model: nn.Module,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Create the exact configured optimizer without silent overrides."""
    opt_key = str(optimizer_name).strip()
    lr = float(learning_rate)
    wd = float(weight_decay)
    if opt_key == "Adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if opt_key == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Expected 'Adam' or 'AdamW'.")


def _snapshot_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _build_epoch_resume_fingerprint(
    model_name: str,
    params: dict[str, Any],
    seed: int,
    opt_name: str,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    grad_clip: float,
    n_train: int,
    n_val: int,
    input_size: int,
    resume_context_hash: str | None,
) -> str:
    payload = {
        "model_name": model_name,
        "params": params,
        "seed": int(seed),
        "optimizer": opt_name,
        "weight_decay": float(weight_decay),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "grad_clip": float(grad_clip),
        "n_train": int(n_train),
        "n_val": int(n_val),
        "input_size": int(input_size),
        "context": resume_context_hash or "",
    }
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": None,
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device).cpu()
    return state


def _restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch_cpu") is not None:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if device.type == "cuda" and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state(state["torch_cuda"].cpu(), device)


def train_and_predict_neural(
    model_name: str,
    split: PreparedSequenceSplit,
    params: dict[str, Any],
    model_cfg: dict[str, Any],
    common_cfg: dict[str, Any],
    seed: int,
    device: torch.device,
    deterministic_torch: bool = True,
    predict_eval: bool = True,
    resume_checkpoint_path: Path | None = None,
    resume_context_hash: str | None = None,
    checkpoint_every_n_epochs: int = 1,
    on_epoch_end: Callable[[int], None] | None = None,
    logger: logging.Logger | None = None,
    progress_label: str | None = None,
) -> dict[str, Any]:
    """
    Train a single neural network from scratch with standardized early stopping,
    restore best checkpoint weights, optionally predict on split.X_eval,
    and return full TC6/TC7 diagnostics.
    """
    seed_record = set_deterministic_seed(seed, deterministic_torch=deterministic_torch)

    lookback = int(params["lookback"])
    batch_size = int(params["batch_size"])
    lr = float(params["learning_rate"])
    max_epochs = int(common_cfg["max_epochs"])
    patience = int(common_cfg["patience"])
    grad_clip = float(common_cfg["grad_clip_norm"])
    num_workers = int(common_cfg.get("num_workers", 0))
    opt_name = str(model_cfg["optimizer"])
    weight_decay = float(model_cfg["weight_decay"])

    X_tr_seq, y_tr_seq = build_training_sequences(split.X_train_inner, split.y_train_inner, lookback)
    X_va_seq = build_evaluation_sequences(split.X_inner_history, split.X_val_inner, lookback)
    y_va_arr = np.asarray(split.y_val_inner, dtype=np.float32)

    gen = make_dataloader_generator(seed)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        generator=gen,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va_seq), torch.from_numpy(y_va_arr)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    input_size = int(split.X_train_inner.shape[1])
    model = build_neural_model(model_name, input_size=input_size, params=params).to(device)
    n_params = count_trainable_parameters(model)
    optimizer = create_optimizer(model, opt_name, lr, weight_decay)
    criterion = nn.MSELoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_t = time.monotonic()
    prev_runtime_sec = 0.0
    prev_peak_gpu_mb = 0.0
    history: list[dict[str, Any]] = []
    best_val_mse = float("inf")
    best_epoch = 0
    best_weights: dict[str, torch.Tensor] | None = None
    stop_reason = "epoch_cap"
    stopping_epoch = 0
    start_epoch = 1
    nan_inf_detected = False

    ckpt_path = Path(resume_checkpoint_path) if resume_checkpoint_path is not None else None
    fingerprint = (
        _build_epoch_resume_fingerprint(
            model_name=model_name,
            params=params,
            seed=seed,
            opt_name=opt_name,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            patience=patience,
            grad_clip=grad_clip,
            n_train=len(X_tr_seq),
            n_val=len(X_va_seq),
            input_size=input_size,
            resume_context_hash=resume_context_hash,
        )
        if ckpt_path is not None
        else ""
    )

    if ckpt_path is not None and ckpt_path.is_file():
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            if (
                isinstance(ckpt, dict)
                and ckpt.get("fingerprint") == fingerprint
                and isinstance(ckpt.get("epoch"), int)
                and 1 <= int(ckpt["epoch"]) <= max_epochs
                and ckpt.get("best_weights") is not None
            ):
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                best_val_mse = float(ckpt["best_val_mse"])
                best_epoch = int(ckpt["best_epoch"])
                best_weights = ckpt["best_weights"]
                history = list(ckpt.get("history", []))
                prev_runtime_sec = float(ckpt.get("elapsed_sec", 0.0))
                prev_peak_gpu_mb = float(ckpt.get("peak_gpu_mb", 0.0))
                stopping_epoch = int(ckpt["epoch"])
                start_epoch = stopping_epoch + 1
                if isinstance(ckpt.get("rng_state"), dict):
                    _restore_rng_state(ckpt["rng_state"], device)
                if (stopping_epoch - best_epoch) >= patience:
                    stop_reason = "early_stopping"
                    start_epoch = max_epochs + 1
                if logger is not None:
                    logger.info(
                        "RESUME EPOCH %s: loaded ep=%d/%d (best=%.6f@ep%d)",
                        progress_label or model_name,
                        stopping_epoch,
                        max_epochs,
                        best_val_mse,
                        best_epoch,
                    )
            else:
                ckpt_path.unlink(missing_ok=True)
        except Exception:
            ckpt_path.unlink(missing_ok=True)

    epoch_durations: list[float] = []
    for epoch in range(start_epoch, max_epochs + 1):
        ep_t0 = time.monotonic()
        stopping_epoch = epoch
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        grad_norms: list[float] = []

        for bx, by in tr_loader:
            bx = bx.to(device, non_blocking=False)
            by = by.to(device, non_blocking=False)
            optimizer.zero_grad(set_to_none=True)
            out = model(bx)
            loss = criterion(out, by)
            if not torch.isfinite(loss):
                nan_inf_detected = True
                stop_reason = "non_finite_train_loss"
                break
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            if math.isfinite(gnorm):
                grad_norms.append(gnorm)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(by)
            tr_n += len(by)

        if nan_inf_detected:
            break

        train_mse = tr_loss_sum / max(1, tr_n)

        model.eval()
        va_loss_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for bx, by in va_loader:
                bx = bx.to(device, non_blocking=False)
                by = by.to(device, non_blocking=False)
                out = model(bx)
                vloss = criterion(out, by)
                if not torch.isfinite(vloss):
                    nan_inf_detected = True
                    stop_reason = "non_finite_val_loss"
                    break
                va_loss_sum += float(vloss.item()) * len(by)
                va_n += len(by)

        if nan_inf_detected:
            break

        val_mse = va_loss_sum / max(1, va_n)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        mean_gnorm = float(np.mean(grad_norms)) if grad_norms else float("nan")
        max_gnorm = float(np.max(grad_norms)) if grad_norms else float("nan")

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_weights = _snapshot_weights(model)

        history.append(
            {
                "epoch": epoch,
                "train_mse": train_mse,
                "val_mse": val_mse,
                "lr": cur_lr,
                "grad_norm_mean_before_clip": mean_gnorm,
                "grad_norm_max_before_clip": max_gnorm,
            }
        )

        reached_early_stop = (epoch - best_epoch) >= patience
        if reached_early_stop:
            stop_reason = "early_stopping"

        ep_sec = float(time.monotonic() - ep_t0)
        epoch_durations.append(ep_sec)
        if logger is not None:
            no_improve = int(epoch - best_epoch)
            rem_pat = max(0, patience - no_improve)
            avg_ep = sum(epoch_durations[-5:]) / len(epoch_durations[-5:])
            est_stop_str = "done" if reached_early_stop else format_duration(rem_pat * avg_ep)
            logger.info(
                "EPOCH %s ep=%d/%d (pat=%d/%d) | tr=%.6f va=%.6f best=%.6f@ep%d | %.2fs/ep | est_stop=%s",
                progress_label or model_name,
                epoch,
                max_epochs,
                no_improve,
                patience,
                train_mse,
                val_mse,
                best_val_mse,
                best_epoch,
                ep_sec,
                est_stop_str,
            )

        if (
            ckpt_path is not None
            and checkpoint_every_n_epochs > 0
            and (epoch % checkpoint_every_n_epochs == 0 or reached_early_stop)
        ):
            cur_peak_mb = (
                float(torch.cuda.max_memory_allocated(device) / (1024**2))
                if device.type == "cuda"
                else 0.0
            )
            save_torch_atomic(
                ckpt_path,
                {
                    "fingerprint": fingerprint,
                    "epoch": int(epoch),
                    "model_state_dict": _snapshot_weights(model),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_mse": float(best_val_mse),
                    "best_epoch": int(best_epoch),
                    "best_weights": best_weights,
                    "history": history,
                    "elapsed_sec": float(prev_runtime_sec + (time.monotonic() - start_t)),
                    "peak_gpu_mb": float(max(prev_peak_gpu_mb, cur_peak_mb)),
                    "rng_state": _capture_rng_state(device),
                },
            )

        if on_epoch_end is not None:
            on_epoch_end(epoch)

        if reached_early_stop:
            break

    runtime_sec = float(prev_runtime_sec + (time.monotonic() - start_t))
    cur_peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if device.type == "cuda"
        else 0.0
    )
    peak_gpu_mb = float(max(prev_peak_gpu_mb, cur_peak_gpu_mb))

    if nan_inf_detected or best_weights is None:
        raise RuntimeError(
            f"Training failed for {model_name} (seed={seed}): {stop_reason}, nan_inf={nan_inf_detected}"
        )

    # Strictly restore best checkpoint weights before any prediction
    model.load_state_dict(best_weights, strict=True)
    model.eval()

    # Predict on eval split if requested
    eval_preds: np.ndarray | None = None
    if predict_eval:
        X_ev_seq = build_evaluation_sequences(split.X_outer_history, split.X_eval, lookback)
        pred_chunks = []
        with torch.no_grad():
            for chunk in torch.from_numpy(X_ev_seq).split(batch_size):
                pred_chunks.append(model(chunk.to(device)).cpu().numpy())
        eval_preds = np.concatenate(pred_chunks, axis=0).astype(np.float64)
        if not np.isfinite(eval_preds).all():
            raise RuntimeError(f"Non-finite evaluation predictions produced by {model_name} (seed={seed}).")

    # Clean up temporary epoch-resume checkpoint once training & prediction succeed
    if ckpt_path is not None and ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except OSError:
            pass

    # TC7 Convergence Diagnostics
    tr_y_mean = float(np.mean(y_tr_seq))
    tr_y_std = float(np.std(y_tr_seq, ddof=1)) if len(y_tr_seq) > 1 else 0.0
    va_y_mean = float(np.mean(y_va_arr))
    va_y_std = float(np.std(y_va_arr, ddof=1)) if len(y_va_arr) > 1 else 0.0
    intercept_val_mse = float(np.mean((y_va_arr - tr_y_mean) ** 2))
    rel_improve_vs_intercept = float(1.0 - best_val_mse / max(intercept_val_mse, 1e-12))

    last_train_mse = history[-1]["train_mse"] if history else float("nan")
    best_train_mse = history[best_epoch - 1]["train_mse"] if best_epoch >= 1 else float("nan")
    early_overfitting = bool(
        best_epoch <= 2 and len(history) >= 3 and history[-1]["train_mse"] < best_train_mse and history[-1]["val_mse"] > best_val_mse
    )
    std_ratio = va_y_std / max(tr_y_std, 1e-12)
    distribution_shift_flag = bool(
        abs(va_y_mean - tr_y_mean) > 0.5 * max(tr_y_std, 1e-12) or std_ratio > 1.5 or std_ratio < 0.67
    )
    weak_vs_intercept = bool(rel_improve_vs_intercept < 0.005)
    epoch_cap_termination = bool(stop_reason == "epoch_cap")

    # Architecture-specific context metadata
    receptive_field = (
        compute_tcn_receptive_field(int(params["num_levels"]), int(params["kernel_size"]))
        if model_name == "TCN"
        else lookback
    )
    effective_context = int(min(lookback, receptive_field))

    sample_audit = dict(split.sample_audit)
    sample_audit.update(
        {
            "lookback": lookback,
            "effective_train_sequences": int(len(X_tr_seq)),
            "effective_val_sequences": int(len(X_va_seq)),
            "receptive_field": receptive_field,
            "effective_context": effective_context,
            "receptive_field_covers_lookback": bool(receptive_field >= lookback),
        }
    )

    convergence = {
        "model": model_name,
        "seed": int(seed),
        "optimizer": opt_name,
        "weight_decay": weight_decay,
        "learning_rate": lr,
        "batch_size": batch_size,
        "lookback": lookback,
        "trainable_params": n_params,
        "receptive_field": receptive_field,
        "effective_context": effective_context,
        "best_val_mse": float(best_val_mse),
        "best_val_rmse": float(math.sqrt(best_val_mse)),
        "intercept_val_mse": intercept_val_mse,
        "rel_improve_vs_intercept": rel_improve_vs_intercept,
        "best_epoch": int(best_epoch),
        "stopping_epoch": int(stopping_epoch),
        "max_epochs": max_epochs,
        "stop_reason": stop_reason,
        "best_train_mse": float(best_train_mse),
        "final_train_mse": float(last_train_mse),
        "runtime_sec": runtime_sec,
        "peak_gpu_mb": peak_gpu_mb,
        "nan_inf_detected": nan_inf_detected,
        "train_target_mean": tr_y_mean,
        "train_target_std": tr_y_std,
        "val_target_mean": va_y_mean,
        "val_target_std": va_y_std,
        "pred_mean": float(np.mean(eval_preds)) if eval_preds is not None else float("nan"),
        "pred_std": float(np.std(eval_preds, ddof=1)) if (eval_preds is not None and len(eval_preds) > 1) else float("nan"),
        "best_epoch_is_one": bool(best_epoch == 1),
        "early_overfitting_flag": early_overfitting,
        "numerical_instability_flag": bool(nan_inf_detected),
        "distribution_shift_flag": distribution_shift_flag,
        "weak_improvement_over_intercept_flag": weak_vs_intercept,
        "epoch_cap_termination_flag": epoch_cap_termination,
    }

    return {
        "predictions": eval_preds,
        "best_weights": best_weights,
        "best_val_mse": float(best_val_mse),
        "best_val_rmse": float(math.sqrt(best_val_mse)),
        "best_epoch": int(best_epoch),
        "history": history,
        "convergence": convergence,
        "sample_audit": sample_audit,
        "seed_record": seed_record,
    }

