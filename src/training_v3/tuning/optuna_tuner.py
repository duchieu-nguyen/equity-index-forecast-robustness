"""
Standardized Optuna TPE Hyperparameter Tuner (Section 5):
- Applies identical 30-trial TPE budget, 1000 max epochs, patience=7, grad clip=1.0,
  and model-specific optimizer/weight_decay across LSTM, Transformer, TCN, and TSMixer.
- Enqueues prior manuscript fixed configs for TCN & TSMixer inside the 30-trial budget
  if compatible with the configured search space.
- Uses a common candidate training seed across all trials in a tuning task (recorded
  separately from the Optuna sampler seed) to prevent seed luck from biasing model selection.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import optuna
import torch

from ..data.splits import PreparedSequenceSplit
from ..training.neural_trainer import train_and_predict_neural
from ..utils.io_atomic import read_json, write_json_atomic
from ..utils.logging_utils import format_eta_with_clock


def _suggest_neural_params(model_name: str, trial: optuna.Trial, space: dict[str, Any]) -> dict[str, Any]:
    if model_name == "LSTM":
        return {
            "lookback": int(trial.suggest_categorical("lookback", list(space["lookback"]))),
            "hidden_size": int(trial.suggest_categorical("hidden_size", list(space["hidden_size"]))),
            "num_layers": int(trial.suggest_categorical("num_layers", list(space["num_layers"]))),
            "dropout": float(trial.suggest_float("dropout", float(space["dropout"]["min"]), float(space["dropout"]["max"]))),
            "learning_rate": float(
                trial.suggest_float(
                    "learning_rate",
                    float(space["learning_rate"]["min"]),
                    float(space["learning_rate"]["max"]),
                    log=bool(space["learning_rate"].get("log", True)),
                )
            ),
            "batch_size": int(trial.suggest_categorical("batch_size", list(space["batch_size"]))),
        }

    if model_name == "Transformer":
        d_model = int(trial.suggest_categorical("d_model", list(space["d_model"])))
        nhead = int(trial.suggest_categorical("nhead", list(space["nhead"])))
        if d_model % nhead != 0:
            raise ValueError(f"Invalid Transformer config: d_model={d_model} not divisible by nhead={nhead}.")
        return {
            "lookback": int(trial.suggest_categorical("lookback", list(space["lookback"]))),
            "d_model": d_model,
            "nhead": nhead,
            "num_encoder_layers": int(trial.suggest_categorical("num_encoder_layers", list(space["num_encoder_layers"]))),
            "dim_feedforward": int(trial.suggest_categorical("dim_feedforward", list(space["dim_feedforward"]))),
            "dropout": float(trial.suggest_float("dropout", float(space["dropout"]["min"]), float(space["dropout"]["max"]))),
            "learning_rate": float(
                trial.suggest_float(
                    "learning_rate",
                    float(space["learning_rate"]["min"]),
                    float(space["learning_rate"]["max"]),
                    log=bool(space["learning_rate"].get("log", True)),
                )
            ),
            "batch_size": int(trial.suggest_categorical("batch_size", list(space["batch_size"]))),
        }

    if model_name == "TCN":
        return {
            "lookback": int(trial.suggest_categorical("lookback", list(space["lookback"]))),
            "channels": int(trial.suggest_categorical("channels", list(space["channels"]))),
            "num_levels": int(trial.suggest_categorical("num_levels", list(space["num_levels"]))),
            "kernel_size": int(trial.suggest_categorical("kernel_size", list(space["kernel_size"]))),
            "dropout": float(trial.suggest_float("dropout", float(space["dropout"]["min"]), float(space["dropout"]["max"]))),
            "learning_rate": float(
                trial.suggest_float(
                    "learning_rate",
                    float(space["learning_rate"]["min"]),
                    float(space["learning_rate"]["max"]),
                    log=bool(space["learning_rate"].get("log", True)),
                )
            ),
            "batch_size": int(trial.suggest_categorical("batch_size", list(space["batch_size"]))),
        }

    if model_name == "TSMixer":
        return {
            "lookback": int(trial.suggest_categorical("lookback", list(space["lookback"]))),
            "num_mixing_blocks": int(trial.suggest_categorical("num_mixing_blocks", list(space["num_mixing_blocks"]))),
            "feedforward_dim": int(trial.suggest_categorical("feedforward_dim", list(space["feedforward_dim"]))),
            "dropout": float(trial.suggest_float("dropout", float(space["dropout"]["min"]), float(space["dropout"]["max"]))),
            "learning_rate": float(
                trial.suggest_float(
                    "learning_rate",
                    float(space["learning_rate"]["min"]),
                    float(space["learning_rate"]["max"]),
                    log=bool(space["learning_rate"].get("log", True)),
                )
            ),
            "batch_size": int(trial.suggest_categorical("batch_size", list(space["batch_size"]))),
        }

    raise ValueError(f"Unsupported neural model for Optuna: {model_name}")


def _is_prior_compatible(prior: dict[str, Any], space: dict[str, Any]) -> bool:
    for k, v in prior.items():
        if k not in space:
            return False
        spec = space[k]
        if isinstance(spec, list):
            if v not in spec:
                return False
        elif isinstance(spec, dict):
            if not (float(spec["min"]) <= float(v) <= float(spec["max"])):
                return False
    return True


def _build_optuna_distributions(model_name: str, space: dict[str, Any]) -> dict[str, optuna.distributions.BaseDistribution]:
    """Build exact Optuna distribution definitions matching _suggest_neural_params."""
    d_dropout = optuna.distributions.FloatDistribution(
        float(space["dropout"]["min"]), float(space["dropout"]["max"])
    )
    d_lr = optuna.distributions.FloatDistribution(
        float(space["learning_rate"]["min"]),
        float(space["learning_rate"]["max"]),
        log=bool(space["learning_rate"].get("log", True)),
    )
    d_lookback = optuna.distributions.CategoricalDistribution(list(space["lookback"]))
    d_batch = optuna.distributions.CategoricalDistribution(list(space["batch_size"]))

    if model_name == "LSTM":
        return {
            "lookback": d_lookback,
            "hidden_size": optuna.distributions.CategoricalDistribution(list(space["hidden_size"])),
            "num_layers": optuna.distributions.CategoricalDistribution(list(space["num_layers"])),
            "dropout": d_dropout,
            "learning_rate": d_lr,
            "batch_size": d_batch,
        }
    if model_name == "Transformer":
        return {
            "d_model": optuna.distributions.CategoricalDistribution(list(space["d_model"])),
            "nhead": optuna.distributions.CategoricalDistribution(list(space["nhead"])),
            "lookback": d_lookback,
            "num_encoder_layers": optuna.distributions.CategoricalDistribution(list(space["num_encoder_layers"])),
            "dim_feedforward": optuna.distributions.CategoricalDistribution(list(space["dim_feedforward"])),
            "dropout": d_dropout,
            "learning_rate": d_lr,
            "batch_size": d_batch,
        }
    if model_name == "TCN":
        return {
            "lookback": d_lookback,
            "channels": optuna.distributions.CategoricalDistribution(list(space["channels"])),
            "num_levels": optuna.distributions.CategoricalDistribution(list(space["num_levels"])),
            "kernel_size": optuna.distributions.CategoricalDistribution(list(space["kernel_size"])),
            "dropout": d_dropout,
            "learning_rate": d_lr,
            "batch_size": d_batch,
        }
    if model_name == "TSMixer":
        return {
            "lookback": d_lookback,
            "num_mixing_blocks": optuna.distributions.CategoricalDistribution(list(space["num_mixing_blocks"])),
            "feedforward_dim": optuna.distributions.CategoricalDistribution(list(space["feedforward_dim"])),
            "dropout": d_dropout,
            "learning_rate": d_lr,
            "batch_size": d_batch,
        }
    raise ValueError(f"Unsupported neural model for Optuna: {model_name}")


def _serialize_np_rng_state(state: tuple[Any, ...]) -> list[Any]:
    return [str(state[0]), [int(x) for x in state[1].tolist()], int(state[2]), int(state[3]), float(state[4])]


def _deserialize_np_rng_state(raw: list[Any]) -> tuple[Any, ...]:
    return (str(raw[0]), np.asarray(raw[1], dtype=np.uint32), int(raw[2]), int(raw[3]), float(raw[4]))


def _capture_tpe_sampler_rng(sampler: optuna.samplers.TPESampler) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if hasattr(sampler, "_rng") and hasattr(sampler._rng, "rng"):
        out["tpe_rng"] = _serialize_np_rng_state(sampler._rng.rng.get_state())
    rs = getattr(sampler, "_random_sampler", None)
    if rs is not None and hasattr(rs, "_rng") and hasattr(rs._rng, "rng"):
        out["random_rng"] = _serialize_np_rng_state(rs._rng.rng.get_state())
    return out


def _restore_tpe_sampler_rng(sampler: optuna.samplers.TPESampler, state: dict[str, Any]) -> None:
    if state.get("tpe_rng") is not None and hasattr(sampler, "_rng") and hasattr(sampler._rng, "rng"):
        sampler._rng.rng.set_state(_deserialize_np_rng_state(state["tpe_rng"]))
    rs = getattr(sampler, "_random_sampler", None)
    if state.get("random_rng") is not None and rs is not None and hasattr(rs, "_rng") and hasattr(rs._rng, "rng"):
        rs._rng.rng.set_state(_deserialize_np_rng_state(state["random_rng"]))


def tune_neural_model(
    model_name: str,
    split: PreparedSequenceSplit,
    cfg: dict[str, Any],
    device: torch.device,
    resume_dir: Path | None = None,
    job_id: str | None = None,
    context_hash: str | None = None,
    logger: logging.Logger | None = None,
    on_trial_end: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Run standardized Optuna TPE search for a neural model on a single (horizon, fold)."""
    model_cfg = cfg["models"][model_name]
    common_cfg = cfg["models"]["neural_common"]
    space = model_cfg["search_space"]
    n_trials = int(common_cfg["n_trials"])
    sampler_seed = int(cfg["protocol"]["optuna_sampler_seed"])
    candidate_seed = int(cfg["protocol"]["tuning_candidate_seed"])
    deterministic_torch = bool(cfg["protocol"].get("deterministic_torch", True))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=sampler_seed)
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
    )

    distributions = _build_optuna_distributions(model_name, space)
    param_keys = list(distributions.keys())
    partial_path = (Path(resume_dir) / f"{job_id}_trials.partial.json") if (resume_dir is not None and job_id) else None
    epoch_ckpt_path = (Path(resume_dir) / f"{job_id}_active_trial_epoch.pt") if (resume_dir is not None and job_id) else None

    enqueued_prior = False
    prior_cfg = model_cfg.get("enqueue_prior_config")
    prior_compatible = bool(prior_cfg and _is_prior_compatible(prior_cfg, space))

    trial_records: list[dict[str, Any]] = []
    resumed_count = 0

    if partial_path is not None and partial_path.is_file():
        try:
            saved = read_json(partial_path)
            if (
                isinstance(saved, dict)
                and saved.get("model") == model_name
                and saved.get("job_id") == job_id
                and saved.get("context_hash") == (context_hash or "")
                and int(saved.get("n_trials_target", -1)) == n_trials
                and int(saved.get("optuna_sampler_seed", -1)) == sampler_seed
                and int(saved.get("tuning_candidate_seed", -1)) == candidate_seed
                and isinstance(saved.get("trials"), list)
                and len(saved["trials"]) <= n_trials
            ):
                for rec in saved["trials"]:
                    t_params = {k: rec[k] for k in param_keys}
                    study.add_trial(
                        optuna.trial.create_trial(
                            params=t_params,
                            distributions=distributions,
                            value=float(rec["val_rmse"]),
                        )
                    )
                    trial_records.append(dict(rec))
                resumed_count = len(trial_records)
                enqueued_prior = bool(saved.get("enqueued_prior", prior_compatible))
                if isinstance(saved.get("sampler_rng"), dict):
                    _restore_tpe_sampler_rng(sampler, saved["sampler_rng"])
                if logger is not None and resumed_count > 0:
                    logger.info(
                        "RESUME TUNING %s: loaded %d/%d completed trials (best_val_rmse=%.6f)",
                        job_id,
                        resumed_count,
                        n_trials,
                        float(study.best_value),
                    )
            else:
                partial_path.unlink(missing_ok=True)
        except Exception:
            partial_path.unlink(missing_ok=True)
            trial_records = []
            resumed_count = 0

    if resumed_count == 0 and prior_compatible:
        study.enqueue_trial(dict(prior_cfg))
        enqueued_prior = True

    remaining_trials = max(0, n_trials - resumed_count)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_neural_params(model_name, trial, space)
        res = train_and_predict_neural(
            model_name=model_name,
            split=split,
            params=params,
            model_cfg=model_cfg,
            common_cfg=common_cfg,
            seed=candidate_seed,
            device=device,
            deterministic_torch=deterministic_torch,
            predict_eval=False,
            resume_checkpoint_path=epoch_ckpt_path,
            resume_context_hash=f"{context_hash or ''}__trial_{trial.number}" if epoch_ckpt_path is not None else None,
            logger=logger,
            progress_label=f"{job_id or model_name}[t{trial.number + 1}/{n_trials}]",
        )
        rec = {
            "trial_number": int(trial.number),
            "is_enqueued_prior": bool(enqueued_prior and trial.number == 0),
            "val_rmse": float(res["best_val_rmse"]),
            "val_mse": float(res["best_val_mse"]),
            "best_epoch": int(res["best_epoch"]),
            "stopping_epoch": int(res["convergence"]["stopping_epoch"]),
            "stop_reason": res["convergence"]["stop_reason"],
            "runtime_sec": float(res["convergence"]["runtime_sec"]),
            "receptive_field": int(res["convergence"]["receptive_field"]),
            "effective_context": int(res["convergence"]["effective_context"]),
            "trainable_params": int(res["convergence"]["trainable_params"]),
            **params,
        }
        trial_records.append(rec)

        if partial_path is not None:
            write_json_atomic(
                partial_path,
                {
                    "model": model_name,
                    "job_id": job_id,
                    "context_hash": context_hash or "",
                    "n_trials_target": n_trials,
                    "enqueued_prior": enqueued_prior,
                    "optuna_sampler_seed": sampler_seed,
                    "tuning_candidate_seed": candidate_seed,
                    "sampler_rng": _capture_tpe_sampler_rng(sampler),
                    "trials": trial_records,
                },
            )

        if logger is not None:
            done_n = len(trial_records)
            rem_n = max(0, n_trials - done_n)
            best_so_far = min(r["val_rmse"] for r in trial_records)
            avg_t = sum(float(r["runtime_sec"]) for r in trial_records) / max(1, done_n)
            fold_eta = format_eta_with_clock(avg_t * rem_n) if rem_n > 0 else "0.0s (done)"
            logger.info(
                "TRIAL %s [%d/%d] (%.1f%%) val_rmse=%.6f (best=%.6f) ep=%d/%d %.1fs | Fold ETA=%s",
                job_id or model_name,
                done_n,
                n_trials,
                100.0 * done_n / max(1, n_trials),
                rec["val_rmse"],
                best_so_far,
                rec["best_epoch"],
                rec["stopping_epoch"],
                rec["runtime_sec"],
                fold_eta,
            )

        if on_trial_end is not None:
            on_trial_end(int(trial.number))

        return float(res["best_val_rmse"])

    if remaining_trials > 0:
        study.optimize(objective, n_trials=remaining_trials)

    best_trial = study.best_trial
    best_params = dict(best_trial.params)
    # Normalize types
    for k in list(best_params.keys()):
        if k in ("lookback", "hidden_size", "num_layers", "batch_size", "d_model", "nhead",
                 "num_encoder_layers", "dim_feedforward", "channels", "num_levels", "kernel_size",
                 "num_mixing_blocks", "feedforward_dim"):
            best_params[k] = int(best_params[k])
        else:
            best_params[k] = float(best_params[k])

    # Clean up partial trial & active epoch checkpoints once all trials complete
    if partial_path is not None and partial_path.exists():
        partial_path.unlink(missing_ok=True)
    if epoch_ckpt_path is not None and epoch_ckpt_path.exists():
        epoch_ckpt_path.unlink(missing_ok=True)

    return {
        "model": model_name,
        "best_params": best_params,
        "best_val_rmse": float(best_trial.value),
        "best_trial_number": int(best_trial.number),
        "n_trials_completed": len(trial_records),
        "n_trials_pruned": 0,
        "enqueued_prior": enqueued_prior,
        "optuna_sampler_seed": sampler_seed,
        "tuning_candidate_seed": candidate_seed,
        "trials": trial_records,
    }

