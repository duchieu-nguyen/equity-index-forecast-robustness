"""Post hoc V3.1 comparisons. Run python -m src.sensitivity.v31 check|train|evaluate|all."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import sklearn
import yaml
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from src.training.data.dataset import load_verified_dataset
from src.training.data.splits import (get_outer_splits, get_holdout_split,
                                      prepare_sequence_split, prepare_tabular_split)
from src.training.data.calendar import purged_expanding_inner_cv, filter_eligible_origins_by_target_end
from src.training.models.ridge_model import tune_and_fit_ridge
from src.training.models.xgboost_model import _suggest_xgb_params, compute_xgboost_tree_diagnostics
from src.training.training.neural_trainer import train_and_predict_neural
from src.training.utils.reproducibility import resolve_device
from src.training.utils.config_loader import load_config, compute_dict_hash
from src.training.utils.io_atomic import (write_json_atomic as save, read_json, sha256_file,
                                         write_parquet_atomic, write_csv_atomic)
from src.evaluation.svr_sensitivity import (original_checksums, REPO_ROOT, PROD, EVAL,
                                            COMPONENTS, run_evaluation_pipeline)
from src.evaluation.config import load_config as eval_config

ROOT = REPO_ROOT / "results/v31"
ARMS = dict(ridge="Ridge", svr3="SVR", svr5="SVR", xgb="XGBoost", p15="LSTM", p30="LSTM")
TOLS = {"svr3": 1e-3, "svr5": 1e-5}
EXTRA_C = [0.01, 0.001, 0.0001]
EXTRA_ALPHA = [1e3, 1e4, 1e5, 1e6]
PAT = {"p15": 15, "p30": 30}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def xgb(tab, step, days, cfg, fixed):
    """Fit the target transform separately after each purge. Score in original units."""
    settings = cfg["models"]["XGBoost"]
    records = []

    def fit(x, y, z, params):
        mu, sd = float(y.mean()), float(y.std())
        require(np.isfinite(sd) and sd > 0, "Invalid target scale")
        model = XGBRegressor(**params, random_state=settings["random_state"],
                             n_jobs=settings["n_jobs"], tree_method=settings["tree_method"])
        model.fit(x, (y - mu) / sd)
        return model, mu + sd * model.predict(z).astype(float), mu, sd

    if fixed is None:
        cut = int(len(tab.y_train) * (1 - cfg["protocol"]["internal_val_ratio"]))
        tr, _, _ = filter_eligible_origins_by_target_end(
            pd.DataFrame({"Date": tab.train_dates[:cut], "idx": np.arange(cut)}),
            tab.train_dates[cut], step, days, "xgb31")
        idx = tr.idx.to_numpy(dtype=int)

        def objective(trial):
            params = _suggest_xgb_params(trial, settings["search_space"])
            _, pred, mu, sd = fit(tab.X_train[idx], tab.y_train[idx], tab.X_train[cut:], params)
            loss = float(np.sqrt(np.mean((pred - tab.y_train[cut:])**2)))
            records.append(dict(params=params, rmse=loss, train_mean=mu, train_sd=sd))
            return loss

        study = optuna.create_study(sampler=optuna.samplers.TPESampler(
            seed=cfg["protocol"]["optuna_sampler_seed"]), direction="minimize")
        study.optimize(objective, n_trials=settings["n_trials"])
        fixed = records[study.best_trial.number]["params"]
    model, pred, mu, sd = fit(tab.X_train, tab.y_train, tab.X_eval, fixed)
    diag = compute_xgboost_tree_diagnostics(model, tab.y_train, tab.y_eval, pred,
                                            min((r["rmse"] for r in records), default=None))
    return pred, dict(best_params=fixed, candidates=records, train_mean=mu, train_sd=sd,
                      diagnostics=diag)


def svr(tab, step, days, cfg, fixed, tol, workers, cache=None, key=''):
    """Full expanded grid. Preserve original V3 order before new entries for exact ties."""
    settings = cfg["models"]["SVR"]
    records = []

    def predict(x, y, z, params):
        model = SVR(**params, cache_size=settings["cache_size_mb"], tol=tol).fit(x, y)
        require(model.fit_status_ == 0, "SVR did not converge")
        return model.predict(z)

    if fixed is None:
        arrays = []
        for tr, va in purged_expanding_inner_cv(tab.train_dates, step, 3, days):
            scale = StandardScaler().fit(tab.X_train[tr])
            arrays.append((scale.transform(tab.X_train[tr]), tab.y_train[tr],
                           scale.transform(tab.X_train[va]), tab.y_train[va]))
        grid = ParameterGrid(dict(kernel=[settings["kernel"]], C=settings["C"] + EXTRA_C,
                                  gamma=settings["gamma"], epsilon=settings["epsilon"]))

        def candidate(params):
            path = None if cache is None else cache.with_suffix(".grid")/(compute_dict_hash(params)+".json")
            if path is not None and path.exists():
                record = read_json(path)
                require(record["key"] == key and record["params"] == params, "SVR cache mismatch")
                return record
            losses = [float(np.mean((predict(x, y, z, params) - v)**2)) for x, y, z, v in arrays]
            record = dict(params=params, inner_split_mses=losses, cv_mse=float(np.mean(losses)), key=key)
            if path is not None:
                save(path, record)
            return record

        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(candidate, grid))
        require(np.isfinite([r["cv_mse"] for r in records]).all(), "Invalid CV loss")
        fixed = min(records, key=lambda r: r["cv_mse"])["params"]
    scale = StandardScaler().fit(tab.X_train)
    pred = predict(scale.transform(tab.X_train), tab.y_train, scale.transform(tab.X_eval), fixed)
    return pred, dict(best_params=fixed, tol=tol, candidates=records)


def fit(arm, split, step, days, cfg, fixed, seed, workers, device, checkpoint=None, key=""):
    models = cfg["models"]
    if arm == "ridge":
        return tune_and_fit_ridge(split.X_train, split.y_train, split.train_dates, split.X_eval,
                                  step, days, models["Ridge"]["alpha"] + EXTRA_ALPHA,
                                  fixed_params=fixed)
    if arm in TOLS:
        return svr(split, step, days, cfg, fixed, TOLS[arm], workers, checkpoint, key)
    if arm == "xgb":
        return xgb(split, step, days, cfg, fixed)
    result = train_and_predict_neural(
        "LSTM", split, fixed, models["LSTM"], dict(models["neural_common"], patience=PAT[arm]),
        seed, device, deterministic_torch=cfg["protocol"].get("deterministic_torch", True),
        resume_checkpoint_path=checkpoint, resume_context_hash=key)
    require(not result["convergence"]["nan_inf_detected"], "Nonfinite LSTM training")
    return result["predictions"], dict(best_params=fixed, patience=PAT[arm],
        diagnostics=result["convergence"], history=result["history"], seed_record=result["seed_record"])


def train(arm, context, workers):
    cfg, df, days, selected, key = context
    model = ARMS[arm]
    neural = model == "LSTM"
    device = resolve_device(cfg["protocol"]["device"]) if neural else None
    seeds = cfg["protocol"]["multiseed_seeds"] if neural else [None]
    dest = ROOT / arm / "fits"
    dest.mkdir(parents=True, exist_ok=True)
    folds = [] if neural else get_outer_splits(df)
    folds.append((0, *get_holdout_split(df)))
    winners, rows, frames = {}, [], []
    for fold, dev, test in folds:
        sample = "validation" if fold else "holdout"
        source = pd.read_parquet(PROD / f"predictions/{sample}_predictions.parquet")
        source = source[(source.model == model) & (source.fold == fold)]
        for h, step in cfg["data"]["horizon_steps"].items():
            args = (dev, test, h, step, cfg["data"]["features"], days)
            split = (prepare_sequence_split(*args, internal_val_ratio=cfg["protocol"]["internal_val_ratio"])
                     if neural else prepare_tabular_split(*args, scale=False))
            for seed in seeds:
                name = f"{h}_f{fold}_s{seed}"
                meta, path = dest/f"{name}.json", dest/f"{name}.parquet"
                old = source[source.horizon == h]
                if neural:
                    old = old[old.seed == seed]
                old = old.sort_values("forecast_origin")
                require(np.array_equal(old.forecast_origin.to_numpy(dtype="datetime64[ns]"),
                                       split.eval_dates.to_numpy(dtype="datetime64[ns]")), name)
                np.testing.assert_allclose(old.y_true, split.y_eval, atol=1e-12, rtol=0)
                np.testing.assert_allclose(old.y_hm, split.y_hm, atol=1e-12, rtol=0)
                fixed = selected["LSTM__"+h] if neural else (None if fold else winners[h])
                if meta.exists():
                    info = read_json(meta)
                    require(info["key"] == key and info["sha256"] == sha256_file(path), name)
                    frame = pd.read_parquet(path)
                else:
                    print(arm, name, device or "CPU", flush=True)
                    pred, info = fit(arm, split, step, days, cfg, fixed, seed, workers, device,
                                     dest/f"{name}.pt", key+arm+name)
                    frame = old[["forecast_origin","target_end_date","fold","horizon","seed",
                                 "y_true","y_hm","y_pred"]].copy()
                    frame = frame.rename(columns={"y_pred":"original"})
                    frame["y_pred"] = np.asarray(pred).reshape(-1)
                    require(np.isfinite(frame.y_pred).all(), name)
                    write_parquet_atomic(path, frame)
                    info.update(key=key, sha256=sha256_file(path), sample_audit=split.sample_audit)
                    save(meta, info)
                if fold == 5:
                    winners[h] = info["best_params"]
                if not fold:
                    require(info["best_params"] == fixed, "Holdout configuration mismatch")
                p = info["best_params"]
                rows.append(dict(arm=arm, horizon=h, fold=fold, seed=seed, n=len(frame),
                                 params=json.dumps(p), alpha=p.get("alpha"), C=p.get("C"),
                                 boundary=(p.get("alpha")==max(EXTRA_ALPHA) if arm=="ridge" else
                                           p.get("C")==min(EXTRA_C) if arm in TOLS else None),
                                 **{k:v for k,v in info.get("diagnostics",{}).items() if k!="seed"}))
                frames.append(frame)
    write_csv_atomic(dest.parent/"fits.csv", pd.DataFrame(rows))
    combined = pd.concat(frames, ignore_index=True)
    require(len(combined)==(68100 if neural else 13610), "Incomplete predictions")
    output = dest.parent/"paired.parquet"
    write_parquet_atomic(output, combined)
    save(dest.parent/"training.json", dict(key=key, arm=arm, fits=len(rows), sha256=sha256_file(output)))

def overlay(arm, paired, inputs):
    import shutil
    inputs.mkdir(exist_ok=True, parents=True)
    for name in ("ablation_predictions", "benchmark_predictions", "forecast_calendar"):
        shutil.copyfile(PROD/f"predictions/{name}.parquet", inputs/f"{name}.parquet")
    for sample in ("validation", "holdout"):
        filename = sample + "_predictions.parquet"
        source = PROD/"predictions"/filename
        if arm in PAT and sample == "validation":
            shutil.copyfile(source, inputs/filename)
            continue
        old = pd.read_parquet(source)
        mask = old.model == ARMS[arm]
        keys = ["fold","horizon","forecast_origin","target_end_date"]
        if arm in PAT:
            keys.append("seed")
        ref = old.loc[mask].set_index(keys)
        alt = paired.loc[(paired.fold == 0) == (sample == "holdout")].set_index(keys)
        require(ref.index.is_unique and alt.index.is_unique and len(ref)==len(alt)
                and alt.index.isin(ref.index).all(), "Mismatched prediction keys")
        new = alt.reindex(ref.index)
        np.testing.assert_array_equal(ref[["y_true","y_hm","y_pred"]].values,
                                      new[["y_true","y_hm","original"]].values)
        require(np.isfinite(new.y_pred).all(), "Invalid forecast")
        old.loc[mask, "y_pred"] = new.y_pred.to_numpy()
        write_parquet_atomic(inputs/filename, old)


def compare(arm, dest):
    def table(root, stem):
        path, = root.rglob(stem+".csv")
        return pd.read_csv(path)
    model = ARMS[arm]
    def metrics(root):
        a = table(root, "reference_accuracy")
        a["rank"] = a.groupby("horizon").oos_r2.rank(ascending=False)
        a = a[a.model == model].set_index("horizon")[["oos_r2","rank","rmse","mae","da","excess_da"]]
        if arm in PAT:
            seeds = table(root, "seed_summary")
            a = a.join(seeds[seeds.model==model].set_index("horizon")[
                ["mean_oos_r2","sd_oos_r2","positive_run_count"]])
        for stem in ("h1_boot_by_seed","h2_gw_by_seed","h2_inter_by_seed",
                     "h3_block_by_seed","h3_fluct_by_seed"):
            z = table(root, stem)
            z = z[z.model==model]
            a[stem] = z.groupby("horizon").holm_reject.sum() if "horizon" in z else z.holm_reject.sum()
        return a
    ref, new = metrics(EVAL), metrics(dest/"evaluation")
    out = ref.add_prefix("v3_").join(new.add_prefix("v31_"))
    out["delta_pp"] = 100*(new.oos_r2-ref.oos_r2)
    out["arm"] = arm
    if arm in PAT:
        a = pd.read_csv(PROD/"audit/training_convergence.csv")
        b = pd.read_csv(dest/"fits.csv")
        for col, z in (("v3",a[(a.model=="LSTM")&(a.stage=="holdout")]),("v31",b)):
            out[col+"_best_epoch_one"] = z.best_epoch.eq(1).groupby(z.horizon).sum()
    fits = pd.read_csv(dest/"fits.csv")
    final = fits[fits.fold==0].set_index("horizon")
    if arm in TOLS or arm == "ridge":
        field = "alpha" if arm=="ridge" else "C"
        out["v31_selected_"+field] = final[field]
        out["v31_outer_boundary_hits_of_5"] = fits[fits.fold>0].groupby("horizon").boundary.sum()
        if arm=="svr5":
            # Isolate the new C range from the previously documented change in tolerance.
            other = REPO_ROOT/"results/svr_tolerance_v3/retuned/evaluation/reference/reference_accuracy.csv"
            if other.exists():
                tight = pd.read_csv(other)
                out["prior_tight_oos_r2"] = tight[tight.model=="SVR"].set_index("horizon").oos_r2
                out["grid_delta_at_tight_tol_pp"] = 100*(new.oos_r2-out.prior_tight_oos_r2)
    if arm=="xgb":
        prior = pd.read_csv(PROD/"audit/xgboost_tree_diagnostics.csv")
        prior = prior[prior.stage=="holdout"].set_index("horizon")
        for col in ("total_split_count","prediction_std","is_constant_prediction"):
            out["v3_"+col] = prior[col]
            out["v31_"+col] = final[col]
    write_csv_atomic(dest/"comparison.csv", out.reset_index())


def evaluate(arm, key, baseline, validate_only=False, paired=None, dest=None):
    dest = dest or ROOT/arm
    if paired is None:
        meta = read_json(dest/"training.json")
        require(meta["key"]==key and meta["arm"]==arm and
                meta["sha256"]==sha256_file(dest/"paired.parquet"), "Train this arm first")
        paired = pd.read_parquet(dest/"paired.parquet")
    inputs = dest/"predictions"
    overlay(arm, paired, inputs)
    cfg = eval_config("configs/evaluation/production.yaml")
    require(cfg["_config_hash"] == baseline["config_hash"], "Evaluation config changed")
    for field, path in [("predictions_dir",inputs),("output_dir",dest/"evaluation")]:
        cfg["paths"][field] = path.relative_to(REPO_ROOT).as_posix()
    path = dest/"evaluation.yaml"
    path.write_text(yaml.safe_dump({k:v for k,v in cfg.items() if not k.startswith("_")}),"utf8")
    save(dest/"overlay.json", dict(key=key, arm=arm, model=ARMS[arm],
        validation="unchanged V3" if arm in PAT else "reselected",
        note="Matched V3 identifiers. Only y_pred replaced. Ablation inputs are original and excluded.",
        hashes={x.name:sha256_file(x) for x in inputs.glob("*.parquet")}))
    parts = ["validate"] if validate_only else COMPONENTS
    print("Evaluation",arm,parts,flush=True)
    with threadpool_limits(limits=1):
        run = run_evaluation_pipeline(eval_config(path), components=parts, force_rerun=False)
    require(run["validation_summary"]["passed"], "Invalid prediction store")
    if not validate_only:
        require(run["manifest"]["bootstrap_seeds"]==baseline["bootstrap_seeds"],"Bootstrap mismatch")
        require(set(run["manifest"]["completed_tasks"])==set(parts), "Incomplete evaluation")
        compare(arm,dest)


def smoke(ctx, baseline):
    import tempfile
    cfg, df, days, selected, key = ctx
    _, dev, test = get_outer_splits(df, folds=[1], smoke_dev_only=True)[0]
    cfg["models"]["XGBoost"].update(n_trials=2, n_jobs=2)
    cfg["models"]["neural_common"]["max_epochs"] = 2
    args = (dev,test,"1D",1,cfg["data"]["features"],days)
    with tempfile.TemporaryDirectory(dir=REPO_ROOT) as folder, threadpool_limits(limits=2):
        for arm in ARMS:
            seq = arm in PAT
            data = prepare_sequence_split(*args) if seq else prepare_tabular_split(*args,scale=False)
            pred, info = fit(arm,data,1,days,cfg,selected["LSTM__1D"] if seq else None,
                             42,2,resolve_device("cpu"))
            require(len(pred)==len(test) and np.isfinite(pred).all(),arm)
            if not seq:
                again,_ = fit(arm,data,1,days,cfg,info["best_params"],42,2,None)
                np.testing.assert_allclose(again,pred)
            print("Smoke OK:",arm,flush=True)
        for arm in ("p15","ridge"):
            frames = []
            for name in (["holdout"] if arm in PAT else ["validation","holdout"]):
                a = pd.read_parquet(PROD/f"predictions/{name}_predictions.parquet")
                a = a[a.model==ARMS[arm]].copy()
                a["original"] = a.y_pred
                a["y_pred"] += 1e-7
                frames.append(a)
            evaluate(arm,key,baseline,True,pd.concat(frames),Path(folder)/arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["check","smoke","train","evaluate","all"])
    parser.add_argument("--arms",nargs="+",choices=list(ARMS),default=list(ARMS))
    parser.add_argument("--workers",type=int,default=6,help="parallel SVR fits")
    args = parser.parse_args()
    require(args.workers>0, "workers must be positive")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = load_config("configs/training/production.yaml")
    df, days, hashes = load_verified_dataset(cfg)
    manifest = read_json(PROD/"manifests/run_manifest.json")
    baseline = original_checksums()
    require(hashes==manifest["dataset_checksums"] and cfg["_meta"]["config_hash"]==manifest["config_hash"],
            "V3 training inputs changed")
    selected = read_json(PROD/"configurations/selected_hyperparameters.json")
    plan = dict(data=hashes, config=manifest["config_hash"], inputs=baseline["source_checksums"],
                source=sha256_file(Path(__file__)), sklearn=sklearn.__version__,
                selected=compute_dict_hash(selected), extra_alpha=EXTRA_ALPHA, extra_C=EXTRA_C,
                tolerances=TOLS, patience=PAT, xgb="inner and outer train-only z-score",
                design="Post hoc one-model overlays. No new ablations.")
    key = compute_dict_hash(plan)
    ctx = cfg,df,days,selected,key
    print("V3 verified.",args.arms,"Device:",resolve_device(cfg["protocol"]["device"]),flush=True)
    if args.command=="check":
        return
    if args.command=="smoke":
        smoke(ctx,baseline)
        return
    ROOT.mkdir(exist_ok=True,parents=True)
    require(not (ROOT/"full_plan.json").exists(), "Continue the full pipeline with python -m src.sensitivity.v31_run all")
    lock = ROOT/"plan.json"
    if lock.exists():
        require(read_json(lock)["key"]==key, "V3.1 plan changed. Archive previous results/v31 first.")
    else:
        save(lock,dict(key=key,**plan))
    for arm in dict.fromkeys(args.arms):
        if args.command in ("train","all"):
            train(arm,ctx,args.workers)
        if args.command in ("evaluate","all"):
            evaluate(arm,key,baseline)
            files = [ROOT/a/"comparison.csv" for a in ARMS]
            write_csv_atomic(ROOT/"comparison.csv",pd.concat(
                [pd.read_csv(p) for p in files if p.exists()],ignore_index=True))
    original_checksums()
    print("Finished",ROOT)


if __name__=="__main__":
    main()
