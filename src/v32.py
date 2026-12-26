"""V3.2 frozen protocol and isolated Colab jobs."""
import argparse, hashlib, json, math
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from src.training_v3.utils.config_loader import load_config, compute_dict_hash
from src.training_v3.utils.io_atomic import write_json_atomic, write_parquet_atomic, sha256_file
from src.training_v3.utils.reproducibility import resolve_device
from src.training_v3.data.dataset import load_verified_dataset, build_features_and_targets_from_raw
from src.training_v3.data.splits import get_outer_splits, prepare_sequence_split
from src.training_v3.experiments.runner import execute_pipeline
from src.training_v3.training.neural_trainer import train_and_predict_neural

ROOT=Path(__file__).resolve().parents[1]
V3=ROOT/"results/training_v3"
RUT=ROOT/"Russell2000_Preprocessing_V3_2"
TUNING=[1101,1202,1303]
CFG="configs/training_v3/production.yaml"
LOCK=ROOT/"configs/v3_2_lock.json"
OUT=ROOT/"results/v3_2"
COLAB_ROOT=PurePosixPath("/content/drive/MyDrive/Equity_Forecasting_V3_2")
ALL_STAGES=("a-tune","a-hold","b-cpu","b-tune","b-hold")


def read(p):
    return json.loads(p.read_text("utf8"))


def settings(track, output=None):
    cfg=load_config(CFG,repo_root=ROOT)
    if track=="B":
        cfg["paths"].update(raw_sp500=str(RUT/"03_RAW_DATA/1.0.0_russell2000.csv"),
            processed_dataset=str(RUT/"07_PROCESSED_DATA/3.0.3_val_folds.csv"),
            daily_returns=str(RUT/"05_FEATURES/2.0.0_return.csv"))
        cfg["regimes"]["expected_baseline_holdout_counts"]={"Low":26,"Normal":523,"High":813}
    if output:
        cfg["paths"]["output_root"]=str(output)
        cfg["run_id"]=f"v3_2_{track}_{output.name}"
    cfg["_meta"]["config_hash"]=compute_dict_hash({k:v for k,v in cfg.items() if k!="_meta"})
    return cfg


def colab_cpu_config_hash(cfg):
    """Recreate the Colab fingerprint by substituting only absolute runtime paths."""
    payload = {key: value for key, value in cfg.items() if key != "_meta"}
    paths = payload["paths"].copy()
    for key in ("raw_sp500", "processed_dataset", "daily_returns", "output_root"):
        relative = Path(paths[key]).relative_to(ROOT)
        paths[key] = (COLAB_ROOT / relative.as_posix()).as_posix()
    payload["paths"] = paths
    return compute_dict_hash(payload)


def preflight():
    cfg=settings("A")
    a, days, hashes=load_verified_dataset(cfg)
    old=read(V3/"manifests/run_manifest.json")
    assert hashes==old["dataset_checksums"]
    assert cfg["_meta"]["config_hash"]==old["config_hash"]
    b, other, _=load_verified_dataset(settings("B"))
    pd.testing.assert_frame_equal(a[["Date","Split","Val_Fold"]],b[["Date","Split","Val_Fold"]])
    assert days[:len(other)].equals(other)
    assert a.columns.equals(b.columns)
    from src.training_v3.data.regimes import build_forecast_calendar_metadata
    rut_calendar=build_forecast_calendar_metadata(b,settings("B"))
    documented=pd.read_csv(RUT/"10_METADATA/regime_labels.csv")
    for regime in cfg["regimes"]["configurations"]:
        assert rut_calendar[regime].equals(documented[regime]), regime
    raw=pd.read_csv(RUT/"03_RAW_DATA/1.0.0_russell2000.csv")
    vix=pd.read_csv(ROOT/cfg["paths"]["raw_vix"])
    rebuilt,_=build_features_and_targets_from_raw(raw,vix)
    columns=cfg["data"]["features"]+[f"Target_{h}" for h in cfg["data"]["horizon_steps"].values()]
    delta=np.max(abs(rebuilt.set_index("Date").loc[b.Date,columns].values-b[columns].values))
    assert delta<1e-12
    assert set(TUNING).isdisjoint(cfg["protocol"]["multiseed_seeds"]) and len(set(TUNING))==3
    pools={}
    source_files={}
    selected=read(V3/"configurations/selected_hyperparameters.json")
    for model in cfg["models"]["neural"]:
        for horizon in cfg["data"]["horizons"]:
            key=f"{model}__{horizon}"
            path=V3/"tuning"/f"val_{model}_{horizon}_f5_trials.json"
            source_files[str(path.relative_to(ROOT))]=sha256_file(path)
            info=read(path)
            rows=[]
            for t in info["trials"]:
                params={k:t[k] for k in info["best_params"]}
                assert math.isfinite(t["val_rmse"])
                rows.append(dict(trial=t["trial_number"],rmse=t["val_rmse"],params=params,
                                 hash=compute_dict_hash(params),seconds=t["runtime_sec"]))
            assert sorted(x["trial"] for x in rows)==list(range(30))
            assert info["n_trials_completed"]==30 and info["n_trials_pruned"]==0
            win=min(rows,key=lambda row:(row["rmse"],row["trial"]))
            assert win["trial"]==info["best_trial_number"] and win["params"]==selected[key]
            pools[key]=rows
    inputs={}
    for track in ["A","B"]:
        c=settings(track)
        for k in ["raw_sp500","raw_vix","processed_dataset","daily_returns"]:
            p=ROOT/c["paths"][k]
            inputs[str(p.relative_to(ROOT))]=sha256_file(p)
    lock=dict(pools=pools,trial_files=source_files,inputs=inputs,tuning_seeds=TUNING,
              config_hash=old["config_hash"],evaluation_seeds=cfg["protocol"]["multiseed_seeds"])
    if LOCK.exists():
        frozen=read(LOCK)
        def comparable(value):
            return {
                **value,
                **{field: {name.replace(chr(92), "/"): digest
                           for name,digest in value[field].items()}
                   for field in ("inputs","trial_files")},
            }
        actual,expected=comparable(lock),comparable(frozen)
        changed=sorted(key for key in actual.keys()|expected.keys()
                       if actual.get(key)!=expected.get(key))
        if changed:
            raise ValueError(f"Frozen design mismatch in: {', '.join(changed)}")
        # Retain stored path spelling for existing resume fingerprints.
        lock=frozen
    else:
        write_json_atomic(LOCK,lock)
    print(f"{sum(map(len,pools.values()))} recovered trials; {len(a)} matched origins; RUT reproduction error {delta:.3g}")
    return lock


def expected():
    c=settings("A")
    for m in c["models"]["neural"]:
        for h in c["data"]["horizons"]:
            yield "a-tune",m,h
            yield "a-hold",m,h
            yield "b-tune",m,h
            yield "b-hold",m,h
    for m in c["models"]["conventional"]:
        for h in c["data"]["horizons"]:
            yield "b-cpu",m,h


def group(model,h):
    return f"{model}__{h}"


def select(lock,key):
    scores=[]
    for row in lock["pools"][key]:
        vals=[]
        for seed in TUNING:
            record=read(OUT/"A_tuning"/key/f"{row['trial']}_{seed}.json")
            assert record["parameter_hash"]==row["hash"] and record["seed"]==seed
            assert math.isfinite(record["rmse"])
            vals.append(record["rmse"])
        scores.append(dict(**row,mean_rmse=float(np.mean(vals)),seed_scores=vals))
    return sorted(scores,key=lambda row:(row["mean_rmse"],row["trial"]))


def tune_a(model,h,lock,device):
    cfg=settings("A")
    df,days,_=load_verified_dataset(cfg)
    _,train,valid=get_outer_splits(df,folds=[5])[0]
    seq=prepare_sequence_split(train,valid,h,cfg["data"]["horizon_steps"][h],cfg["data"]["features"],days,
        internal_val_ratio=cfg["protocol"]["internal_val_ratio"],boundary_name="V32A_Fold5")
    key=group(model,h)
    work=OUT/"A_tuning"/key
    work.mkdir(parents=True,exist_ok=True)
    for row in lock["pools"][key]:
        for seed in TUNING:
            dst=work/f"{row['trial']}_{seed}.json"
            ck=dst.with_suffix(".pt")
            ctx=compute_dict_hash([lock["inputs"],lock["config_hash"],row["hash"],seed,key])
            if dst.exists():
                done=read(dst)
                assert done["context"]==ctx and math.isfinite(done["rmse"])
                continue
            print(key,row["trial"],seed,flush=True)
            out=train_and_predict_neural(model,seq,row["params"],cfg["models"][model],
                cfg["models"]["neural_common"],seed,resolve_device(device),predict_eval=False,
                resume_checkpoint_path=ck,resume_context_hash=ctx)
            rmse=float(out["best_val_rmse"])
            assert math.isfinite(rmse)
            write_json_atomic(dst,dict(rmse=rmse,context=ctx,seed=seed,parameter_hash=row["hash"],trial=row["trial"]))
            ck.unlink(missing_ok=True)
    write_json_atomic(work/"selection.json",select(lock,key))


def execute(stage,m,h,lock,device,*,resume_colab_cpu=False):
    if stage=="a-tune":
        tune_a(m,h,lock,device)
        return
    key=group(m,h)
    track="A" if stage=="a-hold" else "B"
    dest=OUT/(track+"_jobs")/key
    cfg=settings(track,dest)
    resume_hash = colab_cpu_config_hash(cfg) if resume_colab_cpu and stage == "b-cpu" else None
    cfg["protocol"]["device"]=device
    stages={"b-cpu":["validation","holdout","export"],"b-tune":["validation"],
            "b-hold":["holdout","export"],"a-hold":["holdout","export"]}[stage]
    if stage=="b-hold":
        assert all((dest/"validation"/f"val_{m}_{h}_f{f}"/"done.json").exists() for f in range(1,6))
    if stage=="a-hold":
        scores=select(lock,key)
        chosen=scores[0]["params"]
        dst=dest/"configurations/selected_hyperparameters.json"
        if dst.exists():
            assert read(dst)=={key:chosen}
        else:
            write_json_atomic(dst,{key:chosen})
    if stage!="b-tune":
        execute_pipeline(cfg,stages=stages,models_filter=[m],horizons_filter=[h],
                         compatible_resume_hash=resume_hash)
        return

    # Commit the completed Optuna result before the outer validation refit.
    # The runner can then restore the refit checkpoint without replaying TPE.
    from src.training_v3.experiments import runner
    original=runner.tune_neural_model

    def durable_tuning(*args,**kwargs):
        job=kwargs["job_id"]
        ctx=kwargs["context_hash"]
        saved=dest/"tuning"/f"{job}_committed_trials.json"
        if saved.is_file():
            previous=read(saved)
            if previous["context"]==ctx and previous["sha256"]==compute_dict_hash(previous["result"]):
                print("SKIP verified Optuna study",job,flush=True)
                return previous["result"]
        result=original(*args,**kwargs)
        if result["n_trials_completed"]==cfg["models"]["neural_common"]["n_trials"]:
            write_json_atomic(saved,dict(context=ctx,result=result,sha256=compute_dict_hash(result)))
        return result

    runner.tune_neural_model=durable_tuning
    try:
        execute_pipeline(cfg,stages=stages,models_filter=[m],horizons_filter=[h])
    finally:
        runner.tune_neural_model=original


def merge():
    lock=read(LOCK)
    cfg=settings("A")
    ref=pd.read_parquet(V3/"predictions/holdout_predictions.parquet")
    for track in ["A","B"]:
        chunks=[ref.loc[~ref.model.isin(cfg["models"]["neural"])].copy()] if track=="A" else []
        validation=[]
        for m in cfg["models"]["neural"]+(cfg["models"]["conventional"] if track=="B" else []):
            for h in cfg["data"]["horizons"]:
                folder=OUT/(track+"_jobs")/group(m,h)/"predictions"
                part=pd.read_parquet(folder/"holdout_predictions.parquet")
                assert set(part.model)=={m} and set(part.horizon)=={h}
                chunks.append(part)
                if track=="B":
                    validation.append(pd.read_parquet(folder/"validation_predictions.parquet"))
        frame=pd.concat(chunks,ignore_index=True)
        data,days,_=load_verified_dataset(settings(track))
        dates=pd.DatetimeIndex(data.loc[data.Split==3,"Date"])
        from src.training_v3.data.calendar import compute_target_end_dates
        for (m,h),z in frame.groupby(["model","horizon"]):
            seedset=lock["evaluation_seeds"] if m in cfg["models"]["neural"] else z.seed.unique()
            assert len(seedset)==(10 if m in cfg["models"]["neural"] else 1)
            assert len(z)==len(dates)*len(seedset)
            if m in cfg["models"]["neural"]:
                assert set(z.seed)==set(seedset)
            step=cfg["data"]["horizon_steps"][h]
            for _,fit in z.groupby("seed",dropna=False):
                fit=fit.sort_values("forecast_origin")
                assert pd.DatetimeIndex(fit.forecast_origin).equals(dates)
                assert np.isfinite(fit[["y_pred","y_true","y_hm"]].values).all()
                np.testing.assert_allclose(fit.y_true,data.loc[data.Split==3,f"Target_{step}"],atol=1e-13,rtol=0)
                np.testing.assert_array_equal(fit.target_end_date,compute_target_end_dates(dates,step,days))
        assert frame.groupby(["horizon","forecast_origin"]).y_hm.nunique().eq(1).all()
        dest=OUT/"merged"/track
        dest.mkdir(parents=True,exist_ok=True)
        write_parquet_atomic(dest/"holdout_predictions.parquet",frame.assign(market="SP500" if track=="A" else "RUSSELL2000"))
        if validation:
            write_parquet_atomic(dest/"validation_predictions.parquet",pd.concat(validation).assign(market="RUSSELL2000"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["preflight","a-tune","a-hold","b-tune","b-hold","b-cpu","merge","progress","all"])
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--worker",type=int,default=0)
    parser.add_argument("--model")
    parser.add_argument("--horizon")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--with-statistics",action="store_true",help="Merge and evaluate after an unfiltered single-worker all run")
    parser.add_argument("--plan",action="store_true",help="Show assigned jobs without training")
    args=parser.parse_args()
    if args.with_statistics and (args.stage!="all" or args.workers!=1 or args.model or args.horizon):
        parser.error("--with-statistics requires an unfiltered single-worker all run")

    assert 0<=args.worker<args.workers
    if args.stage=="preflight":
        preflight()
    elif args.stage=="progress":
        for key in ["A_tuning","A_jobs","B_jobs"]:
            p=OUT/key
            print(key,len(list(p.glob("**/*.json"))),"JSON records",
                  len(list(p.glob("**/done.json"))),"completed fits")
    elif args.stage=="merge":
        merge()
    else:
        lock=preflight()
        selected_stages=ALL_STAGES if args.stage=="all" else (args.stage,)
        for stage in selected_stages:
            jobs=[(m,h) for task,m,h in expected() if task==stage]
            for i,(m,h) in enumerate(jobs):
                if i%args.workers!=args.worker or (args.model and args.model!=m) or (args.horizon and args.horizon!=h):
                    continue
                print(f"[{stage}] {m} {h}",flush=True)
                if not args.plan:
                    execute(stage,m,h,lock,"cpu" if stage=="b-cpu" else args.device)
        if args.with_statistics and not args.plan:
            merge()
            from .v32_statistics import main as statistics
            statistics()



if __name__=="__main__":
    main()


