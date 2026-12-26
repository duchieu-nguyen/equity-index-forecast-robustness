"""Kaggle/local V3.1 coordinator. All paths relative to replication directory."""
import argparse
import ast
from pathlib import Path
import platform
import subprocess
import sys
from importlib.metadata import version
import pandas as pd
import numpy as np
import optuna
from . import v31 as v
from .v31_annual import annual, analyze, CASES
from .v31_economic import economic

ROOT = v.ROOT
LEGACY = "804fb64"
FILE = "src/training/baselines/config.py"


def legacy_text():
    cached = v.REPO_ROOT/"configs/protocol"/"804fb64_config.txt"
    if cached.exists():
        return cached.read_text("utf8")
    return subprocess.check_output(["git","show",LEGACY+":"+FILE],cwd=v.REPO_ROOT).decode("utf8")


def audit(cfg):
    """Extract literals without executing the legacy configuration."""
    prior = legacy_text()
    settings = {}
    for stmt in ast.parse(prior.lstrip("\ufeff")).body:
        if isinstance(stmt,ast.Assign) and isinstance(stmt.targets[0],ast.Name):
            try:
                settings[stmt.targets[0].id]=ast.literal_eval(stmt.value)
            except (ValueError,TypeError):
                pass
    m = cfg["models"]
    old_r = settings["RIDGE_PARAM_GRID"]["alpha"]
    old_s = settings["SVR_PARAM_GRID"]
    rows = [
        ("Ridge alpha",old_r,m["Ridge"]["alpha"],m["Ridge"]["alpha"]+v.EXTRA_ALPHA),
        ("SVR C",old_s["C"],m["SVR"]["C"],m["SVR"]["C"]+v.EXTRA_C),
        ("SVR tolerance","not inferred from grid",0.001,v.TOLS),
        ("XGBoost trials",settings["OPTUNA_TRIALS"]["xgboost"],m["XGBoost"]["n_trials"],50),
        ("XGBoost target","not established","decimal return","training-only z-score, inverse forecast"),
        ("XGBoost space","see archived config",m["XGBoost"]["search_space"],"same as V3"),
        ("LSTM patience","see archived config",m["neural_common"]["patience"],v.PAT),
        ("neural budget","config only",m["neural_common"],"unchanged except p15/p30"),
        ("training seeds","execution unverified",cfg["protocol"]["multiseed_seeds"],"same for patience and mixer 60D"),
        ("refitting","execution unverified","fixed","Jan 2021-2026, V3 fold 5 locked"),
        ("holdout use","earlier research","previously examined","post hoc sensitivity only")]
    folder=ROOT/"protocol"
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"804fb64_config.txt").write_text(prior,"utf8")
    v.write_csv_atomic(folder/"changes.csv",pd.DataFrame(rows,columns=["field","legacy_config_only","v3","v31"]))
    for name in ("training_v3","evaluation_v3"):
        (folder/(name+".yaml")).write_bytes((v.REPO_ROOT/"configs"/name.removesuffix("_v3")/"production.yaml").read_bytes())
    v.save(folder/"provenance.json",dict(legacy_commit=LEGACY,legacy_file=FILE,
        base=v.original_checksums()["git_commit"],warning="Configuration comparison only. No proof of decisions before holdout access.",
        environment={name:version(name) for name in ["torch","numpy","pandas","scikit-learn","optuna","pyarrow","scipy","xgboost","statsmodels"]},
        python=platform.python_version(),device=str(v.resolve_device("auto"))))


def summarize():
    rows=[]
    for label,d in [("v3",v.EVAL),*[(a,ROOT/a/"evaluation") for a in v.ARMS],
                    *[(a,ROOT/"annual"/a/"evaluation") for a in CASES]]:
        def table(k):
            return pd.read_csv(d/f"reference/{k}.csv")
        acc=table("reference_accuracy")
        acc["rank"]=acc.groupby("horizon").oos_r2.rank(ascending=False)
        v.require(len(acc)==40 and np.isfinite(acc.oos_r2).all(),label)
        for name,stem,query in [
            ("dm","reference_dm_hm",""),
            ("h1","h1_sync_bootstrap","block_length==60 and n_boot==4999"),
            ("gw","h2_gw_cpa","regime_col=='regime_20_33_67' and bandwidth_spec=='L20'"),
            ("interaction","h2_horizon_regime_interaction","regime_col=='regime_20_33_67' and bandwidth==20"),
            ("calendar","h3_calendar_blocks_holdout","bandwidth==20"),
            ("rolling","h3_fluctuation","n_boot==4999 and block_length==60")]:
            z=table(stem)
            if query:
                z=z.query(query)
            keys=["model"] if name in ("h1","interaction") else ["model","horizon"]
            p="holm_p_joint_40" if name=="dm" else "holm_p"
            acc=acc.merge(z[keys+[p]].rename(columns={p:name+"_p"}),on=keys,validate="many_to_one")
            v.require(len(acc)==40,label+stem)
        rows.append(acc.assign(panel=label))
    result=pd.concat(rows,ignore_index=True)
    v.write_csv_atomic(ROOT/"reference_all.csv",result)
    v.write_csv_atomic(ROOT/"comparison.csv",pd.concat([pd.read_csv(ROOT/a/"comparison.csv") for a in v.ARMS]))
    ann=pd.read_csv(ROOT/"annual/boundaries.csv")
    v.require(len(ann)==294 and ann.seed.notna().sum()==174,"Annual counts")
    for arm in v.ARMS:
        v.require(len(pd.read_csv(ROOT/arm/"fits.csv"))==(50 if arm in v.PAT else 30),arm)
    v.require((ROOT/"economic/all.parquet").exists(),"Missing economic results")
    v.original_checksums()
    v.save(ROOT/"COMPLETE.json",dict(reference_rows=len(result),annual_neural=174,annual_conventional=120,
        lstm_extra=100,files={x.relative_to(ROOT).as_posix():v.sha256_file(x)
        for x in ROOT.rglob("*") if x.is_file() and x.name!="COMPLETE.json"}))


def context():
    cfg=v.load_config("configs/training/production.yaml")
    df,days,hashes=v.load_verified_dataset(cfg)
    old=v.read_json(v.PROD/"manifests/run_manifest.json")
    base=v.original_checksums()
    v.require(hashes==old["dataset_checksums"] and cfg["_meta"]["config_hash"]==old["config_hash"],"Production changed")
    selected=v.read_json(v.PROD/"configurations/selected_hyperparameters.json")
    plan=dict(hashes=hashes,training=old["config_hash"],production=base["source_checksums"],
              evaluation=base["config_hash"],selected=v.compute_dict_hash(selected),
              code={p.name:v.sha256_file(p) for p in Path(__file__).parent.glob("v31*.py")},
              prices=v.sha256_file(v.REPO_ROOT/"dataset/2.0.0_return.csv"),
              versions={k:version(k) for k in ("scikit-learn","torch","xgboost","optuna","numpy","pandas")},
              settings=dict(tol=v.TOLS,alpha=v.EXTRA_ALPHA,C=v.EXTRA_C,patience=v.PAT,
                            annual=list(range(2021,2027)),cash=0,fees=[0,5,10,25,50],gamma=[3,5,10]))
    key=v.compute_dict_hash(plan)
    return (cfg,df,days,selected,key),base,plan


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["check","all","gpu","cpu","annual","evaluate","economic","summary"],default="all",nargs="?")
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ctx,base,plan=context()
    key=ctx[-1]
    print("V3.1",args.stage,key,v.resolve_device("auto"),flush=True)
    if args.stage=="check":
        legacy_text()
        return
    ROOT.mkdir(exist_ok=True,parents=True)
    lock=ROOT/"full_plan.json"
    if lock.exists():
        v.require(v.read_json(lock)["key"]==key,"Source, package versions or data changed. Keep runs separate.")
    else:
        v.require(not (ROOT/"plan.json").exists(),"Separate standalone V3.1 runs from Kaggle runs")
        v.save(lock,dict(key=key,**plan))
    if args.stage in ("gpu","cpu"):
        for arm in (["p15","p30"] if args.stage=="gpu" else ["ridge","xgb","svr3","svr5"]):
            v.train(arm,ctx,args.workers)
        return
    audit(ctx[0])
    if args.stage=="all":
        # Overlap CPU tuning and GPU training. The two processes write disjoint arms.
        job=subprocess.Popen([sys.executable,"-u","-m","src.sensitivity.v31_run","cpu","--workers",str(args.workers)])
        try:
            for arm in v.PAT:
                v.train(arm,ctx,args.workers)
            annual(ctx,ROOT/"annual")
            v.require(job.wait()==0,"CPU branch failed. See log.")
        finally:
            if job.poll() is None:
                job.terminate()
                job.wait()
    if args.stage=="annual":
        annual(ctx,ROOT/"annual")
    if args.stage in ("all","evaluate"):
        for arm in v.ARMS:
            v.evaluate(arm,key,base)
        analyze(pd.read_parquet(ROOT/"annual/paired.parquet"),ROOT/"annual",base)
    if args.stage in ("all","economic"):
        economic(ROOT,pd.read_parquet(ROOT/"annual/paired.parquet"),list(v.ARMS))
    if args.stage in ("all","summary"):
        summarize()
    print("Finished",args.stage,flush=True)


if __name__=="__main__":
    main()
