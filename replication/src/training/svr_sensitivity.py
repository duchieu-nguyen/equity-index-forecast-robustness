"""Prospective replay code for a post hoc, paired V3 SVR tolerance sensitivity.

Run from the replication directory: python -m src.training.svr_sensitivity
Production artifacts are inputs only. No prior-version fit or score is used.
"""
from __future__ import annotations
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from .data.dataset import load_verified_dataset
from .data.splits import get_holdout_split, get_outer_splits, prepare_tabular_split
from .data.calendar import purged_expanding_inner_cv, compute_target_end_dates
from .utils.config_loader import load_config, compute_dict_hash, get_repo_root
from .utils.io_atomic import (sha256_file, write_csv_atomic, write_json_atomic,
                              read_json, write_parquet_atomic)

ROOT = get_repo_root()
PROD = ROOT / "results/training_v3"
OUT = ROOT / "results/svr_tolerance_v3"
TIGHT = 1e-5
BASE = 1e-3


def run(workers):
    start = time.monotonic()
    cfg = load_config("configs/training/production.yaml")
    df, days, hashes = load_verified_dataset(cfg)
    original = read_json(PROD / "manifests/run_manifest.json")
    assert original["dataset_checksums"] == hashes and original["config_hash"] == cfg["_meta"]["config_hash"]
    assert sklearn.__version__ == original["environment"]["packages"]["scikit-learn"]
    assert SVR().tol == BASE
    settings = cfg["models"]["SVR"]
    grid = list(ParameterGrid(dict(kernel=[settings["kernel"]], C=settings["C"],
                                   gamma=settings["gamma"], epsilon=settings["epsilon"])))
    n_splits = cfg["protocol"]["inner_cv_splits"]
    assert len(grid) == 64 and n_splits == 3
    folds = get_outer_splits(df)
    horizon_steps = cfg["data"]["horizon_steps"]
    hold = get_holdout_split(df)
    signature = dict(data=hashes, training_config=original["config_hash"], tol=TIGHT,
                     sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                     sources={x:sha256_file(Path(__file__).parent/x) for x in
                              ("svr_sensitivity.py","data/dataset.py","data/calendar.py","data/splits.py")})
    run_key = compute_dict_hash(signature)
    work = OUT / "checkpoints" / run_key
    work.mkdir(parents=True, exist_ok=True)
    write_json_atomic(OUT / "experiment.json", dict(signature, run_key=run_key, base_tol=BASE,
        search="Exact minimum over 64 candidates. Stop only when partial nonnegative loss already exceeds an observed three-split sum.",
        design="Post hoc. Locked V3 winner vs same winner refitted vs full purged reselection. No choice based on holdout."))
    arrays, outer, records, baseline = {}, {}, {}, {}
    bounds = []
    for h,step in horizon_steps.items():
        for fold, dev, ev in [*folds, (0,*hold)]:
            tab = prepare_tabular_split(dev,ev,h,step,cfg["data"]["features"],days,scale=False)
            assert tab.sample_audit["outer_purged_obs"] == step-1
            outer[h,fold]=tab
            if not fold:
                continue
            base = read_json(PROD/f"validation/val_SVR_{h}_f{fold}/done.json")["best_params"]
            baseline[h,fold] = grid.index(base)
            splits = purged_expanding_inner_cv(tab.train_dates,step,n_splits,days)
            arrays[h,fold] = []
            for j,(tr,va) in enumerate(splits,1):
                sc = StandardScaler().fit(tab.X_train[tr])
                arrays[h,fold].append((sc.transform(tab.X_train[tr]),tab.y_train[tr],
                                      sc.transform(tab.X_train[va]),tab.y_train[va]))
                end = compute_target_end_dates(tab.train_dates[tr],step,days).max()
                assert end <= tab.train_dates[va[0]] and va[0]-tr[-1]==step
                bounds.append(dict(horizon=h,fold=fold,split=j,train_n=len(tr),val_n=len(va),
                    purge=step-1,last_label=end,first_inner=tab.train_dates[va[0]],
                    outer_last_label=tab.sample_audit["max_train_target_end_date"],
                    first_outer=tab.sample_audit["first_eval_date"]))
    write_csv_atomic(OUT/"boundaries.csv", pd.DataFrame(bounds))
    def fit(X,y,Z,i,tol):
        model=SVR(cache_size=settings["cache_size_mb"],tol=tol,**grid[i]).fit(X,y)
        if model.fit_status_:
            raise RuntimeError("Unconverged SVR fit")
        return model.predict(Z),int(model.n_iter_),len(model.support_)
    def candidate(key,bound):
        h,fold,i = key
        path=work/f"{h}_f{fold}_{i}.json"
        if path.is_file():
            return read_json(path)
        begin=time.monotonic()
        losses,iterations=[],[]
        for X,y,Z,v in arrays[h,fold]:
            pred,it,_=fit(X,y,Z,i,TIGHT)
            losses.append(float(np.mean((v-pred)**2)))
            iterations.append(it)
            if not np.isfinite(losses[-1]):
                raise ArithmeticError(key)
            if sum(losses)>bound+1e-14:
                break
        rec=dict(horizon=h,fold=fold,index=i,**grid[i],tol=TIGHT,
                 losses=losses,iterations=iterations,seconds=time.monotonic()-begin)
        write_json_atomic(path,rec)
        return rec
    def process(keys,pool,limits):
        pending={pool.submit(candidate,k,limits.get(k[:2],np.inf)):k for k in keys}
        for f in as_completed(pending):
            k=pending[f]
            records[k]=f.result()
            if len(records)%25==0:
                print(f"{len(records)}/1600 candidates, {time.monotonic()-start:.1f} s",flush=True)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        process([(*key,i) for key,i in baseline.items()],pool,{})
        limits={k:sum(records[(*k,i)]["losses"]) for k,i in baseline.items()}
        # Schedule expensive configurations early. Final ranking is in ParameterGrid order.
        keys=[(h,f,i) for h,f in arrays for i in range(64) if i!=baseline[h,f]]
        def priority(key):
            h,fold,i=key
            b=grid[i]
            return (b["C"], -b["epsilon"], b["gamma"] in ("scale",0.1),fold==5,fold)
        process(sorted(keys,key=priority,reverse=True),pool,limits)
    assert len(records)==1600
    winners={}
    candidates=[]
    for key in arrays:
        eligible=[(sum(records[(*key,i)]["losses"])/3,i) for i in range(64)
                  if len(records[(*key,i)]["losses"])==3]
        minimum,winners[key]=min(eligible)
        for i in range(64):
            rec=records[(*key,i)]
            losses=rec["losses"]
            complete=len(losses)==3
            assert complete or sum(losses)>3*minimum
            candidates.append(dict(**rec,complete=complete,lower_bound=sum(losses)/3,
                                   cv_mse=sum(losses)/3 if complete else None,
                                   selected=i==winners[key]))
    write_csv_atomic(OUT/"grid.csv",pd.DataFrame(candidates))
    selections=[]
    scores=[]
    for kind in ("validation","holdout"):
        data=pd.read_parquet(PROD/f"predictions/{kind}_predictions.parquet")
        data=data.loc[data.model=="SVR"].copy()
        for (h,fold),g in data.groupby(["horizon","fold"]):
            g=g.sort_values("forecast_origin")
            tab=outer[h,fold]
            assert pd.DatetimeIndex(g.forecast_origin).equals(tab.eval_dates)
            np.testing.assert_allclose(g.y_true,tab.y_eval,rtol=0,atol=1e-15)
            np.testing.assert_allclose(g.y_hm,tab.y_hm,rtol=0,atol=1e-15)
            sc=StandardScaler().fit(tab.X_train)
            X=sc.transform(tab.X_train)
            Z=sc.transform(tab.X_eval)
            old=baseline[h,fold or 5]
            new=winners[h,fold or 5]
            for variant,ix,tol in [("base",old,BASE),("fixed",old,TIGHT),("retuned",new,TIGHT)]:
                pred,it,nsv=fit(X,tab.y_train,Z,ix,tol)
                if variant=="base":
                    np.testing.assert_allclose(pred,g.y_pred,rtol=0,atol=1e-12)
                row=g[["forecast_origin","target_end_date","horizon","fold","y_true","y_hm"]].copy()
                row["variant"]=variant
                row["sample"]=kind
                row["y_pred"]=pred
                scores.append(row)
                selections.append(dict(sample=kind,horizon=h,fold=fold,variant=variant,
                    **grid[ix],tol=tol,index=ix,iterations=it,n_support=nsv,n=len(pred),
                    max_diff_from_production=np.max(np.abs(pred-g.y_pred.to_numpy()))))
    write_csv_atomic(OUT/"selections.csv",pd.DataFrame(selections))
    write_parquet_atomic(OUT/"paired_predictions.parquet",pd.concat(scores,ignore_index=True))
    summary=dict(run_key=run_key, seconds=time.monotonic()-start, candidates=len(candidates),
                 inner_fits=sum(len(r["losses"]) for r in candidates),
                 complete=sum(r["complete"] for r in candidates),outer_fits=len(selections),
                 changed=[key for key in baseline if winners[key]!=baseline[key]])
    write_json_atomic(OUT/"fit_summary.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=12)
    run(ap.parse_args().workers)
