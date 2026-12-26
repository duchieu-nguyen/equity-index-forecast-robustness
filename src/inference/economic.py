"""Paired CER inference at frozen target weights, with matched net returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import block_means,block_starts,mc
from .data import ROOT,H,require
from .inference import adjust
from src.sensitivity.v31_cash import allocations,net_components,MODELS as PORTFOLIOS


def cer(mean:np.ndarray,squares:np.ndarray,n:int,gamma:float) -> np.ndarray:
    """Sample-variance CER in annualised return units."""
    return 252*(mean-gamma/2*(squares-mean**2)*n/(n-1))


def evaluate(cfg:dict) -> dict:
    folder=ROOT/"results/v31_cash"
    cal=pd.read_csv(folder/"calendar.csv",parse_dates=["origin","entry","exit"])
    n=len(cal)
    starts={b:block_starts(n,b,cfg["B"],cfg["seed"]+b) for b in cfg["blocks"]}
    audit=pd.read_csv(folder/"results.csv").set_index(
        ["panel","horizon","strategy","schedule","gamma","bps","equity","cash","model"])
    scenarios=[("market","zero"),("market","DTB3"),("market","DGS3MO"),
               ("TR","zero"),("TR","DTB3"),("TR","DGS3MO")]
    names=["BuyHold","HM",*PORTFOLIOS]
    labels=["BuyHold","HM",*[name.removesuffix("_42") for name in PORTFOLIOS]]
    inputs={"v3":ROOT/"results/training_v3/predictions/holdout_predictions.parquet",
            "annual":ROOT/"results/v31/annual/paired.parquet"}
    rows=[]
    check_rows=[]
    distribution=[]
    for panel,f in inputs.items():
        all_=pd.read_parquet(f)
        data=all_[all_.seed.isna()|(all_.seed==42)].copy()
        data["key"]=data.model+np.where(data.seed.isna(),"","_42")
        for h in H:
            group=data.loc[data.horizon.eq(f"{h}D")]
            g=all_.loc[all_.horizon.eq(f"{h}D")]
            ensemble_group=group.copy()
            ensemble_group["y_pred"]=ensemble_group.set_index(["model","forecast_origin"]).index.map(
                g.groupby(["model","forecast_origin"]).y_pred.mean()).to_numpy()
            for estimator,frame in [("reference",group),("ensemble",ensemble_group)]:
                for risk,rule,schedule,w in allocations(frame,cal,h):
                    primary=(risk,rule,schedule)==(5,"mv","staggered")
                    if estimator=="ensemble" and not primary:
                        continue
                    for equity,cash in scenarios if primary else [("market","zero")]:
                        for fee in [0,5,10,25,50] if primary and (equity,cash,estimator)==("market","zero","reference") else [10]:
                            gross,t=net_components(w,cal[equity].values,cal[cash].values)
                            net=gross-fee*1e-4*t
                            scores=cer(net.mean(0),(net**2).mean(0),n,risk)
                            if estimator=="reference":
                                stored=np.array([audit.loc[(panel,h,rule,schedule,risk,fee,equity,cash,name),"cer"] for name in names])
                                error=np.max(abs(scores-stored))
                                require(error<1e-10,"Failed frozen CER reproduction")
                                check_rows.append(dict(panel=panel,horizon=h,rule=rule,schedule=schedule,risk=risk,
                                                       fee=fee,equity=equity,cash=cash,abs_error=error))
                            grid=cfg["blocks"] if primary and fee==10 else [cfg["primary_block"]]
                            moments=np.column_stack([net,net**2])
                            for b in grid:
                                moments_boot=block_means(moments,b,starts[b])
                                draws=cer(moments_boot[:,:len(names)],moments_boot[:,len(names):],n,risk)
                                for j,name in enumerate(labels[2:],2):
                                    for ib,bm in ((0,"BH"),(1,"HM")):
                                        point=(scores[j]-scores[ib])*100
                                        reps=(draws[:,j]-draws[:,ib])*100
                                        q=np.quantile(reps,[.025,.975])
                                        row=dict(panel=panel,horizon=h,model=name,benchmark=bm,estimand=estimator,
                                                 rule=rule,schedule=schedule,risk=risk,fee=fee,equity=equity,cash=cash,
                                                 block=b,delta_pp=point,delta_bp=point*100,cer=100*scores[j],
                                                 comparator_cer=100*scores[ib],se_pp=reps.std(ddof=1),
                                                 lower_pp=2*point-q[1],upper_pp=2*point-q[0],
                                                 p=mc(abs(reps-point),abs(point)),valid_draws=len(reps))
                                        rows.append(row)
                                        if primary and fee==10 and panel=="v3" and estimator=="reference" and b==cfg["primary_block"]:
                                            distribution.append(reps)
            print("CER",panel,h,flush=True)
    cols=["panel","estimand","rule","schedule","risk","fee","equity","cash","block"]
    a=adjust(rows,cols)
    p=cfg["primary_block"]
    primary=a.query("panel=='v3' and estimand=='reference' and risk==5 and rule=='mv' and schedule=='staggered' and fee==10 and equity=='market' and cash=='zero'")
    authoritative=a.query("panel=='v3' and estimand=='reference' and risk==5 and rule=='mv' and schedule=='staggered' and fee==10 and block==@p").reset_index(drop=True)
    assert len(authoritative)==len(distribution)
    return dict(cer_reproduction=pd.DataFrame(check_rows),delta_cer_inference=primary,
                delta_cer_bootstrap=authoritative.assign(draw_index=np.arange(len(authoritative))),
                delta_cer_bootstrap_draws=np.stack(distribution),delta_cer_holm=a,
                delta_cer_block_sensitivity=primary,delta_cer_economic_specifications=a)


