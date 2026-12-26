"""Read and validate the immutable dated predictions and replication inputs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
STORE=ROOT/"results/training_v3/predictions"
EVAL=ROOT/"results/evaluation_v3/reference"
ALT=ROOT/"results/v31/xgb/predictions/holdout_predictions.parquet"
REPORT=ROOT/"reports/v3_1"
OUT=ROOT/"outputs/v3_1"
MODELS=["ARIMA","Ridge","SVR","XGBoost","LSTM","Transformer","TCN","TSMixer"]
H=[1,5,20,60,120]
NEURAL=set(MODELS[4:])
SEEDS=[42,101,202,303,404,505,606,707,808,909]
REGIMES=["regime_20_33_67","regime_10_33_67","regime_60_33_67","regime_20_25_75","regime_20_20_80"]
COLS=["forecast_origin","target_end_date","horizon","model","seed","y_true","y_pred","y_hm",*REGIMES]


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def loss_estimands(y: np.ndarray,p: np.ndarray) -> dict[str,np.ndarray]:
    """Reference, average loss, ensemble and leave-reference-out losses."""
    all_loss=(y[:,None]-p)**2
    ref=all_loss[:,0]
    avg=all_loss.mean(1)
    ensemble=(y-p.mean(1))**2
    np.testing.assert_allclose(avg,ensemble+p.var(1),atol=1e-14,rtol=1e-13)
    return dict(reference=ref,mean=avg,ensemble=ensemble,
                excluding42=all_loss[:,1:].mean(1) if p.shape[1]>1 else ref)


class Panel:
    def __init__(self,file:Path, sample:str, original:Panel|None=None):
        f=pd.read_parquet(file,columns=COLS)
        require(not f.duplicated(["forecast_origin","horizon","model","seed"]).any(),f"Duplicates {sample}")
        require(np.isfinite(f[["y_true","y_hm","y_pred"]]).all().all(),f"Nonfinite predictions {sample}")
        require(set(f.model)==set(MODELS) and set(f.horizon)=={f"{h}D" for h in H},f"Missing panel {sample}")
        self.dates=pd.DatetimeIndex(f.forecast_origin.unique()).sort_values()
        dates=self.dates
        px=pd.read_csv(ROOT/"dataset/1.0.0_sp500.csv",parse_dates=["Date"]).set_index("Date")
        ix=px.index.get_indexer(dates)
        require((ix>=0).all() and (np.diff(ix)==1).all(),"Gapped price calendar")
        self.ys=[]
        self.hm=[]
        self.labels={}
        self.forecasts={}
        self.loss={k:[] for k in ["reference","mean","ensemble","excluding42"]}
        self.integrity=[]
        self.seed_metrics=[]
        self.seed_ranks={}
        for h in H:
            g=f[f.horizon==f"{h}D"]
            compare=["y_true","y_hm","target_end_date",*REGIMES]
            require(g.groupby("forecast_origin")[compare].nunique(dropna=False).eq(1).all().all(),"Unmatched values at origin")
            a=g.drop_duplicates("forecast_origin").set_index("forecast_origin").loc[dates]
            require(pd.DatetimeIndex(a.target_end_date).equals(px.index[ix+h]),"Wrong completion dates")
            target=np.log(px.Close.iloc[ix+h].values/px.Close.iloc[ix].values)
            np.testing.assert_allclose(a.y_true,target,atol=2e-12,rtol=0)
            for reg in REGIMES:
                labels=a[reg].to_numpy()
                require(set(labels)=={"Low","High","Normal"},"Empty regime")
                if reg not in self.labels:
                    self.labels[reg]=labels
                np.testing.assert_array_equal(labels,self.labels[reg])
            y=a.y_true.to_numpy()
            hm=a.y_hm.to_numpy()
            self.ys.append(y)
            self.hm.append(hm)
            base=(y-hm)**2
            preds=[]
            loss={k:[base] for k in self.loss}
            for name in MODELS:
                z=g[g.model==name]
                available=sorted(z.seed.dropna().unique().tolist())
                if name in NEURAL and sample!="validation":
                    require(available==SEEDS and not z.seed.isna().any(),"Seed mismatch")
                    order=SEEDS
                else:
                    require((available==[42] and not z.seed.isna().any()) or
                            (not available and z.seed.isna().all()),"Expected single reference")
                    order=available or [-1]
                seed=z.seed.fillna(-1)
                p=z.assign(seed=seed).pivot(index="forecast_origin",columns="seed",values="y_pred").loc[dates,order].to_numpy()
                require(np.isfinite(p).all(),f"Incomplete dates {name}")
                self.forecasts[h,name]=p
                self.integrity.append(dict(sample=sample,horizon=h,model=name,rows=len(z),runs=len(order),
                                           origins=len(dates),first=str(dates[0].date()),last=str(dates[-1].date()),
                                           duplicate_keys=0,missing_dates=0,nonfinite=0,benchmark_aligned=True,
                                           target_max_abs_error=np.max(abs(a.y_true-target))))
                for k,v in loss_estimands(y,p).items():
                    loss[k].append(v)
                s=1-((y[:,None]-p)**2).mean(0)/base.mean()
                preds.append(np.broadcast_to(s,(10,)) if len(s)==1 else s)
                self.seed_metrics.append(dict(horizon=h,model=name,n_runs=len(s),mean=s.mean(),
                    median=np.median(s),sd=s.std(ddof=1) if len(s)>1 else np.nan,
                    minimum=s.min(),maximum=s.max(),n_positive=(s>0).sum(),
                    all_positive=(s>0).all(),all_negative=(s<0).all()))
            self.seed_ranks[h]=np.column_stack(preds)
            for k,v in loss.items():
                self.loss[k].append(np.column_stack(v))
        self.ys=np.column_stack(self.ys)
        self.hm=np.column_stack(self.hm)
        self.loss={k:np.stack(v,axis=1) for k,v in self.loss.items()}
        self.denom=self.loss["reference"][:,:,0].mean(0)
        require((self.denom>0).all(),"Degenerate benchmark")
        if original:
            np.testing.assert_array_equal(dates,original.dates)
            np.testing.assert_array_equal(self.ys,original.ys)
            np.testing.assert_array_equal(self.hm,original.hm)
            for reg in REGIMES:
                np.testing.assert_array_equal(self.labels[reg],original.labels[reg])
            for k,v in self.forecasts.items():
                if k[1]!="XGBoost":
                    np.testing.assert_array_equal(v,original.forecasts[k])

    def skill(self,k:str) -> np.ndarray:
        loss=self.loss[k]
        return (loss[:,:,:1]-loss[:,:,1:])/self.denom[None,:,None]


def audit(hold:Panel,val:Panel,alt:Panel) -> float:
    REPORT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(hold.integrity+val.integrity+alt.integrity).to_csv(REPORT/"prediction_integrity.csv",index=False)
    pd.DataFrame([
        ("Holdout reference and ten trained neural seeds",STORE/"holdout_predictions.parquet","verified"),
        ("Validation reference",STORE/"validation_predictions.parquet","verified"),
        ("Benchmark forecasts",STORE/"benchmark_predictions.parquet","available"),
        ("Paired XGBoost alternative",ALT,"verified"),
        ("Annual predictions",ROOT/"results/v31/annual/paired.parquet","available"),
        ("Economic calendar and income proxies",ROOT/"results/v31_cash/calendar.csv","available"),
    ],columns=["purpose","path","status"]).assign(
        exists=lambda x:x.path.map(Path.exists)).to_csv(REPORT/"data_availability_matrix.csv",index=False)
    acc=pd.read_csv(EVAL/"reference_accuracy.csv").set_index(["horizon","model"])
    measured=hold.skill("reference").mean(0).ravel()
    old=acc.loc[[(f"{h}D",m) for h in H for m in MODELS]].oos_r2
    error=np.max(np.abs(measured-old))
    require(error<1e-12,"Reference score reproduction failed")
    d=hold.dates
    count=[int(((d.year>=a)&(d.year<=b)).sum()) for a,b in [(2021,2022),(2023,2024),(2025,2026)]]
    regimes=pd.Series(hold.labels[REGIMES[0]]).value_counts().to_dict()
    (REPORT/"baseline_reproduction.md").write_text(
        f"# Baseline reproduction\n\nMaximum absolute discrepancy in 40 reference OOS R² scores: {error:.3g}.\n\n"
        f"Holdout blocks: {count}. Earlier origins excluded from calendar H3: {len(d)-sum(count)}. "
        f"Primary state counts: {regimes}.\n\n"
        "Target end dates and cumulative close-to-close log returns were recomputed from saved prices. "
        "All model targets, HM and regime labels align across dates, horizons and paired XGBoost specifications.\n",encoding="utf8")
    return error

