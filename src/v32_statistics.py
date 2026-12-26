"""Statistical adapter for validated merged V3.2 prediction panels."""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from .v32 import OUT,ROOT,preflight,read,sha256_file,compute_dict_hash,write_json_atomic
from .training_v3.utils.io_atomic import write_csv_atomic
from .statistical_v31.data import H, MODELS, NEURAL, REGIMES, SEEDS, loss_estimands
from .statistical_v31.inference import ranking,h1_dm,ordered_scores,bootstrap_scores,adjust,rolling
from .statistical_v31.core import wald, block_means, block_starts, mc
from .v31_cash import allocations,net_components,cash_accrual,MODELS as PORTFOLIOS


class MarketPanel:
    def __init__(self,frame):
        self.dates=pd.DatetimeIndex(frame.forecast_origin.unique()).sort_values()
        self.labels={}
        self.loss={}
        self.seed_metrics=[]
        self.seed_ranks={}
        for h in H:
            g=frame[frame.horizon==f"{h}D"]
            sample=g.drop_duplicates("forecast_origin").set_index("forecast_origin").loc[self.dates]
            for reg in REGIMES:
                labels=sample[reg].to_numpy()
                if reg in self.labels:
                    np.testing.assert_array_equal(self.labels[reg],labels)
                self.labels[reg]=labels
            y=sample.y_true.to_numpy()
            base=(y-sample.y_hm.to_numpy())**2
            losses={}
            ranks=[]
            for m in MODELS:
                p=g[g.model==m].assign(key=lambda x:x.seed.fillna(-1)).pivot(
                    index="forecast_origin",columns="key",values="y_pred").loc[self.dates]
                if m in NEURAL:
                    p=p[SEEDS]
                values=p.to_numpy()
                for name,v in loss_estimands(y,values).items():
                    losses.setdefault(name,[base]).append(v)
                scores=1-((y[:,None]-values)**2).mean(0)/base.mean()
                ranks.append(np.broadcast_to(scores,(10,)))
                self.seed_metrics.append(dict(horizon=h,model=m,mean=scores.mean(),median=np.median(scores),
                    n_positive=sum(scores>0),minimum=min(scores),maximum=max(scores)))
            self.seed_ranks[h]=np.column_stack(ranks)
            for name,cols in losses.items():
                self.loss.setdefault(name,[]).append(np.column_stack(cols))
        self.loss={k:np.stack(v,axis=1) for k,v in self.loss.items()}
        self.denom=self.loss["reference"][:,:,0].mean(0)

    def skill(self,key):
        l=self.loss[key]
        return (l[:,:,:1]-l[:,:,1:])/self.denom[None,:,None]


def main():
    preflight()
    cfg=yaml.safe_load((ROOT/"configs/statistical_evaluation_v3_1.yaml").read_text())
    cfg["B"]=cfg["draws"]
    data={}
    for track in ["A","B"]:
        frame=pd.read_parquet(OUT/"merged"/track/"holdout_predictions.parquet")
        panel=MarketPanel(frame)
        data[track]=panel
        dest=OUT/"statistics"/track
        dest.mkdir(parents=True,exist_ok=True)
        input_files=[OUT/"merged"/track/"holdout_predictions.parquet",*sorted((ROOT/"src/statistical_v31").glob("*.py")),
                     Path(__file__),ROOT/"src/v31_cash.py",ROOT/"src/v32.py"]
        data_cfg=ROOT/"results/v31_cash/inputs"
        input_files+=list(sorted(data_cfg.glob("*.csv")))
        signature=compute_dict_hash([cfg,{f.name:sha256_file(f) for f in input_files}])
        for name,fn in [
            ("h1_dm",lambda:h1_dm(panel,cfg)),
            ("ranking",lambda:ranking(panel,cfg)),
            ("h2_h3",lambda:joint(panel,cfg)),
            ("rolling",lambda:{"h3_rolling":rolling(panel,cfg)}),
            ("cer",lambda:{"cer_price_and_cash":economic(frame,track,cfg)}),
        ]:
            cached_statistics(dest,name,signature,fn)

    original=MarketPanel(pd.read_parquet(ROOT/"results/training_v3/predictions/holdout_predictions.parquet"))
    compare(data["A"],original,cfg,"A_vs_V3")
    compare(data["B"],original,cfg,"Russell_vs_SP500")


def cached_statistics(dest,name,signature,fn):
    marker=dest/(name+".complete.json")
    if marker.is_file():
        old=read(marker)
        if old["signature"]==signature and all((dest/f).is_file() and sha256_file(dest/f)==h for f,h in old["files"].items()):
            print("SKIP verified statistical task",dest.name,name,flush=True)
            return
    print("RUN statistical task",dest.name,name,flush=True)
    outputs={}
    for file,frame in fn().items():
        path=dest/(file+".csv")
        write_csv_atomic(path,frame)
        outputs[path.name]=sha256_file(path)
    write_json_atomic(marker,dict(signature=signature,files=outputs))


def joint(panel,cfg):
    rows=[]
    for spec in panel.loss:
        grouped={}
        for meta,est,score in ordered_scores(panel,spec,retain_missing_regimes=True):
            meta.update(estimand=spec,sample="holdout")
            grouped.setdefault(len(score),[]).append((meta,est,score))
            for lag in cfg["lags"]:
                rows.append(dict(**meta,method="HAC",lag=lag,width=lag+1,
                     **wald(est,score,lag,cfg["covariance_rtol"])))
        for n,entries in grouped.items():
            for lag in cfg["lags"]:
                rows+=bootstrap_scores(entries,n,cfg,"DWB",lag+1,lag)
            for b in cfg["blocks"]:
                rows+=bootstrap_scores(entries,n,cfg,"stationary",b,cfg["primary_lag"])
    return {"h2_h3":adjust(rows,["test","regime","horizon","estimand","method","lag","width"])}

def compare(candidate,reference,cfg,label):
    """Matched-date differences in HM-normalised skill, retaining both markets' covariance."""
    np.testing.assert_array_equal(candidate.dates,reference.dates)
    if label=="A_vs_V3":
        np.testing.assert_allclose(candidate.denom,reference.denom,atol=1e-15,rtol=0)
    rows=[]
    for spec in ["reference","mean","ensemble"]:
        delta=candidate.skill(spec)-reference.skill(spec)
        base=delta.mean(0)
        for b in cfg["blocks"]:
            starts=block_starts(len(delta),b,cfg["B"],cfg["seed"]+b)
            sim=block_means(delta.reshape(len(delta),-1),b,starts).reshape(-1,*base.shape)
            for j,h in enumerate(H):
                for k,m in enumerate(MODELS):
                    diff=base[j,k]
                    reps=sim[:,j,k]
                    pv=mc(abs(reps-diff),abs(diff))
                    rows.append(dict(model=m,horizon=h,estimand=spec,block=b,delta_skill=diff,p=pv,
                        lower=2*diff-np.quantile(reps,.975),upper=2*diff-np.quantile(reps,.025)))
    write_csv_atomic(OUT/"statistics"/(label+".csv"),adjust(rows,["estimand","block"]))


def economic(frame,track,cfg):
    """Price-only allocations under zero cash, DTB3 or DGS3MO, no new predictions."""
    from .v32 import settings
    c=settings(track)
    px=pd.read_csv(ROOT/c["paths"]["raw_sp500"],parse_dates=["Date"]).set_index("Date")
    dates=pd.DatetimeIndex(frame.forecast_origin.unique()).sort_values()
    idx=px.index.get_indexer(dates)
    assert (idx>=0).all() and idx.max()+2<len(px)
    r=px.Open.iloc[idx+2].to_numpy()/px.Open.iloc[idx+1].to_numpy()-1
    days=(px.index[idx+2]-px.index[idx+1]).days.to_numpy()
    variance=np.log(px.Close).diff().rolling(60).var().loc[dates].to_numpy()
    cal=pd.DataFrame(dict(origin=dates,variance=variance))
    rates={"zero":np.zeros(len(dates))}
    for source in ("DTB3","DGS3MO"):
        q=pd.read_csv(ROOT/f"results/v31_cash/inputs/{source}.csv",index_col=0,parse_dates=True)[source]
        rates[source]=cash_accrual(q,dates,days,source)[2]
    names=["BH","HM",*[k.removesuffix("_42") for k in PORTFOLIOS]]
    rows=[]
    for h in H:
        g=frame[frame.horizon==f"{h}D"]
        p=g.loc[g.seed.isna()|g.seed.eq(42)].copy()
        p["key"]=p.model+np.where(p.seed.isna(),"","_42")
        for spec in ("reference","ensemble"):
            use=p.copy()
            if spec=="ensemble":
                lookup=g.groupby(["model","forecast_origin"]).y_pred.mean()
                use["y_pred"]=use.set_index(["model","forecast_origin"]).index.map(lookup)
            for risk,rule,schedule,w in allocations(use,cal,h):
                if (risk,rule,schedule)!=(5,"mv","staggered"):
                    continue
                for name,cash in rates.items():
                    gross,turn=net_components(w,r,cash)
                    net=gross-.001*turn
                    v=252*(net.mean(0)-2.5*net.var(0,ddof=1))
                    for b in cfg["blocks"]:
                        k=len(v)
                        draws=block_means(np.column_stack([net,net**2]),b,block_starts(len(net),b,cfg["B"],cfg["seed"]+b))
                        mean=draws[:,:k]
                        sim=252*(mean-2.5*(draws[:,k:]-mean**2)*len(net)/(len(net)-1))
                        for j in range(2,k):
                            for bm in (0,1):
                                diff=100*(v[j]-v[bm])
                                reps=100*(sim[:,j]-sim[:,bm])
                                rows.append(dict(horizon=h,estimand=spec,model=names[j],benchmark=names[bm],
                                    cash=name,block=b,delta_pp=diff,p=mc(abs(reps-diff),abs(diff)),
                                    lower_pp=2*diff-np.quantile(reps,.975),upper_pp=2*diff-np.quantile(reps,.025)))
    return adjust(rows,["estimand","cash","block"])



if __name__=="__main__":
    main()

