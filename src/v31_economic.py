"""Price-index simulation. Cash earns zero. Signal at close, trade next open."""
import numpy as np
import pandas as pd
from . import v31 as v

COSTS = [0,5,10,25,50]
GAMMAS = [3,5,10]


def calendar(origins):
    px = pd.read_csv(v.REPO_ROOT/"dataset/2.0.0_return.csv",parse_dates=["Date"]).set_index("Date")
    ix = px.index.get_indexer(origins)
    v.require(ix.min()>=200 and (np.diff(ix)==1).all() and ix.max()+2<len(px), "Execution calendar")
    price = px.Open.to_numpy(float)
    r = price[ix+2]/price[ix+1]-1
    close = px.Close
    var = np.log(close).diff().rolling(60).var().loc[origins].to_numpy()
    trend = (close>close.rolling(200).mean()).loc[origins].to_numpy(float)
    v.require(np.isfinite(r).all() and (var>0).all(),"Price series")
    return pd.DataFrame(dict(origin=origins,entry=px.index[ix+1],exit=px.index[ix+2],
                             market=r,variance=var,trend=trend))


def simulate(weights,r):
    # Trades are changes in equity exposure relative to pre-trade wealth.
    # One-way costs are deducted from each day's simple return, including final exit.
    v.require(np.isfinite(weights).all() and weights.min()>=0 and weights.max()<=1,"weights")
    gross=weights*r
    drift=weights*(1+r)/(1+gross)
    turn=np.abs(weights-np.vstack([np.zeros_like(weights[:1]),drift[:-1]]))
    turn[-1]+=weights[-1]*(1+r[-1])
    return gross,turn


def metrics(r,gamma):
    avg=r.mean(axis=0)
    sd=r.std(axis=0,ddof=1)
    wealth=(1+r).cumprod(axis=0)
    peak=np.maximum(1,np.maximum.accumulate(wealth,axis=0))
    dd=(wealth/peak-1).min(axis=0)
    cagr=wealth[-1]**(252/len(r))-1
    downside=np.sqrt(np.square(np.minimum(r,0)).mean(axis=0))
    def ratio(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan),where=b>1e-14)
    return dict(cagr=cagr,annual_mean=252*avg,volatility=sd*np.sqrt(252),
                sharpe=ratio(avg,sd)*np.sqrt(252),sortino=ratio(avg,downside)*np.sqrt(252),
                calmar=ratio(cagr,-dd),max_drawdown=dd,wealth=wealth[-1],
                cer=252*(avg-gamma*sd**2/2),constant=sd<=1e-14)


def breakeven(g,t,gamma,base):
    # First positive crossing of the quadratic annual CER difference. Both pay the same fee.
    centered=g-g.mean(0)
    cov=(centered*(t-t.mean(0))).sum(0)/(len(g)-1)
    coeff=np.vstack([-gamma/2*t.var(0,ddof=1),gamma*cov-t.mean(0),
                     g.mean(0)-gamma/2*g.var(0,ddof=1)])
    values=[]
    for p in (coeff-coeff[:,[base]]).T:
        if p[2]<=1e-14:
            values.append(np.nan)
            continue
        roots=np.roots(p)
        values.append(min((z.real*1e4 for z in roots if abs(z.imag)<1e-10 and 0<z.real<=1),default=np.nan))
    return values


def schedules(signal,h,kind):
    if kind=="staggered":
        # Equal daily-reset sleeves, unused sleeves in cash during warm-up.
        total=np.cumsum(signal,axis=0)
        total[h:]-=total[:-h]
        return np.clip(total/h,0,1)
    # Renew the target every h sessions. Daily rebalance back to the last target.
    return signal[(np.arange(len(signal))//h)*h]


def evaluate_block(label,horizon,frame,cal):
    origins=pd.DatetimeIndex(cal.origin)
    h=int(horizon[:-1])
    targets={}
    for (model,seed),g in frame.groupby(["model","seed"],dropna=False):
        name=model if pd.isna(seed) else f"{model}_{int(seed)}"
        targets[name]=g.set_index("forecast_origin").y_pred.reindex(origins).to_numpy()
    for model,g in frame.groupby("model"):
        if g.seed.nunique()==10:
            targets[model+"_ensemble"]=g.groupby("forecast_origin").y_pred.mean().reindex(origins).to_numpy()
    hm=frame.drop_duplicates("forecast_origin").set_index("forecast_origin").y_hm.reindex(origins)
    f=np.column_stack([hm.to_numpy(),*targets.values()])
    v.require(np.isfinite(f).all(),"Incomplete economic panel")
    var=cal.variance.to_numpy()[:,None]
    ret=cal.market.to_numpy()[:,None]
    vol=np.minimum(1,.10/np.sqrt(252*var))
    names=["BuyHold","Cash","Vol10","SMA200","HM",*targets]
    rows=[]
    for gamma in GAMMAS:
        for method,raw in [("sign",(f>0).astype(float)),("mv",np.clip(np.expm1(f)/(gamma*h*var),0,1)),
                           ("vol_sign",vol*(f>0))]:
            for mode in (["staggered","renew"] if h>1 else ["staggered"]):
                w=np.column_stack([np.ones(len(cal)),np.zeros(len(cal)),vol,cal.trend,
                                   schedules(raw,h,mode)])
                gross,t=simulate(w,ret)
                be=breakeven(gross,t,gamma,4)
                bh=breakeven(gross,t,gamma,0)
                for fee in COSTS:
                    stats=metrics(gross-t*fee/1e4,gamma)
                    if fee==0:
                        zero=stats
                    for j,name in enumerate(names):
                        rows.append(dict(panel=label,horizon=h,strategy=method,schedule=mode,
                            gamma=gamma,bps=fee,model=name,annual_turnover=252*t[:,j].mean(),
                            mean_weight=w[:,j].mean(),break_even_vs_hm_bps=be[j],
                            break_even_vs_buyhold_bps=bh[j],
                            delta_cer_hm=stats["cer"][j]-stats["cer"][4],
                            delta_cer_buyhold=stats["cer"][j]-stats["cer"][0],
                            delta_sharpe_hm=stats["sharpe"][j]-stats["sharpe"][4],
                            cer_cost_effect=stats["cer"][j]-zero["cer"][j],
                            sharpe_cost_effect=stats["sharpe"][j]-zero["sharpe"][j],
                            **{k:arr[j] for k,arr in stats.items()}))
    return pd.DataFrame(rows)


def economic(root,annual,arms):
    dest=root/"economic"
    dest.mkdir(exist_ok=True,parents=True)
    old=pd.read_parquet(v.PROD/"predictions/holdout_predictions.parquet")
    cal=calendar(pd.DatetimeIndex(sorted(old.forecast_origin.unique())))
    v.write_csv_atomic(dest/"calendar.csv",cal)
    tables=[]
    for tag in ["v3",*arms,"annual"]:
        print("Economic",tag,flush=True)
        if tag=="annual":
            frame=annual
        elif tag=="v3":
            frame=old
        else:
            frame=pd.read_parquet(root/tag/"predictions/holdout_predictions.parquet")
            frame=frame[frame.model==v.ARMS[tag]]
        for h,part in frame.groupby("horizon"):
            tables.append(evaluate_block(tag,h,part,cal))
    out=pd.concat(tables,ignore_index=True)
    v.write_parquet_atomic(dest/"all.parquet",out)
    v.write_csv_atomic(dest/"primary.csv",out.query("gamma==5 and bps==10 and strategy=='mv' and schedule=='staggered'"))
    v.write_csv_atomic(dest/"cost_sensitivity.csv",out.query("strategy=='mv' and schedule=='staggered'"))
