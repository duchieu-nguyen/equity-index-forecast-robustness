"""Evaluate pre-specified loss and portfolio estimands on frozen predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .core import (block_means,block_starts,difference,dm,interaction,mc,mcs,
                   multiplier_batches,rank_bands,regression,stationary_indices,top_credit,wald)
from .data import EVAL,H,MODELS,REGIMES,SEEDS,Panel
from ..evaluation_v3.bootstrap.mbb import draw_moving_block_indices
from ..evaluation_v3.inference.hac_wald import newey_west_covariance
from ..evaluation_v3.inference.holm import holm_bonferroni


def adjust(rows:list[dict],family:list[str],p:str="p") -> pd.DataFrame:
    frame=pd.DataFrame(rows)
    frame["holm_p"]=frame.groupby(family,dropna=False)[p].transform(lambda z:holm_bonferroni(z)[0])
    return frame


def ranking(panel:Panel,cfg:dict) -> dict:
    """MCS per horizon and distinct time-series and training-run rank summaries."""
    labels=["HM",*MODELS]
    trace,bounds,pairs,descriptive,ranks,reversals=[],[],[],[],[],[]
    estimands=["reference","mean","ensemble"]
    for hi,h in enumerate(H):
        seeds=-panel.seed_ranks[h]
        position=stats.rankdata(seeds,axis=1)
        for mi,model in enumerate(MODELS):
            r=position[:,mi]
            ranks.append(dict(model=model,horizon=h,seed42_rank=r[0],mean_rank=r.mean(),median_rank=np.median(r),
               sd_rank=r.std(ddof=1),best_rank=r.min(),worst_rank=r.max(),
               top1=top_credit(seeds,1)[:,mi].mean(),top3=top_credit(seeds,3)[:,mi].mean(),
               aggregate_rank=stats.rankdata(panel.loss["mean"][:,hi,1:].mean(0))[mi],
               ensemble_rank=stats.rankdata(panel.loss["ensemble"][:,hi,1:].mean(0))[mi]))
        for s,vector in zip(SEEDS,seeds):
            reversals.append(dict(horizon=h,seed=s,kendall_tau_b=stats.kendalltau(seeds[0],vector).statistic))
        for i in range(8):
            for j in range(i+1,8):
                diff=seeds[:,i]-seeds[:,j]
                reversals.append(dict(horizon=h,model=MODELS[i],comparator=MODELS[j],
                                      seed_sign_reversal_fraction=np.mean(diff*diff[0]<0)))
        for spec in estimands:
            x=panel.loss[spec][:,hi,:]/panel.denom[hi]
            loss=x.mean(0)
            for b in cfg["blocks"]:
                draws=block_means(x,b,block_starts(len(x),b,cfg["B"],cfg["seed"]+b))
                for kind in ("TR","Tmax"):
                    for step,row in enumerate(mcs(loss,draws,kind),1):
                        trace.append(dict(estimand=spec,horizon=h,block=b,kind=kind,n_draws=len(draws),
                                          step=step,removed=labels[row["model_index"]],
                                          active=";".join(labels[k] for k in row["active"]),
                                          stat=row["stat"],step_p=row["step_p"],mcs_p=row["mcs_p"],
                                          degenerate_contrasts=row["degenerate"]))
                for level in cfg["levels"]:
                    lo,hi_rank,i,j,diff,ll,uu,crit=rank_bands(loss,draws,level)
                    for k,label in enumerate(labels):
                        bounds.append(dict(model=label,horizon=h,estimand=spec,block=b,level=level,
                            observed_rank=stats.rankdata(loss)[k],lower=lo[k],upper=hi_rank[k],critical=crit))
                    for a,z,delta,lower,upper in zip(i,j,diff,ll,uu):
                        frequency=np.mean((draws[:,a]-draws[:,z])*delta<0) if delta!=0 else np.nan
                        pairs.append(dict(horizon=h,model=labels[a],comparator=labels[z],estimand=spec,block=b,
                            level=level,diff=delta,lower=lower,upper=upper,bootstrap_reversal_frequency=frequency))
                dr=draws[:,1:]
                rs=stats.rankdata(dr,axis=1)
                for k,label in enumerate(MODELS):
                    descriptive.append(dict(horizon=h,model=label,estimand=spec,block=b,n_draws=len(draws),
                        observed_rank=stats.rankdata(loss[1:])[k],mean_rank=rs[:,k].mean(),median_rank=np.median(rs[:,k]),
                        q05=np.quantile(rs[:,k],.05),q95=np.quantile(rs[:,k],.95),
                        top1=top_credit(dr,1)[:,k].mean(),top3=top_credit(dr,3)[:,k].mean()))
    step=pd.DataFrame(trace)
    membership=pd.concat([step.assign(level=c,included=step.mcs_p>1-c) for c in cfg["levels"]])
    member=membership[membership.included]
    group=["horizon","estimand","block","kind","level"]
    summary=member.groupby(group).agg(size=("removed","size"),surviving=("removed",";".join),
                    hm_retained=("removed",lambda s:s.eq("HM").any())).reset_index()
    for ix,row in summary.iterrows():
        idx=H.index(row.horizon)
        loss=panel.loss[row.estimand][:,idx,:].mean(0)
        summary.loc[ix,"observed_leader"]=labels[loss.argmin()]
        summary.loc[ix,"initial_candidates"]=";".join(labels)
    b=cfg["primary_block"]
    return dict(mcs_results=summary,mcs_membership=membership,mcs_elimination_trace=step,
                mcs_block_sensitivity=summary.query("kind == 'TR'"),
                mcs_specification_comparison=summary.query("block == @b and kind == 'TR'"),
                ranking_seed_stability=pd.DataFrame(ranks),ranking_bootstrap=pd.DataFrame(descriptive),
                ranking_pairwise=pd.DataFrame(pairs),ranking_simultaneous_bounds=pd.DataFrame(bounds),
                ranking_reversal=pd.DataFrame(reversals))


def h1_dm(panel:Panel,cfg:dict) -> dict:
    """Loss identities, analytical H1, DM–HLN and H1 block checks."""
    n=len(panel.dates)
    R=difference(len(H))
    dms,metrics,h1,boot=[],[],[],[]
    ix={b:draw_moving_block_indices(n,b,cfg["B"],cfg["seed"]+b) for b in cfg["blocks"]}
    for spec in panel.loss:
        d=panel.skill(spec)
        for k,model in enumerate(MODELS):
            x=d[:,:,k]
            y=x@R.T
            m=y.mean(0)
            for l in cfg["lags"]:
                h1.append(dict(model=model,estimand=spec,lag=l,method="HAC",
                          **wald(m,y,l,cfg["covariance_rtol"])))
            l=cfg["primary_lag"]
            obs=wald(m,y,l,cfg["covariance_rtol"])
            centered=y-m
            for b,indices in ix.items():
                if obs["status"]=="ok":
                    draws,valid=studentized_means(centered,indices,l,cfg["covariance_rtol"])
                    p=mc(draws,obs["stat"]) if valid==len(indices) else np.nan
                else:
                    p,valid=np.nan,0
                boot.append(dict(model=model,estimand=spec,lag=l,method="MBB",block=b,p=p,
                                 valid_draws=valid,n_draws=cfg["B"],stat=obs["stat"],status=
                                 "ok" if valid==cfg["B"] else "invalid_draws"))
            for i,h in enumerate(H):
                raw=x[:,i]*panel.denom[i]
                se=np.sqrt(newey_west_covariance(raw,l)[0,0]/n)
                metrics.append(dict(model=model,horizon=h,estimand=spec,n=n,oos_r2=x[:,i].mean(),
                                    mean_loss_difference=raw.mean(),hac_se=se,hac_lag=l))
                for bart in (False,True):
                    dms.append(dict(model=model,horizon=h,estimand=spec,bartlett=bart,**dm(raw,h,bart)))
        print("Aggregate H1 and DM",spec,flush=True)
    a=adjust(dms,["horizon","estimand","bartlett"]).rename(columns={"holm_p":"holm_horizon"})
    a["holm_40"]=a.groupby(["estimand","bartlett"]).p.transform(lambda z:holm_bonferroni(z)[0])
    m=pd.DataFrame(metrics)
    return dict(multi_seed_aggregate_metrics=m,multi_seed_dm_hln=a,
                multi_seed_h1=pd.concat([adjust(h1,["estimand","lag"]),adjust(boot,["estimand","block"])]),
                multi_seed_excluding_42=m.query("estimand=='excluding42'"),
                multi_seed_ensemble_comparison=pd.DataFrame(panel.seed_metrics).merge(
                    m.pivot(index=["model","horizon"],columns="estimand",values="oos_r2").reset_index(),
                    on=["model","horizon"]))


def studentized_means(centered:np.ndarray,idx:np.ndarray,lag:int,tol:float):
    """Vectorised Bartlett via zero-padded moving sums; reject singular draws."""
    n,k=centered.shape
    width=lag+1
    out=[]
    for i in range(0,len(idx),160):
        data=centered[idx[i:i+160]]
        mean=data.mean(1)
        u=data-mean[:,None,:]
        pref=np.pad(u.cumsum(1),((0,0),(width, width-1),(0,0)))
        windows=(pref[:,width:]-pref[:,:-width])/np.sqrt(width)
        lrv=windows.transpose(0,2,1)@windows/n
        eigen=np.linalg.eigvalsh(lrv)
        valid=(eigen[:,0]>tol*eigen[:,-1])&(eigen[:,-1]>0)
        m=mean[valid]
        out.extend(n*np.sum(m*np.linalg.solve(lrv[valid],m[...,None])[...,0],axis=1))
    return np.asarray(out),len(out)


def ordered_scores(panel:Panel,spec:str,include_regimes:bool=True,*,retain_missing_regimes:bool=False):
    """Return estimated restrictions and their joint dated score contributions."""
    x=panel.skill(spec)
    n=len(x)
    ri=interaction(len(H))
    if include_regimes:
        for reg,labels in panel.labels.items():
            z=np.column_stack([np.ones(n),labels=="Low",labels=="High"]).astype(float)
            missing=[label for label in ("Low","Normal","High") if not np.any(labels==label)]
            design={"missing_regimes":",".join(missing)} if retain_missing_regimes else {}
            for k,m in enumerate(MODELS):
                if missing and retain_missing_regimes:
                    # Keep the planned full restriction in the output. Zero scores
                    # trigger the existing singular-Wald path, with no p-value.
                    estimate=np.full(len(ri),np.nan)
                    score=np.zeros((n,len(ri)))
                else:
                    coeff,inf=regression(x[:,:,k],z)
                    estimate,score=ri@coeff,inf@ri.T
                yield dict(test="interaction",regime=reg,model=m,horizon=0,**design),estimate,score
                for j,h in enumerate(H):
                    g=x[:,j,k,None]*z
                    yield dict(test="parity",regime=reg,model=m,horizon=h,**design),g.mean(0),g
    years=panel.dates.year.to_numpy()
    calendar=(years-2015)//2 if not include_regimes else (years-2021)//2
    keep=(calendar>=0)&(calendar<=2)
    z=(calendar[keep,None]==np.arange(3)).astype(float)
    C=difference(3)
    for k,m in enumerate(MODELS):
        for j,h in enumerate(H):
            y=x[keep,j,k,None]
            coeff,inf=regression(y,z)
            yield dict(test="calendar",regime="calendar",model=m,horizon=h),C@coeff,inf@C.T


def bootstrap_scores(entries:list,n:int,cfg:dict,method:str,width:int,lag:int):
    """Resample all dated score columns together; one BLAS operation per chunk."""
    if not entries:
        return []
    scores=np.column_stack([x[2] for x in entries])
    scores-=scores.mean(0)
    sims=np.empty((cfg["B"],scores.shape[1]))
    if method=="DWB":
        offset=0
        for mult in multiplier_batches(n,width,cfg["B"],cfg["seed"]+width):
            sims[offset:offset+len(mult)]=mult@scores/n
            offset+=len(mult)
    elif method=="stationary":
        rng=stationary_indices(n,width,cfg["B"],cfg["seed"]+width)
        for i in range(0,len(rng),128):
            indices=rng[i:i+128]
            counts=np.zeros((len(indices),n))
            np.add.at(counts,(np.arange(len(indices))[:,None],indices),1)
            sims[i:i+len(indices)]=counts@scores/n
    else:
        raise ValueError(method)
    rows=[]
    j=0
    for meta,theta,score in entries:
        q=len(theta)
        ww=wald(theta,score,lag,cfg["covariance_rtol"],sims[:,j:j+q])
        rows.append(dict(**meta,method=method,width=width,lag=lag,lag_spec=str(lag),n=n,n_draws=cfg["B"],
                         hac_p=ww.pop("p"),p=ww.pop("bootstrap_p",np.nan),**ww))
        j+=q
    return rows


def joint_inference(hold:Panel,val:Panel,cfg:dict) -> dict:
    """Holdout CPA/interaction/calendar and validation calendar, preserving labels."""
    rows=[]
    for sample,p in [("holdout",hold),("validation",val)]:
        specs=p.loss if sample=="holdout" else ["reference"]
        for spec in specs:
            partitions={}
            for meta,theta,score in ordered_scores(p,spec,sample=="holdout"):
                meta.update(sample=sample,estimand=spec)
                partitions.setdefault(len(score),[]).append((meta,theta,score))
                lag_specs = [(str(l),l) for l in cfg["lags"]]
                if meta["test"]=="parity":
                    lag_specs += [("hminus1",meta["horizon"]-1)]
                for lag_spec,l in lag_specs:
                    ww=wald(theta,score,l,cfg["covariance_rtol"])
                    rows.append(dict(**meta,method="HAC",lag=l,lag_spec=lag_spec,width=l+1,n=len(score),hac_p=ww["p"],**ww))
            for n,items in partitions.items():
                # Bootstrap all three loss estimands on the baseline and report
                # four additional regime definitions for the reference robustness.
                selected=items if spec=="reference" else [a for a in items if a[0]["regime"] in (REGIMES[0],"calendar")]
                for l in cfg["lags"]:
                    rows+=bootstrap_scores(selected,n,cfg,"DWB",l+1,l)
                for b in cfg["blocks"]:
                    rows+=bootstrap_scores(selected,n,cfg,"stationary",b,cfg["primary_lag"])
            print("H2/H3",sample,spec,flush=True)
    a=adjust(rows,["test","regime","horizon","sample","estimand","method","lag_spec","width"])
    t=cfg["primary_lag"]
    b=cfg["primary_block"]
    # Verify that the alternative score representation reproduces the original HAC calculations.
    for test,file in [("parity","h2_gw_cpa"),("interaction","h2_horizon_regime_interaction"),
                      ("calendar","h3_calendar_blocks_holdout"),("calendar","h3_calendar_blocks_validation")]:
        enc="validation" if file.endswith("validation") else "holdout"
        got=a[(a.test==test)&(a["sample"]==enc)&(a.estimand=="reference")&(a.method=="HAC")&
              (a.lag==t)&a.regime.isin([REGIMES[0],"calendar"])].copy()
        legacy=pd.read_csv(EVAL/(file+".csv")).query("bandwidth==@t")
        cols=["model"]
        if test!="interaction":
            legacy["horizon"]=legacy.horizon.str.rstrip("D").astype(int)
            cols+=["horizon"]
        if test!="calendar":
            legacy=legacy[legacy.regime_col==REGIMES[0]].drop_duplicates(cols)
        extra=got.merge(legacy,on=cols)
        assert len(extra)==len(got)
        np.testing.assert_allclose(extra.stat,extra.wald_stat,atol=1e-7,rtol=1e-8,equal_nan=True)
    return dict(multi_seed_h2=a[a.test!="calendar"],multi_seed_h3=pd.concat([a[a.test=="calendar"],rolling(hold,cfg)]),
                h2_conditional_bootstrap=a.query("test=='parity' and method!='HAC'"),
                h2_interaction_bootstrap=a.query("test=='interaction' and method!='HAC'"),
                h3_temporal_bootstrap=a.query("test=='calendar' and method!='HAC'"),
                h2_h3_hac_vs_bootstrap=a.query("(lag==@t and method!='stationary') or (method=='stationary' and width==@b)"),
                h2_h3_bandwidth_sensitivity=a,h2_h3_bootstrap_diagnostics=a.drop(columns=["p","holm_p"]))


def xgb(hold:Panel,alt:Panel,cfg:dict) -> dict:
    """Direct paired design comparison and pre-specified state sensitivities."""
    baseline=hold.skill("reference")[:,:,3]
    alternative=alt.skill("reference")[:,:,3]
    delta=alternative-baseline
    paired=(hold.loss["reference"][:,:,4]-alt.loss["reference"][:,:,4])/hold.denom
    np.testing.assert_allclose(delta,paired,atol=1e-15)
    R=interaction(len(H))
    coeff_rows,point,entries,rows=[],[],[],[]
    for reg,labels in hold.labels.items():
        z=np.column_stack([np.ones(len(labels)),labels=="Low",labels=="High"]).astype(float)
        base,_=regression(baseline,z)
        other,_=regression(alternative,z)
        co,inf=regression(delta,z)
        np.testing.assert_allclose(other-base,co,atol=1e-14)
        for h in H:
            j=H.index(h)
            point.append(dict(regime=reg,horizon=h,original_mean=baseline[:,j].mean(),
                              alternative_mean=alternative[:,j].mean(),direct_difference=delta[:,j].mean()))
        l=cfg["primary_lag"]
        se=np.sqrt(np.diag(newey_west_covariance(inf,l))/len(inf))
        for j,c in enumerate(co):
            coeff_rows.append(dict(regime=reg,horizon=H[j//3],contrast=["Normal","Low-Normal","High-Normal"][j%3],
                                   original=base[j],alternative=other[j],difference=c,se=se[j],
                                   lower_95=c-1.96*se[j],upper_95=c+1.96*se[j]))
        entries.append((dict(regime=reg),R@co,inf@R.T))
        for l in cfg["lags"]:
            rows.append(dict(regime=reg,lag=l,**wald(R@co,inf@R.T,l,cfg["covariance_rtol"])))
    boot=[]
    for l in cfg["lags"]:
        boot+=bootstrap_scores(entries,len(delta),cfg,"DWB",l+1,l)
    for b in cfg["blocks"]:
        boot+=bootstrap_scores(entries,len(delta),cfg,"stationary",b,cfg["primary_lag"])
    return dict(xgboost_specification_comparison=pd.DataFrame(point),
                xgboost_interaction_coefficients=pd.DataFrame(coeff_rows),
                xgboost_direct_difference_test=adjust(rows,["lag"]),
                xgboost_direct_bootstrap=adjust(boot,["method","width"]))


def rolling(hold:Panel,cfg:dict) -> pd.DataFrame:
    """Re-run the distinct manuscript rolling parity test with aggregate losses."""
    rows=[]
    n=len(hold.dates)
    w=252
    for b in (60,120):
        ids=draw_moving_block_indices(n,b,cfg["B"],cfg["seed"]+b)
        for spec in hold.loss:
            d=hold.skill(spec)
            null=d-d.mean(0)
            sums=np.pad(d.cumsum(0),((1,0),(0,0),(0,0)))
            window=(sums[w:]-sums[:-w])/np.sqrt(w)
            observed=np.abs(window).max(0)
            counts=np.zeros_like(observed,dtype=int)
            for j in range(0,len(ids),32):
                samples=null[ids[j:j+32]]
                pref=np.pad(samples.cumsum(1),((0,0),(1,0),(0,0),(0,0)))
                maximum=np.max(np.abs(pref[:,w:]-pref[:,:-w]),axis=1)/np.sqrt(w)
                counts+=(maximum>=observed).sum(0)
            for hi,h in enumerate(H):
                for k,model in enumerate(MODELS):
                    lrv=newey_west_covariance(d[:,hi,k],cfg["primary_lag"])[0,0]
                    rows.append(dict(test="rolling",sample="holdout",model=model,horizon=h,estimand=spec,
                        method="MBB",width=b,n=n,n_draws=cfg["B"],valid_draws=cfg["B"] if lrv>0 else 0,
                        p=(1+counts[hi,k])/(cfg["B"]+1) if lrv>0 else np.nan,
                        stat=observed[hi,k]/np.sqrt(lrv) if lrv>0 else np.nan,
                        fraction_negative=(window[:,hi,k]<0).mean(),
                        status="ok" if lrv>0 else "non_positive_variance"))
    return adjust(rows,["sample","horizon","estimand","width"])

