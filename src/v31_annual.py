"""Expanding annual refits using locked V3 configurations, no annual tuning."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits
from . import v31 as v
from .training_v3.models.arima_model import run_arima_fit_and_predict
from .training_v3.models.xgboost_model import tune_and_fit_xgboost

CASES = ("fixed_fixed","fixed_annual","annual_fixed","annual_annual")


def refit(model, data, params, history, block, step, days, cfg, seed, device, checkpoint, key):
    if seed is not None:
        result = v.train_and_predict_neural(model, data, params, cfg["models"][model],
            cfg["models"]["neural_common"], seed, device,
            deterministic_torch=cfg["protocol"]["deterministic_torch"],
            resume_checkpoint_path=checkpoint, resume_context_hash=key)
        v.require(not result["convergence"]["nan_inf_detected"], "Invalid neural fit")
        return result["predictions"], dict(diagnostics=result["convergence"], history=result["history"])
    if model == "ARIMA":
        target = pd.concat([history,block])[f"Target_{step}"].to_numpy(dtype=float)
        pred, info = run_arima_fit_and_predict(target,len(data.y_train),
            np.arange(len(history),len(target)),step,cfg["models"]["ARIMA"]["candidate_orders"],
            fixed_order=tuple(params["order"]))
        return pred, dict(converged=info["converged"],coefficients=info["coefficients"])
    if model == "XGBoost":
        return tune_and_fit_xgboost(data.X_train,data.y_train,data.train_dates,data.X_eval,
            data.y_eval,step,days,cfg["models"]["XGBoost"],fixed_params=params)
    return v.fit("ridge" if model=="Ridge" else "svr3", data,step,days,cfg,params,None,1,device)


def annual(ctx, folder):
    cfg, df, days, selected, key = ctx
    device = v.resolve_device(cfg["protocol"]["device"])
    fits = folder/"fits"
    fits.mkdir(parents=True,exist_ok=True)
    old = pd.read_parquet(v.PROD/"predictions/holdout_predictions.parquet")
    panel = old[old.is_reference | ((old.model=="TSMixer") & (old.horizon=="60D"))].copy()
    panel["fixed_pred"] = panel.y_pred
    panel["fixed_hm"] = panel.y_hm
    years = panel.forecast_origin.dt.year
    written = pd.Series(years==2020,index=panel.index,dtype=int)
    summary = []
    hold = df[df.Split==3]
    for year in range(2021,2027):
        block = hold[hold.Date.dt.year==year].reset_index(drop=True)
        first = block.Date.iloc[0]
        history = df[df.Date<first].reset_index(drop=True)
        for h,step in cfg["data"]["horizon_steps"].items():
            args = (history,block,h,step,cfg["data"]["features"],days)
            tab = v.prepare_tabular_split(*args,scale=False)
            seq = v.prepare_sequence_split(*args, internal_val_ratio=cfg["protocol"]["internal_val_ratio"])
            for data in (tab,seq):
                v.require(data.sample_audit["outer_purged_obs"]==step-1 and
                          pd.Timestamp(data.sample_audit["max_train_target_end_date"])<=first, "Leakage")
                np.testing.assert_allclose(data.y_hm,tab.y_hm,atol=1e-13,rtol=0)
            section = panel[(years==year)&(panel.horizon==h)]
            for (model,rawseed),g in section.groupby(["model","seed"],dropna=False):
                seed = int(rawseed) if model in cfg["models"]["neural"] else None
                data = tab if seed is None else seq
                params = selected[model+"__"+h]
                g = g.sort_values("forecast_origin")
                v.require(np.array_equal(g.forecast_origin.to_numpy(dtype="datetime64[ns]"),
                                         data.eval_dates.to_numpy(dtype="datetime64[ns]")), "Misaligned origins")
                np.testing.assert_allclose(g.y_true,data.y_eval,atol=1e-12,rtol=0)
                name = f"{year}_{model}_{h}_{seed}"
                path = fits/(name+".json")
                if not path.exists():
                    print("Annual",name,flush=True)
                    pred, info = refit(model,data,params,history,block,step,days,cfg,seed,
                                       device,fits/(name+".pt"),key+name)
                    pred = np.asarray(pred).reshape(-1)
                    v.require(len(pred)==len(g) and np.isfinite(pred).all(),name)
                    v.save(path,dict(key=key,params=params,pred=pred.tolist(),
                                     sample=data.sample_audit,info=info))
                record = v.read_json(path)
                v.require(record["key"]==key and record["params"]==params,name)
                panel.loc[g.index,"y_pred"] = record["pred"]
                panel.loc[g.index,"y_hm"] = tab.y_hm
                written.loc[g.index] += 1
                summary.append(dict(data.sample_audit,year=year,model=model,horizon=h,seed=seed,
                    first=first,last=block.Date.iloc[-1],n=len(g),hm=tab.y_hm[0]))
    v.require(written.eq(1).all() and len(summary)==294 and len(panel)==49*1362, "Annual coverage")
    v.write_csv_atomic(folder/"boundaries.csv",pd.DataFrame(summary))
    v.write_parquet_atomic(folder/"paired.parquet",panel)
    return panel


def case_frame(panel, case):
    x = panel.copy()
    if case.startswith("fixed_"):
        x["y_pred"] = x.fixed_pred
    if case.endswith("_fixed"):
        x["y_hm"] = x.fixed_hm
    return x.drop(columns=["fixed_pred","fixed_hm"])


def analyze(panel, folder, baseline, parts=None):
    """Evaluate only true reference fits. Additional mixer seeds have their own matched panel."""
    metrics, paths = [], []
    for case in CASES:
        data = case_frame(panel,case)
        ref = data[data.is_reference].copy()
        v.require(len(ref)==54480 and not ref.duplicated(["model","horizon","forecast_origin"]).any(),case)
        mix = data[(data.model=="TSMixer") & (data.horizon=="60D")]
        for seed, group in mix.groupby("seed"):
            for year,g in [("all",group),*group.groupby(group.forecast_origin.dt.year)]:
                v.require(len(g)==1362 if year=="all" else len(g)>0,case)
                score = 1 - ((g.y_true-g.y_pred)**2).sum()/((g.y_true-g.y_hm)**2).sum()
                paths.append(dict(case=case,seed=int(seed),year=year,n=len(g),oos_r2=score))
        d = folder/case
        inputs = d/"predictions"
        inputs.mkdir(exist_ok=True,parents=True)
        v.write_parquet_atomic(inputs/"holdout_predictions.parquet",ref)
        for stem in ["validation_predictions","forecast_calendar"]:
            shutil.copyfile(v.PROD/f"predictions/{stem}.parquet",inputs/f"{stem}.parquet")
        cfg = v.eval_config("configs/evaluation_v3/production.yaml")
        v.require(cfg["_config_hash"]==baseline["config_hash"],"V3 config mismatch")
        cfg["research_design"].update(neural_seeds=[42],expected_candidate_holdout_rows=54480)
        for field,path in [("predictions_dir",inputs),("output_dir",d/"evaluation")]:
            cfg["paths"][field] = path.relative_to(v.REPO_ROOT).as_posix()
        yamlfile = d/"evaluation.yaml"
        yamlfile.write_text(yaml.safe_dump({k:x for k,x in cfg.items() if not k.startswith("_")}),"utf8")
        active = parts or ["validate","reference","h1","h2","h3","non_overlapping"]
        print("Annual inference",case,flush=True)
        with threadpool_limits(limits=1):
            run = v.run_evaluation_pipeline(v.eval_config(yamlfile),components=active)
        v.require(run["validation_summary"]["passed"] and
                  set(run["manifest"]["completed_tasks"])==set(active) and
                  run["manifest"]["bootstrap_seeds"]==baseline["bootstrap_seeds"],case)
        if "reference" in active:
            z = pd.read_csv(d/"evaluation/reference/reference_accuracy.csv")
            if case=="fixed_fixed":
                ix=["model","horizon"]
                base=pd.read_csv(v.EVAL/"reference/reference_accuracy.csv")
                np.testing.assert_allclose(z.set_index(ix).sort_index().oos_r2,
                                           base.set_index(ix).sort_index().oos_r2,atol=1e-10)
            metrics.append(z.assign(case=case))
    if metrics:
        v.write_csv_atomic(folder/"comparison.csv",pd.concat(metrics,ignore_index=True))
    v.write_csv_atomic(folder/"tsmixer60_seeds.csv",pd.DataFrame(paths))
