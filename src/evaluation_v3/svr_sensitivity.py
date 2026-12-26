"""Recompute V3 on paired SVR variants with intact eight-model and 40-pair families."""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits
from .config import atomic_write_json, atomic_write_csv, load_config, sha256_file, REPO_ROOT
from .runner import run_evaluation_pipeline

PROD = REPO_ROOT/"results/training_v3"
EVAL = REPO_ROOT/"results/evaluation_v3"
OUT = REPO_ROOT/"results/svr_tolerance_v3"
KEYS = ["fold","horizon","forecast_origin","target_end_date"]
COMPONENTS = ["validate","reference","h1","h2","h3","multiseed","benchmarks","non_overlapping"]


def original_checksums():
    previous=json.loads((EVAL/"manifests/evaluation_manifest.json").read_text())
    source_mapping = {k:PROD/("predictions" if k in ("validation","holdout","calendar","ablation","benchmarks")
                             else "manifests")/Path(str(v).replace("\\","/")).name
                      for k,v in previous["source_files"].items()}
    for k,path in source_mapping.items():
        if sha256_file(path)!=previous["source_checksums"][k]:
            raise ValueError(f"Production source differs from evaluation manifest: {path}")
    return previous


def panel(variant: str, paired: pd.DataFrame):
    if variant not in ("fixed","retuned"):
        raise ValueError(variant)
    previous=original_checksums()
    dest=OUT/variant
    inputs=dest/"predictions"
    inputs.mkdir(exist_ok=True,parents=True)
    for name in ("ablation_predictions","benchmark_predictions","forecast_calendar"):
        shutil.copyfile(PROD/f"predictions/{name}.parquet", inputs/f"{name}.parquet")
    deltas=[]
    for sample in ["validation","holdout"]:
        name=f"{sample}_predictions.parquet"
        original=pd.read_parquet(PROD/"predictions"/name)
        altered=original.copy()
        mask=original.model.eq("SVR")
        new=paired[(paired.variant==variant)&(paired["sample"]==sample)].set_index(KEYS)
        old=original.loc[mask].set_index(KEYS)
        assert new.index.is_unique and old.index.is_unique and set(old.index)==set(new.index)
        matched=new.reindex(old.index)
        np.testing.assert_allclose(old[["y_true","y_hm"]],matched[["y_true","y_hm"]],atol=1e-15,rtol=0)
        altered.loc[mask,"y_pred"]=matched.y_pred.to_numpy()
        assert altered.loc[~mask].equals(original.loc[~mask])
        assert altered.drop(columns="y_pred").equals(original.drop(columns="y_pred"))
        assert np.isfinite(altered.y_pred).all()
        altered.to_parquet(inputs/name,index=False)
        for h,g in old.groupby(level="horizon"):
            diff=matched.loc[g.index].y_pred-g.y_pred
            deltas.append(dict(sample=sample,horizon=h,n=len(g),
                               mean_abs_difference=diff.abs().mean(),max_abs_difference=diff.abs().max(),
                               changed_signs=int((np.sign(matched.loc[g.index].y_pred)!=np.sign(g.y_pred)).sum())))
    atomic_write_csv(pd.DataFrame(deltas),dest/"forecast_changes.csv")
    cfg=load_config("configs/evaluation_v3/production.yaml")
    if cfg["_config_hash"]!=previous["config_hash"]:
        raise ValueError("Production inference configuration has changed.")
    for key,path in [("predictions_dir",inputs),("output_dir",dest/"evaluation")]:
        cfg["paths"][key]=path.relative_to(REPO_ROOT).as_posix()
    config_path=dest/"sensitivity.yaml"
    config_path.write_text(yaml.safe_dump({k:v for k,v in cfg.items() if not k.startswith("_")},
                                          sort_keys=False),encoding="utf8")
    overlay = dict(variant=variant,tol=1e-5,locked_grid_point=variant=="fixed",
        production_commit=previous["git_commit"], production_evaluation_config=previous["config_hash"],
        design="Post hoc. Only SVR y_pred replaced. Original experiment keys identify matched rows.",
        source_checksums={x.name:sha256_file(x) for x in inputs.glob("*.parquet")})
    atomic_write_json(dest/"overlay.json",overlay)
    print(f"Beginning {variant} inference with all 8 models and all 10 seed panels",flush=True)
    with threadpool_limits(limits=1):
        run=run_evaluation_pipeline(load_config(config_path),components=COMPONENTS,force_rerun=True)
    assert run["validation_summary"]["passed"]
    assert run["manifest"]["bootstrap_seeds"]==previous["bootstrap_seeds"]
    assert set(run["manifest"]["completed_tasks"])==set(COMPONENTS)
    print(variant,"evaluation verified in",run["manifest"]["elapsed_seconds"],"s",flush=True)


def main():
    paired=pd.read_parquet(OUT/"paired_predictions.parquet")
    assert len(paired)==3*5*(1360+1362)
    for variant in ["fixed","retuned"]:
        panel(variant,paired)
    original_checksums()


if __name__=="__main__":
    main()
