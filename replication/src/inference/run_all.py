"""Run frozen statistical evaluation with per-task, hash-checked checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml
from threadpoolctl import threadpool_limits

from .data import ALT,OUT,ROOT,STORE,REPORT,Panel,audit
from .economic import evaluate
from .inference import h1_dm,joint_inference,ranking,xgb


CONFIG=ROOT/"configs/inference/statistical_evaluation_v3_1.yaml"
TASKS=("aggregate","ranking","bootstrap","economic","xgboost")


def digest(p:Path) -> str:
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--task",choices=("all","audit",*TASKS),default="all")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    base=OUT/"smoke" if args.smoke else OUT
    tabs=base/"tables"
    metadata=base/"metadata"
    for path in [tabs,metadata,base/"logs",base/"figures",base/"bootstrap",base/"diagnostics"]:
        path.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load(CONFIG.read_text())
    cfg["B"]=cfg["smoke_draws"] if args.smoke else cfg["draws"]
    start=time.monotonic()
    since=datetime.now(timezone.utc)
    files=[CONFIG,ALT,*sorted(Path(__file__).parent.glob("*.py")),
           *[STORE/f"{s}_predictions.parquet" for s in ("holdout","validation","benchmark")],
           ROOT/"dataset/1.0.0_sp500.csv",ROOT/"src/sensitivity/v31_cash.py",
           ROOT/"results/v31/annual/paired.parquet",*sorted((ROOT/"results/v31_cash").glob("*.csv")),
           *sorted((ROOT/"results/evaluation_v3/reference").glob("*.csv")),
           *sorted((ROOT/"src/evaluation/inference").glob("*.py"))]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    signature=hashlib.sha256(json.dumps([hashes,cfg],sort_keys=True).encode()).hexdigest()
    hold=Panel(STORE/"holdout_predictions.parquet","holdout")
    val=Panel(STORE/"validation_predictions.parquet","validation")
    alt=Panel(ALT,"scaled_xgboost",hold)
    error=audit(hold,val,alt)
    print("Audit complete. Baseline error",error,flush=True)
    funcs={"aggregate":lambda:h1_dm(hold,cfg),"ranking":lambda:ranking(hold,cfg),
           "bootstrap":lambda:joint_inference(hold,val,cfg),"economic":lambda:evaluate(cfg),
           "xgboost":lambda:xgb(hold,alt,cfg)}
    completed={}
    tasks=TASKS if args.task=="all" else (() if args.task=="audit" else (args.task,))
    for task in tasks:
        checkpoint=metadata/f"{task}.json"
        if args.resume and checkpoint.exists():
            old=json.loads(checkpoint.read_text(encoding="utf8"))
            if old["signature"]==signature and all((base/p).is_file() and digest(base/p)==h
                                                    for p,h in old["files"].items()):
                completed[task]=old
                print("Verified checkpoint",task,flush=True)
                continue
        now=time.monotonic()
        print("Running",task,"draws",cfg["B"],flush=True)
        try:
            with threadpool_limits(limits=4):
                output=funcs[task]()
            manifest={}
            for name,frame in output.items():
                if isinstance(frame,np.ndarray):
                    p=base/"bootstrap"/(name+".npz")
                    np.savez_compressed(p,draws=frame)
                else:
                    p=tabs/(name+".csv")
                    frame.to_csv(p,index=False)
                manifest[str(p.relative_to(base))]=digest(p)
            done=dict(signature=signature,seconds=time.monotonic()-now,files=manifest)
            scratch=checkpoint.with_suffix(".tmp")
            scratch.write_text(json.dumps(done,indent=2),encoding="utf8")
            os.replace(scratch,checkpoint)
            completed[task]=done
        except Exception as e:
            (base/"logs"/f"{task}_error.txt").write_text(repr(e),encoding="utf8")
            raise
    git=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True)
    manifest=dict(git=git.stdout.strip(),python=platform.python_version(),numpy=np.__version__,
       scipy=scipy.__version__,pandas=pd.__version__,inputs=hashes,config=cfg,smoke=args.smoke,
       started=since.isoformat(),ended=datetime.now(timezone.utc).isoformat(),
       elapsed_seconds=time.monotonic()-start,baseline_max_error=float(error),tasks=completed)
    (metadata/f"run_{args.task}.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print("Completed", list(completed),flush=True)


if __name__=="__main__":
    main()

