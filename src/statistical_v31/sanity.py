"""Small dependent-series calibration diagnostic, separate from empirical results."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .core import block_means,block_starts,mc,mcs,rank_bands

def main():
    rng=np.random.default_rng(9001)
    n,sim,B=600,200,499
    starts=block_starts(n,30,B,555)
    rows=[]
    for effect in [0.,.45]:
        bad,disjoint,coverage=0,0,0
        for _ in range(sim):
            x=lfilter([1.],[1.,-.55],rng.normal(size=(n+100,3)),axis=0)[100:]
            x[:,2]+=effect
            avg=x.mean(0)
            boot=block_means(x,30,starts)
            candidate=mcs(avg,boot,"TR")
            bad+=candidate[0]["step_p"]<=.05
            lo,hi,*_=rank_bands(avg,boot,.95)
            lower=np.array([1,1,3 if effect else 1])
            upper=np.array([2,2,3]) if effect else np.array([3,3,3])
            coverage+=np.all(lo<=lower) and np.all(hi>=upper)
            diff=boot[:,2]-boot[:,0]
            observed=avg[2]-avg[0]
            disjoint+=mc(abs(diff-observed),abs(observed))<=.05
        for method,k in [("MCS EPA rejection",bad),("simultaneous tie-compatible coverage",coverage),
                         ("paired block mean rejection",disjoint)]:
            rate=k/sim
            rows.append(dict(effect=effect,method=method,simulations=sim,bootstrap_draws=B,estimate=rate,
                mcse=np.sqrt(rate*(1-rate)/sim),lag1=.55,block_length=30))
    pd.DataFrame(rows).to_csv(Path("reports/v3_1/statistical_sanity_checks.csv"),index=False)

if __name__=="__main__":
    main()

